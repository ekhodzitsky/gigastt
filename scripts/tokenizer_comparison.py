"""Fail-closed same-process tokenizer comparison for the protected Linux CI gate."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import tomllib

from compile_cpu import compile_cpu
from tokenizer_measurement import paired

ROOT = Path(__file__).resolve().parents[1]
HELPERS = Path(__file__).resolve().parent / "tokenizer_measurement"
WRAPPER_SHA = "001a473d2076ea34b96cf83abe226033a460c00e8967dd265809aaeb3f4fea7a"
BENCH_SHA = "5d2fcef9010614f0f8c6d627e9e2e2005f4423daffc1d87c85b25286e109274c"
TOOLCHAIN = "1.100.1-x86_64-unknown-linux-gnu"
RUSTC_COMMIT = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
RUSTC_VERSION = "rustc 1.100.1 (20ddd0171 2026-11-25)"
MAX_SECONDS = 20 * 60
SESSION_TIMEOUT = 540
MAX_BYTES = 12 * 2**30
MIN_FREE = 3 * 2**30
MARGIN = 256 * 2**20
ROLES = ("base", "candidate")
CORE = "crates/gigastt-core"
MANIFEST = CORE + "/Cargo.toml"
TOKENIZER = CORE + "/src/inference/tokenizer.rs"
BENCH = CORE + "/benches/tokenizer.rs"
EXAMPLE = CORE + "/examples/tokenizer_crossover.rs"
OVERLAY = b'\n[[example]]\nname = "tokenizer_crossover"\ncrate-type = ["cdylib"]\nrequired-features = ["__internals"]\n'
EXPECTED_STATUS = b" M " + MANIFEST.encode() + b"\0?? " + EXAMPLE.encode() + b"\0"
OUTPUT_PINS = {
    "64": {"bytes":145,"sha256":"c72f0aaf4b721daa6f3e028b307a95131c6e5ace623d42f0cdbbfc2da6cc1f6d"},
    "1024": {"bytes":2381,"sha256":"849cf58a8e84993a4600d64c05acc7da1d6ccb4131d7404d2f3f7460eba1c75a"},
    "edge-0": {"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    "edge-1": {"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    "edge-2": {"bytes":20,"sha256":"7e244c968aa0ca39fbdd90a47a78df20b3afbf7f75f8f3c6963e3600c33af06a"},
    "edge-3": {"bytes":24,"sha256":"ba31ec520813a5000f9af2c87f52a7c5754ebf14d63a075255f537108aee67ff"},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return digest(path.read_bytes())


def command(args, *, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def git_bytes(source, *args):
    return subprocess.check_output(["git", "-C", str(source), *args])


def status(source):
    # Porcelain's leading XY spaces are meaningful bytes; never strip.
    return git_bytes(source, "status", "--porcelain=v1", "-z", "--untracked-files=all")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def exact_revision(revision):
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("tokenizer comparison requires full exact revision SHAs")
    if git_bytes(ROOT, "rev-parse", "--verify", f"{revision}^{{commit}}").decode().strip() != revision:
        raise ValueError("tokenizer revision identity mismatch")
    return revision


def expected_target(role, revision):
    return (ROOT / "target/benchmark-builds" / role / revision).resolve()


def from_revision(revision, relative):
    return git_bytes(ROOT, "show", f"{revision}:{relative}")


def source_identity(revision):
    tree = git_bytes(ROOT, "rev-parse", f"{revision}^{{tree}}").decode().strip()
    workspace=from_revision(revision,"Cargo.toml")
    profiles=tomllib.loads(workspace.decode())["profile"]
    if profiles.get("release")!={"lto":True,"codegen-units":1,"strip":True} or "bench" in profiles:
        raise ValueError("tokenizer bench profile differs from qualification")
    pins = {name: digest(from_revision(revision, path)) for name,path in (
        ("manifest_sha256",MANIFEST),("lock_sha256","Cargo.lock"),
        ("tokenizer_sha256",TOKENIZER),("bench_sha256",BENCH),
        ("workspace_manifest_sha256","Cargo.toml"),("toolchain_file_sha256","rust-toolchain.toml"))}
    if pins["bench_sha256"] != BENCH_SHA:
        raise ValueError("tokenizer benchmark workload differs from qualification")
    return {"source_revision":revision,"source_tree":tree,**pins}


def runner_identity(candidate):
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("protected tokenizer measurements require a hosted CI runner")
    fields = ("RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","GITHUB_RUN_ID",
              "GITHUB_RUN_ATTEMPT","GITHUB_JOB","GITHUB_SHA")
    runner = {key:os.environ.get(key) for key in fields}
    if (not all(runner.values()) or runner["RUNNER_OS"]!="Linux"
        or runner["RUNNER_ARCH"]!="X64" or runner["GITHUB_SHA"]!=candidate
        or not re.fullmatch(r"[1-9][0-9]*",runner["GITHUB_RUN_ID"])
        or not re.fullmatch(r"[1-9][0-9]*",runner["GITHUB_RUN_ATTEMPT"])
        or command(["git","rev-parse","HEAD"],cwd=ROOT)!=candidate):
        raise RuntimeError("unsupported or wrong tokenizer runner/revision identity")
    return runner


def compiler_identity():
    if os.environ.get("RUSTUP_TOOLCHAIN") != TOOLCHAIN:
        raise RuntimeError("missing exact qualified tokenizer toolchain override")
    active=command(["rustup","show","active-toolchain"])
    rustc=command(["rustc","-vV"])
    if (active.split()[0]!=TOOLCHAIN or command(["rustc","-V"])!=RUSTC_VERSION
        or "commit-hash: "+RUSTC_COMMIT not in rustc.splitlines()):
        raise RuntimeError("tokenizer compiler differs from qualification")
    paths={}
    for tool in ("rustc","cargo"):
        path=Path(command(["rustup","which",tool]))
        if path.parent.name!="bin" or path.parent.parent.name!=TOOLCHAIN or path.name!=tool:
            raise RuntimeError("wrong tokenizer toolchain executable path")
        paths[tool]=str(path)
    return {"active":active,"rustc":rustc,"cargo":command(["cargo","-V"]),"paths":paths}


class ResourceGuard:
    def __init__(self, output, targets):
        self.output=output
        self.targets=tuple(targets)
        self.start=time.monotonic()
        self.samples=[]

    def event(self, row):
        with (self.output/"resource-samples.jsonl").open("a") as log:
            log.write(json.dumps(row)+"\n")
        self.samples.append(row)

    def size(self,path):
        if not path.exists():
            return 0
        for attempt in range(3):
            proc=subprocess.run(["du","-s","--block-size=1",str(path)],capture_output=True,
                                text=True,timeout=10)
            fields=proc.stdout.split()
            if proc.returncode==0 and len(fields)>=2 and fields[0].isdigit():
                return int(fields[0])
            self.event({"du_error":proc.stderr,"du_exit":proc.returncode,
                        "partial_stdout":proc.stdout,"attempt":attempt,"target":str(path)})
            if attempt<2:time.sleep(0.1)
        raise RuntimeError("unable to measure tokenizer target bytes")

    def snapshot(self):
        stats=[os.statvfs(path) for path in (self.output,*self.targets)]
        free=min(stat.f_bavail*stat.f_frsize for stat in stats)
        total=sum(self.size(path) for path in self.targets)
        row={"seconds":time.monotonic()-self.start,"free":free,"target_bytes":total}
        self.event(row)
        return row

    def check(self):
        row=self.snapshot()
        if (row["seconds"]>=MAX_SECONDS or row["free"]<=MIN_FREE+MARGIN
            or row["target_bytes"]>=MAX_BYTES-MARGIN):
            raise RuntimeError("tokenizer comparison resource guard exceeded")
        return row

    def terminal(self,error):
        terminal={"terminal_error":str(error) if error else None}
        try:terminal["final"]=self.snapshot()
        except Exception as exc:terminal["terminal_snapshot_error"]=str(exc)
        rows=[x for x in self.samples if "target_bytes" in x]
        terminal["max_sampled_target_bytes"]=max((x["target_bytes"] for x in rows),default=None)
        terminal["min_sampled_free"]=min((x["free"] for x in rows),default=None)
        terminal["max_sampled_gap_seconds"]=max(
            (b["seconds"]-a["seconds"] for a,b in zip(rows,rows[1:])),default=None)
        write_json(self.output/"terminal-resource.json",terminal)


def native_dependencies(path):
    ldd=command(["ldd",str(path)])
    if "not found" in ldd:
        raise RuntimeError("missing native tokenizer dependency")
    hashes={}
    for line in ldd.splitlines():
        parts=line.split()
        if not parts:continue
        filename=parts[2] if len(parts)>2 and parts[1]=="=>" else parts[0]
        if filename.startswith("/"):
            hashes[filename]=sha(Path(filename))
    if not hashes:
        raise RuntimeError("missing native tokenizer closure")
    return ldd,hashes


def file_record(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or nonregular tokenizer artifact")
    path=path.resolve(strict=True)
    st=path.stat()
    return {"path":str(path),"sha256":sha(path),"device":st.st_dev,"inode":st.st_ino}


def validate_owned_source(source,revision):
    if (source==ROOT.resolve() or source.is_relative_to(ROOT.resolve())
        or Path(command(["git","rev-parse","--show-toplevel"],cwd=source)).resolve()!=source
        or command(["git","rev-parse","HEAD"],cwd=source)!=revision or status(source)):
        raise ValueError("tokenizer build requires an owned clean detached revision worktree")
    # Detached source, not a branch checkout.
    proc=subprocess.run(["git","symbolic-ref","-q","HEAD"],cwd=source,capture_output=True)
    if proc.returncode!=1:
        raise ValueError("tokenizer source must be detached")
    expected=source_identity(revision)
    for key,path in (("manifest_sha256",MANIFEST),("lock_sha256","Cargo.lock"),
                     ("tokenizer_sha256",TOKENIZER),("bench_sha256",BENCH),
                     ("workspace_manifest_sha256","Cargo.toml"),
                     ("toolchain_file_sha256","rust-toolchain.toml")):
        if sha(source/path)!=expected[key]:
            raise ValueError("tokenizer source bytes differ from exact revision")
    return expected


def checked_overlay(source,original,wrapper,identity,receipt):
    raw=status(source);receipt.write_bytes(raw)
    if (raw!=EXPECTED_STATUS or (source/MANIFEST).read_bytes()!=original+OVERLAY
        or (source/EXAMPLE).read_bytes()!=wrapper
        or sha(source/"Cargo.lock")!=identity["lock_sha256"]
        or sha(source/TOKENIZER)!=identity["tokenizer_sha256"]
        or sha(source/BENCH)!=identity["bench_sha256"]
        or sha(source/"Cargo.toml")!=identity["workspace_manifest_sha256"]
        or sha(source/"rust-toolchain.toml")!=identity["toolchain_file_sha256"]):
        raise RuntimeError("tokenizer overlay changed; raw status retained")


def copy_directory(target,runner):
    run=runner["GITHUB_RUN_ID"];attempt=runner["GITHUB_RUN_ATTEMPT"]
    if not all(isinstance(x,str) and re.fullmatch(r"[1-9][0-9]*",x) for x in (run,attempt)):
        raise ValueError("invalid tokenizer run scope")
    copies=target/"tokenizer-comparison-libs"/f"run-{run}-attempt-{attempt}"
    if copies.parent.is_symlink() or copies.resolve()!=copies or not copies.is_relative_to(target):
        raise ValueError("tokenizer copy path escaped its role target")
    return copies


def cargo_artifact(log,source,built):
    rows=[json.loads(line) for line in log.read_text().splitlines() if line]
    finished=[row for row in rows if row.get("reason")=="build-finished"]
    artifacts=[row for row in rows if row.get("reason")=="compiler-artifact"
               and row.get("target",{}).get("name")=="tokenizer_crossover"]
    if len(finished)!=1 or finished[0].get("success") is not True or len(artifacts)!=1:
        raise RuntimeError("missing current tokenizer Cargo artifact or successful build record")
    entry=artifacts[0];target=entry.get("target",{})
    if (entry.get("manifest_path")!=str(source/MANIFEST)
        or target.get("src_path")!=str(source/EXAMPLE)
        or target.get("kind")!=["example"] or target.get("crate_types")!=["cdylib"]
        or target.get("required-features")!=["__internals"]
        or entry.get("filenames")!=[str(built)]
        or "__internals" not in entry.get("features",[])
        or type(entry.get("fresh")) is not bool
        or entry.get("profile",{}).get("opt_level")!="3"
        or entry.get("profile",{}).get("debug_assertions") is not False):
        raise RuntimeError("wrong tokenizer Cargo artifact identity")
    return entry


def build_library(role,source,revision,target,output,guard,wrapper,compiler,runner):
    identity=validate_owned_source(source,revision)
    manifest=source/MANIFEST; example=source/EXAMPLE
    original=manifest.read_bytes()
    built=target/"release/examples/libtokenizer_crossover.so"
    copies=copy_directory(target,runner)
    if (manifest.is_symlink() or example.parent.resolve()!=example.parent
        or example.exists() or example.is_symlink() or copies.exists() or copies.is_symlink()):
        raise RuntimeError("tokenizer overlay or run-scoped copy collision")
    if built.is_symlink() or built.resolve()!=built:
        raise RuntimeError("nonregular prior Cargo tokenizer output")
    created=False;appended=False
    try:
        with example.open("xb") as file:
            file.write(wrapper)
        created=True
        with manifest.open("ab") as file:
            file.write(OVERLAY)
        appended=True
        checked_overlay(source,original,wrapper,identity,output/f"{role}-status-before.nul")
        metadata=json.loads(command(["cargo","metadata","--locked","--no-deps","--format-version","1"],cwd=source))
        pkg=next(p for p in metadata["packages"] if p["name"]=="gigastt-core")
        spec=next(t for t in pkg["targets"] if t["name"]=="tokenizer_crossover")
        if spec["crate_types"]!=["cdylib"] or spec["required-features"]!=["__internals"]:
            raise RuntimeError("wrong tokenizer Cargo example contract")
        args=["cargo","build","--locked","--profile","bench","-p","gigastt-core",
              "--features","__internals","--example","tokenizer_crossover",
              "--manifest-path",str(source/"Cargo.toml"),"--target-dir",str(target),
              "--message-format=json"]
        env={**os.environ,"CARGO_INCREMENTAL":"0"}
        jsonl=output/f"{role}-build.jsonl"
        with (output/f"{role}-build.log").open("wb") as log, jsonl.open("wb") as artifact_log:
            with compile_cpu("tokenizer-overlay", role) as cpu:
                proc=subprocess.Popen(args,cwd=source,env=env,stdout=artifact_log,stderr=log,start_new_session=True)
                cpu.observe(proc)
                try:
                    while proc.poll() is None:
                        cpu.guard(guard.check);time.sleep(2)
                    if proc.returncode!=0:raise RuntimeError(f"{role} tokenizer build failed")
                finally:
                    if proc.poll() is None:
                        os.killpg(proc.pid,signal.SIGTERM)
                        try:proc.wait(10)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid,signal.SIGKILL);proc.wait()
                    cpu.finish()
                    checked_overlay(source,original,wrapper,identity,output/f"{role}-status-after.nul")
        if compiler_identity()!=compiler:
            raise RuntimeError("tokenizer compiler changed between builds")
        if not built.is_file() or built.is_symlink():
            raise RuntimeError("missing actual tokenizer shared-object artifact")
        artifact=cargo_artifact(jsonl,source,built)
        copies.mkdir(parents=True,exist_ok=False)
        library=copies/f"{role}.so";shutil.copyfile(built,library)
        if sha(built)!=sha(library):
            raise RuntimeError("tokenizer library copy mismatch")
        ldd,hashes=native_dependencies(library)
        (output/f"{role}-elf.txt").write_text(command(["readelf","-h","-d",str(library)])+"\n")
        return {**identity,"source_dir":str(source),"target_dir":str(target),
                "overlay_manifest_sha256":digest(original+OVERLAY),"wrapper_sha256":digest(wrapper),
                "command":args,"cargo_artifact":artifact,
                "built":file_record(built),"library":file_record(library),
                "dynamic_dependencies":ldd,"dynamic_sha256":hashes}
    finally:
        # Restore only bytes owned by this precisely scoped disposable overlay.
        # An unexpected mutation is retained for diagnosis rather than overwritten.
        if appended:
            if manifest.read_bytes()!=original+OVERLAY:
                raise RuntimeError("cannot safely restore changed tokenizer manifest")
            manifest.write_bytes(original)
        if created:
            if example.read_bytes()!=wrapper:
                raise RuntimeError("cannot safely restore changed tokenizer wrapper")
            example.unlink()
        raw=status(source);(output/f"{role}-status-restored.nul").write_bytes(raw)
        if raw:
            raise RuntimeError("tokenizer source not restored cleanly")


def measure(base, candidate, output, *, base_source, candidate_source, base_target, candidate_target):
    base,candidate=exact_revision(base),exact_revision(candidate)
    output=Path(output).resolve()
    sources=[Path(x).resolve(strict=True) for x in (base_source,candidate_source)]
    targets=[Path(x).resolve(strict=True) for x in (base_target,candidate_target)]
    if sources[0]==sources[1] or targets[0]==targets[1]:
        raise ValueError("tokenizer roles require separate source and Cargo target")
    if targets != [expected_target(role,rev) for role,rev in zip(ROLES,(base,candidate),strict=True)]:
        raise ValueError("wrong tokenizer role-specific target")
    if any(output==p or output.is_relative_to(p) or p.is_relative_to(output) for p in sources+targets):
        raise ValueError("tokenizer report overlaps role source or target")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("tokenizer comparison requires empty output directory")
    output.mkdir(parents=True,exist_ok=True)
    guard=ResourceGuard(output,targets);error=None
    try:
        runner=runner_identity(candidate);compiler=compiler_identity()
        wrapper=(HELPERS/"tokenizer_wrapper.rs").read_bytes()
        if digest(wrapper)!=WRAPPER_SHA:
            raise RuntimeError("tokenizer wrapper differs from qualification")
        write_json(output/"runner.json",runner);write_json(output/"compiler.json",compiler)
        guard.check()
        provenance={}
        for role,source,revision,target in zip(ROLES,sources,(base,candidate),targets,strict=True):
            provenance[role]=build_library(role,source,revision,target,output,guard,wrapper,compiler,runner)
            write_json(output/"build-provenance.json",provenance)
            guard.check()
        if provenance["base"]["dynamic_sha256"]!=provenance["candidate"]["dynamic_sha256"]:
            raise RuntimeError("tokenizer native closure differs")
        base_lib=Path(provenance["base"]["library"]["path"])
        cand_lib=Path(provenance["candidate"]["library"]["path"])
        duplicate=base_lib.with_name("duplicate.so")
        if duplicate.exists():raise RuntimeError("tokenizer duplicate collision")
        shutil.copyfile(base_lib,duplicate)
        write_json(output/"duplicate.json",file_record(duplicate))
        remaining=MAX_SECONDS-(time.monotonic()-guard.start)
        phase_path=output/"phase-timing.json"
        phases={}
        phase_start=time.monotonic()
        try:
            subprocess.run([sys.executable,str(HELPERS/"driver.py"),
                "--base",str(base_lib),"--duplicate",str(duplicate),"--candidate",str(cand_lib),
                "--base-sha",sha(base_lib),"--candidate-sha",sha(cand_lib),
                "--output",str(output/"session.jsonl"),"--verification-output",str(output/"output-verification.json")],
                check=True,timeout=min(remaining,SESSION_TIMEOUT))
        finally:
            phases["child_session_seconds"]=time.monotonic()-phase_start
            write_json(phase_path,phases)
        guard.check()
        paths=validate_provenance(output,base,candidate,runner)
        addresses=validate_outputs(output,paths)
        phase_start=time.monotonic()
        try:
            result=validate_session(output,paths,addresses)
        finally:
            phases["parent_raw_recompute_seconds"]=time.monotonic()-phase_start
            write_json(phase_path,phases)
        guard.check()
        write_json(output/"assessment.json",result)
    except BaseException as exc:
        error=exc
        raise
    finally:
        guard.terminal(error)


def read_json(path):
    return json.loads(path.read_text())


def check_file(record, path):
    if record!=file_record(path):
        raise ValueError("tokenizer library identity differs from build receipt")


def validate_provenance(output,base,candidate,runner):
    provenance=read_json(output/"build-provenance.json")
    if type(provenance) is not dict or set(provenance)!=set(ROLES):
        raise ValueError("missing tokenizer build roles")
    paths=[];sources=[]
    for role,revision in zip(ROLES,(base,candidate),strict=True):
        record=provenance[role]
        pins=source_identity(revision)
        if any(record.get(k)!=v for k,v in pins.items()):
            raise ValueError("tokenizer source/build provenance mismatch")
        target=expected_target(role,revision)
        source=Path(record["source_dir"])
        if (not source.is_absolute() or source.resolve()!=source or source==ROOT.resolve()
            or source.is_relative_to(ROOT.resolve())):
            raise ValueError("wrong tokenizer role source provenance")
        sources.append(source)
        expected_command=["cargo","build","--locked","--profile","bench","-p","gigastt-core",
            "--features","__internals","--example","tokenizer_crossover",
            "--manifest-path",str(source/"Cargo.toml"),"--target-dir",str(target),
            "--message-format=json"]
        if record.get("command")!=expected_command:
            raise ValueError("wrong tokenizer build command provenance")
        if not (output/f"{role}-build.log").is_file() or not (output/f"{role}-elf.txt").is_file():
            raise ValueError("missing tokenizer build/ELF receipt")
        built=target/"release/examples/libtokenizer_crossover.so"
        if built.resolve()!=built:
            raise ValueError("tokenizer Cargo artifact path escaped role target")
        lib=copy_directory(target,runner)/f"{role}.so"
        if record.get("cargo_artifact")!=cargo_artifact(output/f"{role}-build.jsonl",source,built):
            raise ValueError("tokenizer current Cargo artifact receipt mismatch")
        if (record.get("target_dir")!=str(target) or record.get("wrapper_sha256")!=WRAPPER_SHA
            or record.get("overlay_manifest_sha256")!=digest(from_revision(revision,MANIFEST)+OVERLAY)):
            raise ValueError("tokenizer target or overlay provenance mismatch")
        for phase in ("before","after"):
            if (output/f"{role}-status-{phase}.nul").read_bytes()!=EXPECTED_STATUS:
                raise ValueError("wrong tokenizer source overlay receipt")
        if (output/f"{role}-status-restored.nul").read_bytes()!=b"":
            raise ValueError("tokenizer source restoration receipt not clean")
        check_file(record["built"],built);check_file(record["library"],lib)
        if sha(built)!=sha(lib):
            raise ValueError("tokenizer library no longer matches actual built artifact")
        _,closure=native_dependencies(lib)
        if closure!=record["dynamic_sha256"]:
            raise ValueError("tokenizer native dependency identity mismatch")
        paths.append(lib)
    if sources[0]==sources[1] or provenance["base"]["dynamic_sha256"]!=provenance["candidate"]["dynamic_sha256"]:
        raise ValueError("non-distinct tokenizer sources or divergent native closures")
    duplicate=paths[0].with_name("duplicate.so")
    check_file(read_json(output/"duplicate.json"),duplicate)
    if sha(duplicate)!=sha(paths[0]):
        raise ValueError("wrong byte-identical tokenizer duplicate")
    mapped=(paths[0],duplicate,paths[1])
    if len({(p.stat().st_dev,p.stat().st_ino) for p in mapped})!=3:
        raise ValueError("tokenizer module files are not distinct")
    return mapped


def validate_outputs(output,paths):
    receipt=read_json(output/"output-verification.json")
    if (type(receipt) is not dict or set(receipt)!={"vm_slot","mode","before","after"}
        or type(receipt["vm_slot"]) is not int or receipt["vm_slot"]!=0
        or receipt["mode"]!="timed" or receipt["before"]!=receipt["after"]):
        raise ValueError("missing consistent timed tokenizer pre/post output verification")
    rows=receipt["before"]
    if type(rows) is not list or len(rows)!=3:
        raise ValueError("missing tokenizer output roles")
    addresses=[]
    for role,path,row in zip(("base","duplicate","candidate"),paths,rows,strict=True):
        st=path.stat()
        if (type(row) is not dict or set(row)!={"role","path","sha256","address","device","inode","outputs"}
            or row["role"]!=role or row["path"]!=str(path) or row["sha256"]!=sha(path)
            or type(row["device"]) is not int or type(row["inode"]) is not int
            or (row["device"],row["inode"])!=(st.st_dev,st.st_ino)
            or type(row["address"]) is not int or row["address"]<=0
            or row["outputs"]!=OUTPUT_PINS):
            raise ValueError("tokenizer output or module identity mismatch")
        addresses.append(row["address"])
    if len(set(addresses))!=3:
        raise ValueError("tokenizer module addresses are not distinct")
    return addresses


def validate_session(output,paths,addresses):
    rows=[json.loads(line) for line in (output/"session.jsonl").read_text().splitlines()]
    if len(rows)!=len(list(paired.planned_blocks(0)))+2:
        raise ValueError("incomplete tokenizer raw session")
    header,outcome=rows[0],rows[-1]
    required={"protocol","blocks_per_cell","vm_slot","cpu","allowed_cpus",
              "library_addresses","base_sha","candidate_sha"}
    if type(header) is not dict or set(header)!=required:
        raise ValueError("wrong tokenizer session header")
    allowed=header["allowed_cpus"];cpu=header["cpu"]
    if (header["protocol"]!=paired.PROTOCOL or type(header["blocks_per_cell"]) is not int
        or header["blocks_per_cell"]!=paired.BLOCKS
        or type(header["vm_slot"]) is not int or header["vm_slot"]!=0
        or header["base_sha"]!=sha(paths[0]) or header["candidate_sha"]!=sha(paths[2])
        or header["library_addresses"]!=addresses or type(allowed) is not list or not allowed
        or any(type(x) is not int or x<0 for x in allowed)
        or len(set(allowed))!=len(allowed) or type(cpu) is not int or cpu not in allowed):
        raise ValueError("wrong tokenizer session provenance")
    result=paired.assess(0,rows[1:-1])
    if json.loads(json.dumps(result))!=outcome:
        raise ValueError("tokenizer raw interval assessment mismatch")
    if not result["control_pass"]:
        raise ValueError("tokenizer regression or invalid controls: "+", ".join(result["invalid_controls"]))
    return result


def validate_resources(output):
    terminal=read_json(output/"terminal-resource.json")
    if terminal.get("terminal_error") is not None or "terminal_snapshot_error" in terminal:
        raise ValueError("tokenizer resource measurement did not complete")
    rows=[json.loads(line) for line in (output/"resource-samples.jsonl").read_text().splitlines()]
    measured=[]
    for row in rows:
        if type(row) is not dict:
            raise ValueError("invalid tokenizer resource sample")
        if "target_bytes" in row:
            measured.append(row)
        elif (set(row)!={"du_error","du_exit","partial_stdout","attempt","target"}
              or type(row["du_exit"]) is not int or type(row["attempt"]) is not int
              or row["attempt"] not in (0,1,2)
              or any(type(row[k]) is not str for k in ("du_error","partial_stdout","target"))):
            raise ValueError("invalid tokenizer resource error receipt")
    if not measured or terminal.get("final")!=measured[-1]:
        raise ValueError("missing tokenizer resource samples")
    for row in measured:
        if (set(row)!={"seconds","free","target_bytes"} or type(row["free"]) is not int
            or type(row["target_bytes"]) is not int or row["free"]<MIN_FREE
            or not 0<=row["target_bytes"]<=MAX_BYTES
            or type(row["seconds"]) not in (int,float) or not 0<=row["seconds"]<=MAX_SECONDS):
            raise ValueError("invalid tokenizer resource observation")
    if (terminal.get("max_sampled_target_bytes")!=max(x["target_bytes"] for x in measured)
        or terminal.get("min_sampled_free")!=min(x["free"] for x in measured)
        or terminal.get("max_sampled_gap_seconds")!=max(
            (b["seconds"]-a["seconds"] for a,b in zip(measured,measured[1:])),default=None)
        or any(a["seconds"]>b["seconds"] for a,b in zip(measured,measured[1:]))):
        raise ValueError("inconsistent tokenizer resource receipt")
    return measured[-1]["seconds"]


def validate_phase_timing(output,stage_seconds):
    phases=read_json(output/"phase-timing.json")
    expected={"child_session_seconds","parent_raw_recompute_seconds"}
    if (type(phases) is not dict or set(phases)!=expected
        or any(type(x) not in (int,float) or not 0<x<=MAX_SECONDS
               for x in phases.values())
        or phases["child_session_seconds"]>SESSION_TIMEOUT
        or sum(phases.values())>stage_seconds):
        raise ValueError("invalid tokenizer phase timing receipt")
    return phases


def validate(output,base,candidate):
    """Recompute and require exact tokenizer comparison on the current live runner."""
    base,candidate=exact_revision(base),exact_revision(candidate)
    output=Path(output).resolve(strict=True)
    runner=runner_identity(candidate)
    if read_json(output/"runner.json")!=runner:
        raise ValueError("tokenizer runner/revision receipt mismatch")
    if read_json(output/"compiler.json")!=compiler_identity():
        raise ValueError("tokenizer compiler receipt mismatch")
    if sha(HELPERS/"tokenizer_wrapper.rs")!=WRAPPER_SHA:
        raise ValueError("tokenizer wrapper qualification identity mismatch")
    validate_phase_timing(output,validate_resources(output))
    paths=validate_provenance(output,base,candidate,runner)
    addresses=validate_outputs(output,paths)
    result=validate_session(output,paths,addresses)
    assessment=output/"assessment.json"
    if read_json(assessment)!=json.loads(json.dumps(result)):
        raise ValueError("stored tokenizer assessment differs from raw recomputation")
    return result
