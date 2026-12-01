"""One standard hosted-job experiment; not a protected benchmark."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import ratio_preflight as plan

BASE = "0bc15da229f0ca2d8197195cab12b7f33812e0f2"
CANDIDATE = "3d3ea51f35cb5ff77986c0002f090205f95ec8c2"
EXPECTED_CORE = "381779044d59d76cf5ba38fb699d2af3db7a57f10f9a126dac111bb6a889c205"
EXPECTED_LOCK = "290490459dba4980f971c13ce8ca6d5e6be0bba1d3b63971bd3c5bf459c65207"
EXPECTED_CHANGED_CORE = "fe86c6623aefd656cacfc8942b0cf3286697eb84918d02b374c5b941357d18b4"
EXPECTED_BENCH = "5d2fcef9010614f0f8c6d627e9e2e2005f4423daffc1d87c85b25286e109274c"
HELPERS = Path(__file__).resolve().parent
ROOT = Path.cwd()
MIN_FREE = 3 * 2**30
MAX_TARGET = 12 * 2**30
MAX_SECONDS = 35 * 60
TOOLCHAIN = "1.100.1-x86_64-unknown-linux-gnu"
RUSTC_PREFIX = "rustc 1.100.1 (20ddd0171 2026-11-25)"
RUSTC_COMMIT = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
OVERLAY = b'\n[[example]]\nname = "tokenizer_crossover"\ncrate-type = ["cdylib"]\nrequired-features = ["__internals"]\n'
EXPECTED_STATUS = (b" M crates/gigastt-core/Cargo.toml",
                   b"?? crates/gigastt-core/examples/tokenizer_crossover.rs")
CHANGED_STATUS = (EXPECTED_STATUS[0],b" M crates/gigastt-core/src/inference/tokenizer.rs",
                  EXPECTED_STATUS[1])
CHANGED_ANCHOR = b"    pub fn decode(&self, ids: &[usize]) -> String {\n        let mut text = String::new();\n"
CHANGED_REPLACEMENT = b"""    pub fn decode(&self, ids: &[usize]) -> String {
        // Diagnostic-only known work increase. The first actual decode is
        // retained by black_box; the second returns the original output.
        std::hint::black_box(self.decode_once(ids));
        self.decode_once(ids)
    }

    fn decode_once(&self, ids: &[usize]) -> String {
        let mut text = String::new();
"""
ROLES=("base","candidate","changed_core")
OUTPUT_PINS={
    "64":{"bytes":145,"sha256":"c72f0aaf4b721daa6f3e028b307a95131c6e5ace623d42f0cdbbfc2da6cc1f6d"},
    "1024":{"bytes":2381,"sha256":"849cf58a8e84993a4600d64c05acc7da1d6ccb4131d7404d2f3f7460eba1c75a"},
    "edge-0":{"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    "edge-1":{"bytes":0,"sha256":"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
    "edge-2":{"bytes":20,"sha256":"7e244c968aa0ca39fbdd90a47a78df20b3afbf7f75f8f3c6963e3600c33af06a"},
    "edge-3":{"bytes":24,"sha256":"ba31ec520813a5000f9af2c87f52a7c5754ebf14d63a075255f537108aee67ff"},
}


def run(args, **kw):
    return subprocess.check_output(args, text=True, **kw).strip()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource_event(event):
    output=ROOT/"crossover-result"
    if output.is_dir():
        with (output/"resource-samples.jsonl").open("a") as log:
            log.write(json.dumps(event)+"\n")


def target_size(path):
    if not path.exists():
        return 0
    for attempt in range(3):
        result = subprocess.run(["du", "-s", "--block-size=1", str(path)],
                                capture_output=True, text=True, timeout=10)
        if result.returncode == 0 and result.stdout:
            fields=result.stdout.split()
            if len(fields)>=2 and fields[0].isdigit():
                return int(fields[0])
        resource_event({"du_error":result.stderr, "du_exit":result.returncode,
                        "partial_stdout":result.stdout,"attempt":attempt,
                        "target":path.name,"monotonic":time.monotonic()})
        if attempt<2:
            time.sleep(0.1)
    raise RuntimeError("target size unavailable after bounded retry")


def guard(work, targets, start):
    stat = os.statvfs(work)
    free = stat.f_bavail * stat.f_frsize
    try:
        total = sum(target_size(t) for t in targets)
    except Exception as exc:
        resource_event({"error":str(exc),"free":free,"seconds":time.monotonic()-start})
        raise
    resource_event({"free":free,"target_bytes":total,"seconds":time.monotonic()-start})
    # Stop with a 256 MiB headroom on both limits; neither partial du output
    # nor an unavailable metric can qualify this diagnostic.
    if free <= MIN_FREE + 256*2**20 or total >= MAX_TARGET-256*2**20 or time.monotonic() - start >= MAX_SECONDS:
        raise RuntimeError(f"resource guard: free={free} target={total}")
    return free, total


def record_terminal_resources(error):
    output=ROOT/"crossover-result"
    work=Path(os.environ["RUNNER_TEMP"])/"tokenizer-qualification-immutable"
    if not output.is_dir() or not work.is_dir():
        return
    stat=os.statvfs(work)
    free=stat.f_bavail*stat.f_frsize
    final={"terminal_error":str(error) if error else None,"final_free":free}
    try:
        final["final_target_bytes"]=sum(target_size(work/(r+"-target")) for r in ROLES)
    except Exception as exc:
        final["terminal_size_error"]=str(exc)
    samples=output/"resource-samples.jsonl"
    rows=[json.loads(line) for line in samples.read_text().splitlines()] if samples.exists() else []
    values=[r["target_bytes"] for r in rows if "target_bytes" in r]
    frees=[r["free"] for r in rows if "free" in r]
    if "final_target_bytes" in final:values.append(final["final_target_bytes"])
    frees.append(free)
    final["max_sampled_target_bytes"]=max(values) if values else None
    final["min_sampled_free"]=min(frees)
    (output/"terminal-resource.json").write_text(json.dumps(final,indent=2)+"\n")


def changed_core_bytes(original):
    if original.count(CHANGED_ANCHOR)!=1:
        raise RuntimeError("changed-core control anchor mismatch")
    return original.replace(CHANGED_ANCHOR,CHANGED_REPLACEMENT)


def verify_source_overlay(source, manifest_before, wrapper, lock_hash, receipt, role, core_hash):
    # Porcelain is structured bytes: the first column is the index status,
    # including a significant ASCII space for an unstaged modification.
    raw = subprocess.check_output(
        ["git","status","--porcelain=v1","-z","--untracked-files=all"],
        cwd=source)
    receipt.write_bytes(raw)
    expected=CHANGED_STATUS if role=="changed_core" else EXPECTED_STATUS
    if role not in ROLES or not raw.endswith(b"\0") or tuple(raw[:-1].split(b"\0")) != expected:
        raise RuntimeError("unexpected source overlay diff; raw status retained")
    core=source/"crates/gigastt-core"
    if (core/"Cargo.toml").read_bytes() != manifest_before+OVERLAY:
        raise RuntimeError("manifest overlay bytes changed")
    if (core/"examples/tokenizer_crossover.rs").read_bytes() != wrapper:
        raise RuntimeError("diagnostic wrapper bytes changed")
    if sha(source/"Cargo.lock") != lock_hash:
        raise RuntimeError("Cargo.lock changed")
    if sha(core/"src/inference/tokenizer.rs")!=core_hash:
        raise RuntimeError("tokenizer source bytes changed")


def verify_toolchain():
    if os.environ.get("RUSTUP_TOOLCHAIN") != TOOLCHAIN:
        raise RuntimeError("missing exact Rustup environment override")
    active=run(["rustup","show","active-toolchain"])
    if active.split()[0] != TOOLCHAIN:
        raise RuntimeError("wrong active Rustup toolchain")
    if run(["rustc","-V"]) != RUSTC_PREFIX:
        raise RuntimeError("wrong compiler pin")
    if "commit-hash: "+RUSTC_COMMIT not in run(["rustc","-vV"]).splitlines():
        raise RuntimeError("wrong full compiler commit pin")
    for tool in ("rustc","cargo"):
        path=Path(run(["rustup","which",tool]))
        if path.parent.name != "bin" or path.parent.parent.name != TOOLCHAIN or path.name != tool:
            raise RuntimeError("wrong Rustup executable path")


def verify_output_receipt(path,vm,hashes,paths):
    receipt=json.loads(path.read_text())
    if (type(receipt) is not dict or set(receipt)!={"vm_slot","mode","before","after"}
        or type(receipt["vm_slot"]) is not int or receipt["vm_slot"]!=vm
        or receipt["mode"]!="timed" or receipt["before"]!=receipt["after"]):
        raise RuntimeError("missing or inconsistent pre/post output verification")
    rows=receipt["before"]
    expected_roles=("base","duplicate","candidate","changed_core")
    expected_hashes=(hashes["base_sha"],hashes["base_sha"],hashes["candidate_sha"],hashes["changed_core_sha"])
    if type(rows) is not list or len(rows)!=4:
        raise RuntimeError("missing output roles")
    addresses=[];inodes=[]
    for role,expected_hash,expected_path,row in zip(expected_roles,expected_hashes,paths,rows,strict=True):
        if (type(row) is not dict or set(row)!={"role","path","sha256","address","device","inode","outputs"}
            or row["role"]!=role or row["sha256"]!=expected_hash
            or row["path"]!=str(expected_path)
            or any(type(row[k]) is not int or row[k]<=0 for k in ("address","device","inode"))
            or row["outputs"]!=OUTPUT_PINS):
            raise RuntimeError("wrong output or module provenance")
        # Independently verify current files match the actual recorded inodes.
        stat=expected_path.stat()
        if (row["device"],row["inode"])!=(stat.st_dev,stat.st_ino):
            raise RuntimeError("module inode mismatch")
        addresses.append(row["address"]);inodes.append((row["device"],row["inode"]))
    if len(set(addresses))!=4 or len(set(inodes))!=4:
        raise RuntimeError("non-distinct module identities")
    return addresses


def verify_session_report(path,vm,hashes,expected_addresses):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if len(rows)!=len(list(plan.planned_blocks(vm)))+2:
        raise RuntimeError("incomplete raw session")
    header,outcome=rows[0],rows[-1]
    required={"vm_slot","cpu","allowed_cpus","library_addresses","base_sha","candidate_sha","changed_core_sha"}
    if type(header) is not dict or set(header)!=required:
        raise RuntimeError("wrong session header")
    addresses=header["library_addresses"]; allowed=header["allowed_cpus"]; cpu=header["cpu"]
    if (type(header["vm_slot"]) is not int or header["vm_slot"]!=vm
        or any(header[k]!=v for k,v in hashes.items())
        or type(addresses) is not list or len(addresses)!=4
        or any(type(x) is not int or x<=0 for x in addresses)
        or len(set(addresses))!=4 or addresses!=expected_addresses
        or type(allowed) is not list or not allowed
        or any(type(x) is not int or x<0 for x in allowed)
        or len(set(allowed))!=len(allowed)
        or type(cpu) is not int or cpu not in allowed):
        raise RuntimeError("wrong session provenance")
    recomputed=plan.assess(vm,rows[1:-1])
    if json.loads(json.dumps(recomputed))!=outcome:
        raise RuntimeError("wrong raw session assessment")
    return outcome


def main():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("hosted-only build; do not run on interactive workstation")
    start = time.monotonic()
    work = Path(os.environ["RUNNER_TEMP"]) / "tokenizer-qualification-immutable"
    work.mkdir()
    output = ROOT / "crossover-result"
    output.mkdir()
    vm=os.environ.get("VM_SLOT")
    if vm not in ("0","1"):
        raise RuntimeError("missing exact VM slot")
    identity={key:os.environ.get(key) for key in (
        "RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","GITHUB_RUN_ID",
        "GITHUB_RUN_ATTEMPT","GITHUB_JOB","GITHUB_SHA")}
    if (not all(identity.values()) or identity["RUNNER_OS"]!="Linux"
        or identity["RUNNER_ARCH"]!="X64" or identity["GITHUB_RUN_ATTEMPT"]!="1"
        or identity["GITHUB_SHA"]!=run(["git","rev-parse","HEAD"])):
        raise RuntimeError("missing or unsupported runner/run identity")
    (output/"runner.json").write_text(json.dumps({
        "vm_slot":int(vm),"runner":identity},indent=2)+"\n")
    # No dependency cache or build artifact reuse across the two revisions.
    for cmd, name in ((["rustc", "-vV"],"rustc"),(["cargo","-V"],"cargo"),
                      (["uname","-a"],"uname"),(["lscpu"],"lscpu")):
        (output / (name+".txt")).write_text(run(cmd)+"\n")
    verify_toolchain()
    (output/"active-toolchain.txt").write_text(run(["rustup","show","active-toolchain"])+"\n")
    for name, path in (("proc-stat-before","/proc/stat"),
                       ("perf-paranoid","/proc/sys/kernel/perf_event_paranoid")):
        (output/(name+".txt")).write_text(Path(path).read_text())
    if shutil.which("perf"):
        probe = subprocess.run(["perf","stat","-x",",","-e","cycles:u,ref-cycles:u,instructions:u","--","true"],
            stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        (output/"perf-capability.txt").write_text(f"exit={probe.returncode}\n"+probe.stdout)
    else:
        (output/"perf-capability.txt").write_text("perf unavailable\n")
    targets = [work/(role+"-target") for role in ROLES]
    libraries = []
    provenance = []
    for role, revision, target in zip(ROLES,(BASE,CANDIDATE,BASE),targets,strict=True):
        guard(work, targets, start)
        source = work / (role+"-source")
        run(["git","worktree","add","--detach",str(source),revision])
        if run(["git","-C",str(source),"rev-parse","HEAD"]) != revision:
            raise RuntimeError("source revision mismatch")
        if run(["git","-C",str(source),"status","--porcelain"]):
            raise RuntimeError("dirty pinned source")
        core=source/"crates/gigastt-core"
        if sha(core/"src/inference/tokenizer.rs") != EXPECTED_CORE or sha(core/"benches/tokenizer.rs") != EXPECTED_BENCH:
            raise RuntimeError("source pin mismatch")
        lock=sha(source/"Cargo.lock")
        if lock != EXPECTED_LOCK:
            raise RuntimeError("wrong lockfile bytes")
        manifest=core/"Cargo.toml"
        manifest_before=manifest.read_bytes()
        manifest_base=sha(manifest)
        example=core/"examples/tokenizer_crossover.rs"
        if example.exists():
            raise RuntimeError("diagnostic overlay collision")
        wrapper=(HELPERS/"tokenizer_qualification.rs").read_bytes()
        example.write_bytes(wrapper)
        with manifest.open("ab") as m:
            m.write(OVERLAY)
        core_hash=EXPECTED_CORE
        if role=="changed_core":
            tokenizer=core/"src/inference/tokenizer.rs"
            tokenizer.write_bytes(changed_core_bytes(tokenizer.read_bytes()))
            core_hash=EXPECTED_CHANGED_CORE
        verify_source_overlay(source,manifest_before,wrapper,lock,
                              output/(role+"-status-before.nul"),role,core_hash)
        metadata=json.loads(run(["cargo","metadata","--locked","--no-deps","--format-version","1"],cwd=source))
        pkg=next(x for x in metadata["packages"] if x["name"]=="gigastt-core")
        spec=next(x for x in pkg["targets"] if x["name"]=="tokenizer_crossover")
        if spec["crate_types"] != ["cdylib"] or spec["required-features"] != ["__internals"]:
            raise RuntimeError("wrong Cargo target contract")
        command=["cargo","build","--locked","--profile","bench","-p","gigastt-core",
                 "--features","__internals","--example","tokenizer_crossover",
                 "--target-dir",str(target)]
        environment={**os.environ,"CARGO_INCREMENTAL":"0"}
        with (output/(role+"-build.log")).open("wb") as log:
            p=subprocess.Popen(command,cwd=source,env=environment,stdout=log,
                stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while p.poll() is None:
                    guard(work,targets,start)
                    time.sleep(2)
                if p.returncode != 0:raise RuntimeError(role+" build failed")
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    try:p.wait(10)
                    except subprocess.TimeoutExpired:
                        os.killpg(p.pid,signal.SIGKILL);p.wait()
                # Preserve source status even if build/guard failed.  A
                # secondary overlay failure remains fail-closed and its raw
                # status is retained alongside the original build log.
                verify_source_overlay(source,manifest_before,wrapper,lock,
                                      output/(role+"-status-after.nul"),role,core_hash)
        binaries=list(target.glob("release/examples/libtokenizer_crossover.so"))
        if len(binaries)!=1:
            raise RuntimeError("expected single example shared-object path")
        library=work/(role+".so")
        shutil.copyfile(binaries[0],library)
        libraries.append(library)
        ldd = run(["ldd",str(library)])
        if "not found" in ldd:
            raise RuntimeError("missing native library")
        dynamic_hashes={}
        for line in ldd.splitlines():
            parts=line.split()
            path=parts[2] if len(parts)>2 and parts[1]=="=>" else parts[0]
            if path.startswith("/"):
                dynamic_hashes[path]=sha(Path(path))
        if not dynamic_hashes:
            raise RuntimeError("missing native dependency closure")
        (output/(role+"-elf.txt")).write_text(run(["readelf","-h","-d",str(library)])+"\n")
        provenance.append({"role":role,"source_revision":revision,
            "source_tree":run(["git","-C",str(source),"rev-parse","HEAD^{tree}"]),
            "lock_sha256":lock,"core_sha256":core_hash,"bench_sha256":EXPECTED_BENCH,
            "original_manifest_sha256":manifest_base,"overlay_manifest_sha256":sha(manifest),
            "overlay_source_sha256":sha(example),"library_sha256":sha(library),
            "dynamic_dependencies":ldd,"dynamic_sha256":dynamic_hashes,
            "target_bytes":target_size(target),"command":command})
        (output/"build-provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    base,candidate,changed=libraries
    if sha(base)!=sha(candidate) or sha(changed)==sha(base):
        raise RuntimeError("expected identical revision and distinct changed-core ELF")
    if not all(row["dynamic_sha256"]==provenance[0]["dynamic_sha256"] for row in provenance):
        raise RuntimeError("native dependency closure differs")
    duplicate=work/"base-duplicate.so"
    shutil.copyfile(base,duplicate)
    if sha(duplicate)!=sha(base) or base.stat().st_ino==duplicate.stat().st_ino:
        raise RuntimeError("wrong duplicate control")
    guard(work,targets,start)
    remaining=MAX_SECONDS-(time.monotonic()-start)
    phase_path=output/"phase-timing.json"
    phases={}
    phase_start=time.monotonic()
    try:
        subprocess.run([sys.executable,str(HELPERS/"qualification_driver.py"),
             "--vm",vm,"--base",str(base),"--duplicate",str(duplicate),
             "--candidate",str(candidate),"--changed-core",str(changed),
             "--base-sha",sha(base),"--candidate-sha",sha(candidate),
             "--changed-core-sha",sha(changed),"--output",str(output/"session.jsonl"),
             "--verification-output",str(output/"output-verification.json")],
             timeout=min(remaining,540),check=True)
    finally:
        phases["child_session_seconds"]=time.monotonic()-phase_start
        phase_path.write_text(json.dumps(phases,indent=2)+"\n")
    (output/"proc-stat-after.txt").write_text(Path("/proc/stat").read_text())
    guard(work,targets,start)
    hashes={"base_sha":sha(base),"candidate_sha":sha(candidate),"changed_core_sha":sha(changed)}
    addresses=verify_output_receipt(output/"output-verification.json",int(vm),hashes,
                                    (base,duplicate,candidate,changed))
    phase_start=time.monotonic()
    try:
        outcome=verify_session_report(output/"session.jsonl",int(vm),hashes,addresses)
    finally:
        phases["parent_raw_recompute_seconds"]=time.monotonic()-phase_start
        phase_path.write_text(json.dumps(phases,indent=2)+"\n")
    free,total=guard(work,targets,start)
    (output/"resource.json").write_text(json.dumps({"seconds":time.monotonic()-start,
         "free":free,"target_bytes":total,"model_calls":0},indent=2)+"\n")
    (output/"assessment.json").write_text(json.dumps(outcome,indent=2)+"\n")
    if outcome["control_pass"] is not True:
        raise RuntimeError("diagnostic controls inconclusive; no retry")


if __name__=="__main__":
    failure=None
    try:
        main()
    except BaseException as exc:
        failure=exc
        raise
    finally:
        if os.environ.get("GITHUB_ACTIONS")=="true":
            record_terminal_resources(failure)
