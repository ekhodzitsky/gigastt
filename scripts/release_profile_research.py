#!/usr/bin/env python3
"""One exact hosted release-profile compile and legacy-reference screen."""
import hashlib
import importlib.util
import io
import json
import lzma
import math
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import tomllib

from pinned_asr_models import ASSETS_FILE, require_no_manifest, verify_model_file
from revision_build import executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent
BASE = "894eacea00edc8449043eb491d0f695b7b7ee9fc"
TREE = "8d854d67d0d0b2883801833da8988e075a3cdae1"
BRANCH = "refs/heads/research/release-profile-thin-lto"
RUSTC = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
ORT_URL = "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2"
ORT_ARCHIVE_SHA = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678"
ORT_SHA = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
ORT_SIZE = 111701892
MAX_STAGE_SECONDS = 32 * 60
MAX_ROLE_SECONDS = 20 * 60
MAX_TARGET_BYTES = 8 * 1024**3
MIN_FREE = 8 * 1024**3
EVIDENCE = ROOT / "target/release-profile-research"
FILES = {"Cargo.toml", ".github/workflows/ci.yml",
         "scripts/release_profile_research.py", "scripts/test_release_profile_research.py",
         "scripts/encrypt-release-profile-research.py", "scripts/install-release-profile-research-age.sh"}
LOCK_SHA = "265fdea0d7e6afcf30583b014d34db9b58a9d4968e121b1cf2ad3d1024076515"
MANIFEST_SHA = {"base":"6d58fa32b6551fa328beef478605bc1ac818d893d9e1a6d6cc1c8f118f7019fc",
                "candidate":"1c678b7381904248d8607b4ce3d1e22731a1df396d5b1d7b29a49c760a471ac5"}
ASSETS_SHA = "2f08ab64a2b26261c20e94c7ed2b51772a93ccdca744608d184a7ad135756073"
BASELINE_SHA = "5c38980839f168d8603a0c6453025197bcdf89ef3a99148663b533d98f5091ee"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(*args, cwd=ROOT):
    return subprocess.check_output(["git", *args], cwd=cwd)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def exact_manifest(old, new):
    require(sha(old)==MANIFEST_SHA["base"] and sha(new)==MANIFEST_SHA["candidate"]
            and old.count(b"lto = true\n")==1
            and old.replace(b"lto = true\n",b'lto = "thin"\n',1)==new,
            "not the exact one-line release profile candidate")
    profiles=tomllib.loads(new.decode())["profile"]
    require(profiles["release"]=={"lto":"thin","codegen-units":1,"strip":True}
            and profiles["wheel"]=={"inherits":"release","strip":False}
            and "bench" not in profiles, "wrong actual release inheritance")


def preflight(head):
    require(os.environ.get("GITHUB_ACTIONS")=="true"
            and os.environ.get("GITHUB_JOB")=="qualify"
            and os.environ.get("RUNNER_ARCH")=="X64" and os.environ.get("RUNNER_NAME")
            and os.environ.get("GITHUB_REPOSITORY")=="ekhodzitsky/gigastt"
            and os.environ.get("GITHUB_REPOSITORY_ID")=="1206012161"
            and os.environ.get("GITHUB_REF")==BRANCH
            and os.environ.get("GITHUB_RUN_ATTEMPT")=="1"
            and os.environ.get("GITHUB_EVENT_NAME")=="workflow_dispatch"
            and os.environ.get("GITHUB_SHA")==head
            and re.fullmatch("[0-9a-f]{40}",head)
            and re.fullmatch("[1-9][0-9]*",os.environ.get("GITHUB_RUN_ID","")),
            "wrong research dispatch identity")
    require(git("rev-parse","HEAD").decode().strip()==head
            and git("show","-s","--format=%P",head).decode().strip()==BASE
            and git("rev-parse",BASE+"^{tree}").decode().strip()==TREE
            and not git("status","--porcelain"),"wrong exact source")
    require(set(git("diff","--name-only",BASE,head).decode().splitlines())==FILES,
            "unexpected research diff")
    exact_manifest(git("show",BASE+":Cargo.toml"),(ROOT/"Cargo.toml").read_bytes())
    require(file_sha(ROOT/"Cargo.lock")==LOCK_SHA
            and file_sha(ASSETS_FILE)==ASSETS_SHA
            and file_sha(ROOT/"crates/gigastt/tests/benchmark_baseline.json")==BASELINE_SHA,
            "locked input identity changed")
    return {"base":BASE,"base_tree":TREE,"head":head,"tree":git("rev-parse","HEAD^{tree}").decode().strip(),
            "run":int(os.environ["GITHUB_RUN_ID"]),"attempt":1,"runner":os.environ["RUNNER_NAME"],
            "job":os.environ["GITHUB_JOB"],"profile":MANIFEST_SHA,
            "lock_sha256":LOCK_SHA,"assets_sha256":ASSETS_SHA,"baseline_sha256":BASELINE_SHA}


def toolchain():
    rustc = subprocess.check_output(["rustc", "-vV"], text=True)
    cargo = subprocess.check_output(["cargo", "-V"], text=True).strip()
    require(f"commit-hash: {RUSTC}" in rustc.splitlines()
            and rustc.splitlines()[0].startswith("rustc 1.100.1 ")
            and "host: x86_64-unknown-linux-gnu" in rustc.splitlines()
            and cargo == "cargo 1.100.1 (3acc79c0c 2026-11-05)", "wrong toolchain")
    require(len(os.sched_getaffinity(0)) == 4 and os.environ.get("RUNNER_OS") == "Linux"
            and os.environ.get("RUSTUP_TOOLCHAIN") == "1.100.1-x86_64-unknown-linux-gnu"
            and os.environ.get("CARGO_INCREMENTAL") == "0"
            and re.fullmatch(r"[0-9]+(?:\.[0-9]+)+",os.environ.get("ImageVersion","")),
            "wrong hosted CPU class or build environment")
    for name in ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "CARGO_BUILD_RUSTFLAGS",
                 "RUSTC", "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "CARGO_TARGET_DIR",
                 "ORT_LIB_PATH", "ORT_LIB_LOCATION", "ORT_SKIP_DOWNLOAD", "ORT_OFFLINE",
                 "CARGO_NET_OFFLINE", "XDG_CACHE_HOME", "CARGO_BUILD_TARGET",
                 "CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER"):
        require(not os.environ.get(name), f"unexpected override: {name}")
    require(not any(key.startswith(("CARGO_PROFILE_","CARGO_BUILD_","ORT_","OPENSSL_"))
                    for key in os.environ), "unexpected profile/native override")
    cargo_home=Path(os.environ.get("CARGO_HOME",str(Path.home()/".cargo")))
    config_roots={cargo_home}
    for start in (ROOT,Path(tempfile.gettempdir())):
        config_roots.update(path/".cargo" for path in (start,*start.parents))
    require(not any((directory/name).exists() for directory in config_roots for name in ("config","config.toml")),
            "unexpected Cargo configuration")
    fields = {"Architecture:", "CPU(s):", "Vendor ID:", "Model name:", "CPU family:", "Model:",
              "Thread(s) per core:", "Core(s) per socket:", "Socket(s):", "Stepping:", "Flags:"}
    topology = {row["field"]: row["data"] for row in
                json.loads(subprocess.check_output(["lscpu","--json"], text=True))["lscpu"]
                if row["field"] in fields}
    require(set(topology) == fields and topology["Architecture:"] == "x86_64",
            "incomplete CPU identity")
    cgroup = Path("/sys/fs/cgroup")
    memberships = [line.removeprefix("0::") for line in Path("/proc/self/cgroup").read_text().splitlines()
                   if line.startswith("0::")]
    require(len(memberships)==1, "wrong cgroup membership")
    leaf = (cgroup/memberships[0].lstrip("/")).resolve(strict=True)
    require(leaf.is_relative_to(cgroup), "wrong cgroup path")
    quotas = [(directory/"cpu.max").read_text().strip()
              for directory in (leaf,*leaf.parents) if directory.is_relative_to(cgroup)
              and (directory/"cpu.max").is_file()]
    require(quotas and all(re.fullmatch(r"(?:max|[0-9]+) [0-9]+",quota) for quota in quotas),
            "invalid CPU quota")
    require(all(quota.startswith("max ") or int(quota.split()[0])>=4*int(quota.split()[1]) for quota in quotas),
            "runner has fewer than four effective CPUs")
    identity = {
        "rustc": rustc, "cargo": cargo, "image": os.environ["ImageVersion"],
        "cpu_quotas": quotas, "cargo_incremental": os.environ["CARGO_INCREMENTAL"],
        "cpu": topology,
        "affinity": sorted(os.sched_getaffinity(0)),
        "protoc": subprocess.check_output(["protoc","--version"], text=True).strip(),
    }
    for name in ("rustc", "cargo"):
        where = Path(subprocess.check_output(["rustup","which",name], text=True).strip())
        identity[name+"_sha256"] = file_sha(where)
    identity["native_tools"]={name:{"version_sha256":sha(subprocess.check_output([shutil.which(name),"--version"])),
                                  "binary_sha256":file_sha(Path(shutil.which(name)))}
                              for name in ("cc","ld","readelf")}
    identity["loader_sha256"]=file_sha(Path("/lib64/ld-linux-x86-64.so.2"))
    return identity


def native_archive():
    """Seed the exact ordinary canonical ORT cache before either timed build."""
    directory = Path.home()/".cache/ort.pyke.io/dfbin/x86_64-unknown-linux-gnu"/ORT_ARCHIVE_SHA
    archive = directory/"libonnxruntime.a"
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=directory.parent) as raw:
            temp = Path(raw)
            packed = temp/"archive"
            subprocess.run(["curl","--silent","--show-error","--fail","--location","--proto", "=https",
                            "--proto-redir","=https","--connect-timeout","10","--max-time","50",
                            "--max-filesize","10744417","--output",str(packed),ORT_URL],
                           check=True,timeout=60)
            require(packed.stat().st_size == 10744417 and file_sha(packed) == ORT_ARCHIVE_SHA,
                    "wrong native download")
            decoder = lzma.LZMADecompressor(format=lzma.FORMAT_RAW,
                       filters=[{"id":lzma.FILTER_LZMA2,"dict_size":64*1024**2}])
            data = decoder.decompress(packed.read_bytes(), max_length=111703553)
            require(decoder.eof and not decoder.unused_data and len(data) == 111703552,
                    "unexpected native archive content size")
            extracted = temp/"extracted"
            extracted.mkdir()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:") as tar:
                members = tar.getmembers()
                require(len(members) == 1, "unexpected native members")
                member, = members
                require(member.name == archive.name and member.type == tarfile.REGTYPE and member.size == ORT_SIZE
                        and not member.pax_headers and not member.sparse and not member.linkname
                        and member.offset == 0 and member.offset_data == 512
                        and len(data[member.offset_data+(member.size+511)//512*512:]) >= 1024
                        and not any(data[member.offset_data+(member.size+511)//512*512:]),
                        "wrong native member")
                (extracted/archive.name).write_bytes(tar.extractfile(member).read())
            require(file_sha(extracted/archive.name) == ORT_SHA, "wrong native member hash")
            extracted.rename(directory)
    require(directory.is_dir() and directory.resolve() == directory
            and {file.name for file in directory.iterdir()} == {archive.name}
            and archive.is_file() and not archive.is_symlink() and archive.stat().st_size == ORT_SIZE
            and file_sha(archive) == ORT_SHA, "wrong native cache")
    return archive


def allocated(path):
    """Count allocated blocks, tolerating only files removed mid-Cargo scan."""
    blocks = path.lstat().st_blocks
    seen = set()
    def onerror(error):
        if not isinstance(error,FileNotFoundError):
            raise error
    for root, directories, files in os.walk(path,onerror=onerror):
        for name in (*directories,*files):
            try:
                entry = (Path(root)/name).lstat()
            except FileNotFoundError:
                # A transient rustc output can disappear during the walk.
                continue
            if not stat.S_ISDIR(entry.st_mode) and entry.st_nlink > 1:
                identity = entry.st_dev,entry.st_ino
                if identity in seen:
                    continue
                seen.add(identity)
            blocks += entry.st_blocks
    return blocks*512


def remaining(start):
    left=MAX_STAGE_SECONDS-(time.monotonic()-start)
    require(left>0,"early-screen wall budget exhausted")
    return left


def guarded(command, source, target, output, label, start, limit=MAX_ROLE_SECONDS, env=None, byte_limit=MAX_TARGET_BYTES):
    """Bound the exact operation plus target and free-space growth."""
    mark=time.monotonic()
    with (output/f"{label}.jsonl").open("xb") as stdout, (output/f"{label}.stderr").open("xb") as stderr, \
            (output/f"{label}-resources.jsonl").open("x") as samples:
        with subprocess.Popen(command,cwd=source,env=env,stdout=stdout,stderr=stderr,start_new_session=True) as proc:
            try:
                while True:
                    elapsed=time.monotonic()-mark
                    used=allocated(target) if target.exists() else 0
                    free=shutil.disk_usage(ROOT).free
                    samples.write(json.dumps({"seconds":elapsed,"bytes":used,"free":free})+"\n");samples.flush()
                    require(elapsed<limit and used<=byte_limit and free>=MIN_FREE,"operation resource cap")
                    remaining(start)
                    try:
                        code=proc.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    require(code==0 and time.monotonic()-mark<=limit and allocated(target)<=byte_limit
            and shutil.disk_usage(ROOT).free>=MIN_FREE,"operation failed or exceeded resource cap")
    remaining(start)


def build_receipt(log, expected, source, target, native):
    rows=[json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    completed=[row for row in rows if row.get("reason")=="build-finished"]
    require(len(completed)==1 and completed[0]["success"] is True,"incomplete Cargo build")
    artifacts=[row for row in rows if row.get("reason")=="compiler-artifact" and row.get("executable")
               and row["target"]["name"]==expected]
    require(len(artifacts)==1,"missing or duplicate intended executable")
    row,=artifacts
    profile=row["profile"]
    package=(source/"crates/gigastt").as_uri()
    require(row["package_id"]=="path+"+package+"#2.24.0","wrong actual package identity")
    require(row["fresh"] is False and profile["opt_level"]=="3" and profile["debug_assertions"] is False
            and profile["overflow_checks"] is False and profile["debuginfo"]==0,"wrong optimized artifact")
    if expected=="gigastt":
        require(row["target"]["kind"]==["bin"] and row["target"]["src_path"]==str(source/"crates/gigastt/src/main.rs")
                and {"default","v4-mkl","diarization","quantize"}==set(row["features"]),"wrong real release artifact")
    else:
        require(row["target"]["kind"]==["test"] and row["target"]["src_path"]==str(source/"crates/gigastt/tests/benchmark.rs")
                and set(row["features"])=={"default","diarization","quantize"},"wrong original quality gate artifact")
    native_rows=[x for x in rows if x.get("reason")=="build-script-executed"
                 and x.get("package_id")=="registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15"]
    require(len(native_rows)==1,"missing native Cargo receipt")
    n,=native_rows
    require(n["linked_libs"]==["stdc++","static=onnxruntime"] and n["linked_paths"]==[f"native={native.parent}"]
            and n["cfgs"]==["pyke"] and n["env"]==[] and file_sha(native)==ORT_SHA,"native link identity differs")
    return {"artifact":row,"native":n,"binary":executable_record(row["executable"],target),
            "build_log_sha256":file_sha(log),"nonfresh":sum(x.get("fresh") is False for x in rows
            if x.get("reason")=="compiler-artifact")}


def material(base_ms,candidate_ms,base_size,candidate_size,base_archive,candidate_archive):
    require(all(type(n) is int and n>0 for n in (base_ms,candidate_ms,base_size,candidate_size,base_archive,candidate_archive)),
            "invalid compile or artifact size receipt")
    saving=base_ms-candidate_ms
    return {"saved_ms":saving,"saved_ratio":saving/base_ms,"size_ratio":candidate_size/base_size,
            "archive_ratio":candidate_archive/base_archive,
            "pass":saving>=60000 and saving*5>=base_ms and candidate_size*10<=base_size*11
                   and candidate_archive*10<=base_archive*11}


def native_closure(binary):
    # Same accepted system ldd mechanism as the paired tokenizer plus strict
    # direct/transitive NEEDED completeness checks; no private path output.
    env={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C"}
    def call(*args):
        return subprocess.check_output(args,env=env,text=True,timeout=10)
    headers=call("/usr/bin/readelf","-lW",str(binary))
    interpreter=re.findall(r"Requesting program interpreter: ([^\]]+)\]",headers)
    require(interpreter==["/lib64/ld-linux-x86-64.so.2"],"wrong ELF interpreter")
    def needed(path):
        data=call("/usr/bin/readelf","-dW",str(path))
        names=re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]",data)
        require(len(names)==len(set(names))==data.count("(NEEDED)") and "(RUNPATH)" not in data
                and "(RPATH)" not in data and all("/" not in n and "onnxruntime" not in n for n in names),
                "unreviewed dynamic inputs")
        return set(names)
    direct=needed(binary)
    output=call("/usr/bin/ldd",str(binary))
    require("not found" not in output,"missing dynamic dependency")
    resolved={}
    for line in output.splitlines():
        parts=line.split()
        if not parts:continue
        name=parts[0]
        if name=="linux-vdso.so.1":continue
        filename=parts[2] if len(parts)>2 and parts[1]=="=>" else parts[0]
        require(filename.startswith("/"),"unknown native path")
        path=Path(filename).resolve(strict=True)
        require(path.is_file() and path.stat().st_uid==0 and not path.stat().st_mode&0o022
                and path.is_relative_to("/usr/lib"),"untrusted system dependency")
        key=name if parts[1:2]==["=>"] else path.name
        require(key not in resolved,"duplicate dynamic dependency")
        resolved[key]=path
    require(direct and direct<=resolved.keys() and all(needed(path)<=resolved.keys() for path in resolved.values()),
            "incomplete actual native closure")
    return {"interpreter_sha256":file_sha(Path(interpreter[0])),"needed":sorted(direct),
            "resolved_sha256":{name:file_sha(path) for name,path in sorted(resolved.items())}}


def loader_diagnostic(output):
    """Non-gating actual system ELF output; no application or model payload."""
    try:
        with tempfile.TemporaryDirectory(prefix="release-profile-loader-") as temp:
            path=Path(temp)/"true.elf";source=Path("/usr/bin/true")
            shutil.copyfile(source,path);path.chmod(0o600)
            run=subprocess.run(["/lib64/ld-linux-x86-64.so.2","--list",str(path)],
                env={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C"},capture_output=True,text=True,timeout=10)
            # This is not capture admission. Preserve exact system output only
            # if bounded and free of non-system absolute paths. The private
            # copied test name is replaced consistently if it appears.
            raw=(run.stdout+"\n"+run.stderr).replace(str(path),"<system-true-copy>")
            require(len(raw.encode())<=16384 and not re.search(r"(?:/home/|/root/|/tmp/|/run/user/)",raw),
                    "unreviewed diagnostic path")
            write_json(output/"system-loader-diagnostic.json",{"returncode":run.returncode,"stdout_stderr":raw,
                "system_true_sha256":file_sha(source),"loader_sha256":file_sha(Path("/lib64/ld-linux-x86-64.so.2")),
                "true_target":str(source.resolve(strict=True)),
                "packages":subprocess.check_output(["dpkg-query","-W","libc6","coreutils","binutils"],text=True,timeout=10)})
    except (OSError,ValueError,subprocess.SubprocessError):
        write_json(output/"system-loader-diagnostic.json",{"available":False})


def release_role(source,target,side,native,output,start):
    require(not target.exists(),"release target not fresh")
    mark=time.monotonic_ns();cpu_start=resource.getrusage(resource.RUSAGE_CHILDREN)
    args=["cargo","build","--release","--offline","--locked","--target","x86_64-unknown-linux-gnu",
          "-p","gigastt","--features","v4-mkl","--timings","--message-format=json","-j","4",
          "--target-dir",str(target)]
    guarded(args,source,target,output,f"{side}-release",start)
    receipt=build_receipt(output/f"{side}-release.jsonl","gigastt",source,target,native)
    binary=Path(receipt["binary"]["path"])
    require(binary==target/"x86_64-unknown-linux-gnu/release/gigastt","wrong release path")
    closure=native_closure(binary)
    elapsed=(time.monotonic_ns()-mark)//1000000
    cpu_end=resource.getrusage(resource.RUSAGE_CHILDREN)
    receipt["waited_child_cpu_seconds_including_guard"]=cpu_end.ru_utime+cpu_end.ru_stime-cpu_start.ru_utime-cpu_start.ru_stime
    receipt.update({"elapsed_ms":elapsed,"bytes":binary.stat().st_size,"native_closure":closure,
                    "source_manifest_sha256":file_sha(source/"Cargo.toml"),"command":args})
    timing,=target.glob("cargo-timings/cargo-timing-*.html")
    require(timing.stat().st_size<=3*1024**2,"timing report too large")
    shutil.copyfile(timing,output/f"{side}-timings.html")
    write_json(output/f"{side}-release-receipt.json",receipt)
    # Exact release member inventory and existing model-free packaged checker.
    with tempfile.TemporaryDirectory(prefix="release-profile-package-") as raw:
        temporary=Path(raw);stage=temporary/"stage";stage.mkdir()
        shutil.copy2(binary,stage/"gigastt")
        for name in ("LICENSE","NOTICE","README.md","CHANGELOG.md"):
            shutil.copyfile(source/name,stage/name)
        subprocess.run([sys.executable,str(source/"scripts/stage-opura-notices.py"),str(stage)],cwd=source,check=True,timeout=30)
        shutil.copyfile(source/"crates/gigastt-core/src/inference/v4/frontend/gigaam_v4_frontend.LICENSE",stage/"LICENSE-GigaAM-frontend")
        archive=temporary/"release.tar.gz"
        subprocess.run(["tar","--sort=name","--mtime=@0","--owner=0","--group=0","-C",str(stage),"-czf",str(archive),"."],
                       check=True,timeout=60)
        receipt["archive_bytes"]=archive.stat().st_size
        receipt["archive_sha256"]=file_sha(archive)
        with (output/f"{side}-package.log").open("wb") as stream:
            subprocess.run([sys.executable,str(source/"scripts/check-v4-release-binary.py"),"--archive",str(archive),
                            "--version",tomllib.loads((source/"Cargo.toml").read_text())["workspace"]["package"]["version"]],
                           cwd=source,stdout=stream,stderr=subprocess.STDOUT,check=True,timeout=min(120,remaining(start)))
        require((output/f"{side}-package.log").read_text().count("Packaged binary SHA-256: "+receipt["binary"]["sha256"])==1
                and file_sha(binary)==receipt["binary"]["sha256"],"packaged or release ELF changed")
    write_json(output/f"{side}-release-receipt.json",receipt)
    return receipt


def clean_env():
    return {k:v for k,v in os.environ.items() if not k.startswith(("GIGASTT_","ORT_","OMP_","POLYVOICE_","LD_","MKL_"))}


def legacy_inputs(binary,work,output,start):
    spec=importlib.util.spec_from_file_location("asr_assets",ROOT/"scripts/asr-performance.py")
    assets=importlib.util.module_from_spec(spec);spec.loader.exec_module(assets)
    require(file_sha(ASSETS_FILE)==ASSETS_SHA,"ASR asset pin changed")
    require(shutil.disk_usage(ROOT).free>=MIN_FREE+4*1024**3,"insufficient model scratch space")
    model_root=work/"downloaded";model_root.mkdir()
    for head in assets.HEADS:
        model=model_root/head
        guarded([str(binary),"download","--model-dir",str(model),"--model-variant",head,"--skip-diarization"],
                work,work,output,f"{head}-provision",start,limit=240,env=clean_env(),byte_limit=4*1024**3)
        require_no_manifest(model,head)
        for name,h in assets.ASSETS["models"][head].items():verify_model_file(model/name,h,head+"/"+name)
    staged=work/"staged";staged.mkdir()
    staged_models=staged/"models";staged_models.mkdir()
    prior=os.environ.get("GIGASTT_ASR_MODELS")
    try:
        os.environ["GIGASTT_ASR_MODELS"]=str(model_root)
        assets.prepare_assets(staged_models,staged/"audio")
    finally:
        if prior is None:os.environ.pop("GIGASTT_ASR_MODELS",None)
        else:os.environ["GIGASTT_ASR_MODELS"]=prior
    for name,pin in assets.ASSETS["workload"].items():
        require(file_sha(staged/"audio"/name)==pin["sha256"],"wrong exact ASR fixture")
    require(allocated(work)<=4*1024**3 and shutil.disk_usage(ROOT).free>=MIN_FREE,"model scratch cap exceeded")
    for model in staged_models.rglob("*"):
        if model.is_file():model.chmod(0o400)
    return assets,staged


def cli_contract(value):
    require(type(value) is dict and set(value)=={"text","words","duration"} and isinstance(value["text"],str)
            and value["text"].strip() and type(value["duration"]) in (int,float) and math.isfinite(value["duration"])
            and value["duration"]>0 and type(value["words"]) is list and value["words"],"invalid public transcript")
    for word in value["words"]:
        require(type(word) is dict and isinstance(word["word"],str) and word["word"]
                and all(type(word[k]) in (int,float) and math.isfinite(word[k]) for k in ("start","end","confidence"))
                and 0<=word["start"]<=word["end"] and 0<=word["confidence"]<=1,"invalid public word")
    return {"text":value["text"],"words":[word["word"] for word in value["words"]],"duration":value["duration"]}


def legacy_cli(records,assets,staged,output,start):
    # Fixed source/fixture and model pin inventory, each role a fresh process.
    results={}
    for side in ("base","candidate"):
        shutil.copytree(staged/"models",staged/f"cli-{side}-models",copy_function=os.link)
    require(allocated(staged.parent)<=4*1024**3 and shutil.disk_usage(ROOT).free>=MIN_FREE,"model scratch cap exceeded")
    for head in assets.HEADS:
        for name in assets.CASES:
            for side in ("base","candidate"):
                binary=Path(records[side]["binary"]["path"])
                require(file_sha(binary)==records[side]["binary"]["sha256"],"public binary changed")
                cmd=[str(binary),"--offline","transcribe",str(staged/"audio"/name),"--model-dir",
                     str(staged/f"cli-{side}-models"/head),"--model-variant",head,"--encoder-intra-threads","1",
                     "--file-window-concurrency","1","--punctuation","off","--itn","off","--format","json"]
                env=clean_env();env["RUST_LOG"]="error"
                log=output/f"{side}-{head}-{name}.stderr"
                with log.open("wb") as errors:
                    measured=subprocess.run(cmd,cwd=staged,env=env,stdout=subprocess.PIPE,stderr=errors,timeout=min(120,remaining(start)))
                (output/f"{side}-{head}-{name}.log").write_bytes(measured.stdout)
                measured.check_returncode()
                value=json.loads(measured.stdout);write_json(output/f"{side}-{head}-{name}.json",value)
                results[side,head,name]=cli_contract(value)
                require(file_sha(binary)==records[side]["binary"]["sha256"],"public binary changed")
                require(allocated(staged.parent)<=4*1024**3 and shutil.disk_usage(ROOT).free>=MIN_FREE,"model scratch cap exceeded")
            require(results["base",head,name]==results["candidate",head,name],"public lexical sequence or duration differs")
    for side in ("base","candidate"):
        assets.verify_model_files(staged/f"cli-{side}-models")
    return len(results)


def quality_details(value,manifest):
    require(type(value) is dict and value.get("pass") is True and value.get("status")=="measured"
            and value.get("skipped") is False and value.get("set")=="bundled" and value.get("samples")==15,
            "original quality gate incomplete")
    rows=value["details"]
    require(type(rows) is list and len(rows)==len(manifest)==15,"missing full quality detail inventory")
    for row,ref in zip(rows,manifest,strict=True):
        require(row["file"]==ref["filename"] and row["reference"]==ref["reference"]
                and isinstance(row["hypothesis"],str),"wrong reference or missing hypothesis")
    return rows


def quality_role(source,target,side,native,staged,output,start):
    # Same required harness, unchanged flags, baseline and hosted summary check.
    args=["cargo","test","--release","--offline","--locked","--target","x86_64-unknown-linux-gnu","-p","gigastt","--test","benchmark","--no-run",
          "--message-format=json","-j","4","--target-dir",str(target)]
    guarded(args,source,target,output,f"{side}-quality-build",start)
    receipt=build_receipt(output/f"{side}-quality-build.jsonl","benchmark",source,target,native)
    binary=Path(receipt["binary"]["path"])
    receipt["native_closure"]=native_closure(binary)
    write_json(output/f"{side}-quality-receipt.json",receipt)
    home=staged/f"quality-{side}-home";models=home/".gigastt/models";models.parent.mkdir(parents=True)
    shutil.copytree(staged/"models/rnnt",models,copy_function=os.link)
    require(allocated(staged.parent)<=4*1024**3 and shutil.disk_usage(ROOT).free>=MIN_FREE,"model scratch cap exceeded")
    env=clean_env();env.update(HOME=str(home),GIGASTT_OFFLINE="1")
    with (output/f"{side}-quality-run.stderr").open("wb") as errors:
        measured=subprocess.run([str(binary),"--run","--required"],cwd=source,env=env,stdout=subprocess.PIPE,stderr=errors,
                                timeout=min(300,remaining(start)))
    (output/f"{side}-quality-run.log").write_bytes(measured.stdout)
    measured.check_returncode()
    lines=[line for line in measured.stdout.splitlines() if line.startswith(b"{")]
    require(len(lines)==1,"missing or duplicate required quality summary")
    value=json.loads(lines[0]);manifest=json.loads((source/"crates/gigastt/tests/fixtures/manifest.json").read_text())
    details=quality_details(value,manifest)
    with (output/f"{side}-quality-summary.log").open("wb") as summary:
        subprocess.run([sys.executable,str(source/"scripts/check-wer-summary.py"),lines[0].decode()],cwd=source,
                       stdout=summary,stderr=subprocess.STDOUT,check=True,timeout=30)
    require(allocated(staged.parent)<=4*1024**3 and shutil.disk_usage(ROOT).free>=MIN_FREE,"model scratch cap exceeded")
    for name,pin in json.loads(ASSETS_FILE.read_text())["models"]["rnnt"].items():
        verify_model_file(models/name,pin,"quality/rnnt/"+name)
    require(file_sha(binary)==receipt["binary"]["sha256"],"quality binary changed")
    write_json(output/f"{side}-quality-receipt.json",receipt)
    return details


def compile_admission(records, output):
    base,candidate=(records[s] for s in ("base","candidate"))
    gate=material(base["elapsed_ms"],candidate["elapsed_ms"],base["bytes"],candidate["bytes"],
                  base["archive_bytes"],candidate["archive_bytes"])
    write_json(output/"compile-assessment.json",gate)
    require(base["native_closure"]==candidate["native_closure"],"release native closure changed")
    require(gate["pass"],"compile saving or size gate failed; no model calls")
    return gate


def qualify(head):
    output=EVIDENCE;output.mkdir(exist_ok=False,parents=True);start=time.monotonic()
    write_json(output/"source.json",preflight(head))
    identity=toolchain();write_json(output/"toolchain.json",identity)
    loader_diagnostic(output)
    native=native_archive()
    # Public registry sources only; both measured builds use CLI --offline.
    subprocess.run(["cargo","fetch","--locked","--target","x86_64-unknown-linux-gnu"],cwd=ROOT,check=True,timeout=180)
    records={};sources={};targets={}
    with tempfile.TemporaryDirectory(prefix="release-profile-work-") as raw:
        work=Path(raw)
        try:
            for side,rev in (("base",BASE),("candidate",head)):
                source=work/side;git("worktree","add","--detach",str(source),rev);sources[side]=source
                target=target_directory(ROOT/"target/release-profile-builds",side,rev);targets[side]=target
                require(file_sha(source/"Cargo.toml")==MANIFEST_SHA[side] and file_sha(source/"Cargo.lock")==LOCK_SHA,
                        "wrong role profile or lock")
                records[side]=release_role(source,target,side,native,output,start)
            gate=compile_admission(records,output)
            require(toolchain()==identity,"runner identity changed before legacy screen")
            assets,staged=legacy_inputs(Path(base["binary"]["path"]),work,output,start)
            cli_count=legacy_cli(records,assets,staged,output,start)
            quality={side:quality_role(sources[side],targets[side],side,native,staged,output,start)
                     for side in ("base","candidate")}
            require(quality["base"]==quality["candidate"],"original quality details differ")
            require(json.loads((output/"base-quality-receipt.json").read_text())["native_closure"]==
                    json.loads((output/"candidate-quality-receipt.json").read_text())["native_closure"],
                    "original quality binary native closure differs")
            for side,record in records.items():
                require(not git("status","--porcelain",cwd=sources[side]) and
                        file_sha(Path(record["binary"]["path"]))==record["binary"]["sha256"],
                        "release source or binary changed")
            for name,pin in assets.ASSETS["workload"].items():
                require(file_sha(staged/"audio"/name)==pin["sha256"],"legacy fixture changed")
            assets.verify_model_files(staged/"models")
            require(toolchain()==identity and file_sha(native)==ORT_SHA,"runner or native identity changed")
            write_json(output/"result.json",{"compile":gate,"public_cli_invocations":cli_count,
                       "quality_details_each":15,"scope":"early screen only; complete runtime and v4 qualification pending"})
        finally:
            for source in reversed(list(sources.values())):git("worktree","remove","--force",str(source))


if __name__=="__main__":
    require(len(sys.argv)==2,"expected exact research head")
    qualify(sys.argv[1])
