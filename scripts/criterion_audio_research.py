#!/usr/bin/env python3
"""Private, bounded same-host audio benchmark grouping qualification."""
import hashlib
import importlib.util
import io
import json
import lzma
import math
import os
from pathlib import Path
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time

from revision_build import build, executable_record, target_directory

ROOT = Path(__file__).resolve().parent.parent
BASE = "894eacea00edc8449043eb491d0f695b7b7ee9fc"
TREE = "8d854d67d0d0b2883801833da8988e075a3cdae1"
BRANCH = "refs/heads/research/criterion-audio-group-native-receipt"
RUSTC = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
BENCHES = Path("crates/gigastt-core/benches")
FILES = {
    ".github/workflows/ci.yml",
    str(BENCHES / "decode.rs"),
    str(BENCHES / "resample.rs"),
    str(BENCHES / "support/audio_group.rs"),
    str(BENCHES / "support/resample_workload.rs"),
    "scripts/criterion_audio_research.py",
    "scripts/test_criterion_audio_research.py",
    "scripts/encrypt-criterion-audio-research.py",
    "scripts/install-criterion-audio-research-age.sh",
}
CASES = {
    "decode": (
        "decode_audio/pcm16_wav_3s",
        "decode_audio/g722_wav_3s",
        "decode_audio/g711_alaw_wav_8k",
        "decode_audio/g711_mulaw_wav_8k",
        "decode_telephony_raw/raw_g722_3s",
        "decode_telephony_raw/raw_pcmu_8k",
    ),
    "resample": ("resample/48k_to_16k_1s", "resample/8k_to_16k_1s"),
}
EXPECTED = set(CASES["decode"] + CASES["resample"])
SCHEDULE = (("forward", "base", "candidate"),
            ("reverse", "candidate", "base"),
            ("control", "base", "base"))
FEATURES = {"__internals", "async-pool", "default", "diarization", "file-decode",
            "net", "quantize"}
ORT_URL = "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2"
ORT_ARCHIVE_SHA = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678"
ORT_SHA = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
ORT_SIZE = 111701892
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
EVIDENCE = ROOT / "target/criterion-audio-research"
spec = importlib.util.spec_from_file_location("gates", ROOT / "scripts/performance-gates.py")
gates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gates)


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


def preflight(head):
    require(os.environ.get("GITHUB_REPOSITORY") == "ekhodzitsky/gigastt"
            and os.environ.get("GITHUB_REF") == BRANCH
            and os.environ.get("GITHUB_RUN_ATTEMPT") == "1"
            and os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch"
            and os.environ.get("GITHUB_SHA") == head
            and os.environ.get("GITHUB_REPOSITORY_ID") == "1206012161"
            and re.fullmatch(r"[1-9][0-9]*",os.environ.get("GITHUB_RUN_ID",""))
            and re.fullmatch("[0-9a-f]{40}", head), "wrong dispatch identity")
    require(git("rev-parse", "HEAD").decode().strip() == head
            and git("show", "-s", "--format=%P", head).decode().strip() == BASE
            and git("rev-parse", BASE+"^{tree}").decode().strip() == TREE
            and not git("status", "--porcelain"), "unexpected source")
    require(set(git("diff", "--name-only", BASE, head).decode().splitlines()) == FILES,
            "unexpected research diff")
    old = lambda name: git("show", f"{BASE}:{BENCHES/name}").decode()
    new = lambda name: (ROOT/BENCHES/name).read_text()
    decode = old("decode.rs")
    decode_body = decode[decode.index("const TONE_SRC"):decode.index("criterion_group!(benches")]
    candidate = new("decode.rs")
    require(candidate[candidate.index("const TONE_SRC"):candidate.index("criterion_group!(decode_benches")] == decode_body,
            "decode workload body changed")
    resample = old("resample.rs")
    resample_body = resample[resample.index("/// Deterministic synthetic"):resample.index("criterion_group!(benches")].rstrip()
    grouped = new("support/resample_workload.rs")
    require(grouped[grouped.index("/// Deterministic synthetic"):].replace(
        "pub(super) fn bench_resample", "fn bench_resample").rstrip() == resample_body,
        "resample workload body changed")
    fixtures = {}
    for name in ("tone_src.wav", "g722_tone.wav", "g711_alaw_benchmark.alaw", "g711_mulaw_benchmark.ulaw"):
        rel = BENCHES.parent/"tests/fixtures/telephony"/name
        digest = file_sha(ROOT/rel)
        require(digest == sha(git("show",f"{BASE}:{rel}")), "fixture bytes changed")
        fixtures[str(rel)] = digest
    return {"head": head, "base": BASE, "repo_id": 1206012161,
            "run": int(os.environ["GITHUB_RUN_ID"]), "attempt": 1,
            "tree": git("rev-parse","HEAD^{tree}").decode().strip(),
            "base_tree": TREE, "decode_body_sha256": sha(decode_body.encode()),
            "resample_body_sha256": sha(resample_body.encode()), "fixtures": fixtures,
            "lock_sha256": file_sha(ROOT/"Cargo.lock")}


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


def native_link_record(rows, target, native):
    """Bind the actual Cargo 1.100.1 build-script unit, not an old path glob."""
    matching = [row for row in rows if row.get("reason")=="build-script-executed"
                and row.get("package_id")=="registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15"]
    require(len(matching)==1, "missing or duplicate native build-script receipt")
    row, = matching
    require(row["linked_libs"]==["stdc++","static=onnxruntime"]
            and row["linked_paths"]==[f"native={native.parent}"]
            and row["cfgs"]==["pyke"] and row["env"]==[], "wrong native Cargo link receipt")
    out = Path(row["out_dir"])
    require(out.is_absolute() and out.is_relative_to(target), "native output escaped revision target")
    relative = out.relative_to(target).parts
    require(len(relative)==5 and relative[:3]==("release","build","ort-sys")
            and re.fullmatch("[0-9a-f]{16}",relative[3]) and relative[4]=="out",
            "unexpected exact Cargo build-script layout")
    return row,out.parent/"run/stdout"


def native_link_output(rows, target, native):
    row,stdout = native_link_record(rows,target,native)
    out = Path(row["out_dir"])
    require(out.is_dir() and out.resolve(strict=True)==out
            and stdout.is_file() and not stdout.is_symlink() and stdout.resolve(strict=True)==stdout
            and 0<stdout.stat().st_size<=64*1024, "missing or invalid actual native stdout")
    directives = [line for line in stdout.read_text().splitlines()
                  if line.startswith(("cargo:rustc-link-","cargo:rustc-cfg="))]
    require(directives == ["cargo:rustc-cfg=pyke","cargo:rustc-link-lib=stdc++",
            f"cargo:rustc-link-search=native={native.parent}", "cargo:rustc-link-lib=static=onnxruntime"],
            "native stdout differs from actual Cargo link receipt")
    return row,stdout


def build_role(source, target, side, native, evidence):
    expected = {"decode", "resample"} if side == "base" else {"decode"}
    require(not target.exists(), "nonempty revision target")
    require(shutil.disk_usage(ROOT).free >= 16*1024**3, "insufficient build space")
    args = ["bench", "--offline", "-p", "gigastt-core", "--locked", "--features",
            "__internals", "--no-run", "--timings"]
    for name in sorted(expected):
        args += ["--bench", name]
    log = evidence/f"{side}-build.jsonl"
    started = time.monotonic_ns()
    record = build(source, target, args, log)
    elapsed_ms = (time.monotonic_ns()-started)//1_000_000
    record["elapsed_ms"] = elapsed_ms
    record["allocated_bytes"] = allocated(target)
    require(record["allocated_bytes"] <= 8*1024**3, "role build space budget exceeded")
    record["cargo_args"] = args
    write_json(evidence/f"{side}-build.json", record)
    require(record["tracked_diff_sha256"] == sha(b"") and 0 < elapsed_ms <= 18*60*1000,
            "dirty build source or role time budget exceeded")
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
    by_name = {}
    for row in rows:
        if row.get("reason") != "compiler-artifact" or not row.get("executable"):
            continue
        name = row["target"]["name"]
        require(name not in by_name and name in expected and row["target"]["kind"] == ["bench"]
                and Path(row["target"]["src_path"]) == source/BENCHES/f"{name}.rs"
                and row["fresh"] is False
                and row["profile"] == {"opt_level":"3","debuginfo":0,"debug_assertions":False,
                                       "overflow_checks":False,"test":True}
                and set(row["features"]) == FEATURES,
                "wrong actual Cargo artifact")
        by_name[name] = row
    require(set(by_name) == expected and len(record["executables"]) == len(expected)
            and {row["target"] for row in record["executables"]} == expected,
            "missing or extra physical executable")
    native_record,stdout = native_link_output(rows,target,native)
    require(file_sha(native)==ORT_SHA, "native archive changed")
    write_json(evidence/f"{side}-native.json",native_record)
    shutil.copyfile(stdout, evidence/f"{side}-native.log")
    timing, = target.glob("cargo-timings/cargo-timing-*.html")
    require(timing.is_file() and not timing.is_symlink() and timing.stat().st_size <= 3*1024**2,
            "unexpected build timing report")
    shutil.copyfile(timing, evidence/f"{side}-timings.html")
    return record


def guarded_build(source, target, side, native, evidence):
    """Use the existing build collector in one separately bounded process."""
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--role",
               str(source), str(target), side, str(native), str(evidence)]
    started = time.monotonic()
    with (evidence/f"{side}-resources.jsonl").open("x") as log:
        with subprocess.Popen(command, start_new_session=True) as proc:
            try:
                while True:
                    used = allocated(target) if target.exists() else 0
                    elapsed = time.monotonic()-started
                    free = shutil.disk_usage(ROOT).free
                    log.write(json.dumps({"seconds":elapsed,"allocated_bytes":used,"free_bytes":free})+"\n")
                    log.flush()
                    require(elapsed <= 18*60 and used <= 8*1024**3 and free >= 8*1024**3,
                            "role wall or space limit exceeded")
                    try:
                        status=proc.wait(timeout=5)
                        break
                    except subprocess.TimeoutExpired:
                        pass
                require(status==0 and time.monotonic()-started<=18*60, "role build failed or timed out")
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
    return json.loads((evidence/f"{side}-build.json").read_text())


def benchmark_command(record, side, group, baseline):
    require(group in CASES, "wrong logical group")
    target = group if side == "base" else "decode"
    rows = [row for row in record["executables"] if row["target"] == target]
    require(len(rows) == 1, "wrong executable selection")
    command = [rows[0]["path"],"--bench","--noplot","--save-baseline" if baseline else "--baseline","main"]
    return command, None if side == "base" else group


def validate_log(path, group):
    lines = ANSI.sub("", path.read_text()).splitlines()
    warmups = [m[1] for line in lines if (m := re.fullmatch(r"Benchmarking (.+): Warming up for 3\.0000 s", line))]
    samples = [m[1] for line in lines if (m := re.fullmatch(r"Benchmarking (.+): Collecting 100 samples in estimated [^ ]+ s \(.*\)", line))]
    require(warmups == list(CASES[group]) and samples == warmups, "wrong timed case inventory or configuration")


def validate_report(root, control):
    names = {str(path.relative_to(root)) for path in gates.criterion_benchmarks(root)}
    require(names == EXPECTED, "wrong logical Criterion measurement inventory")
    intervals = {}
    for name in sorted(names):
        case = root/name
        for version in ("main","new"):
            sample = json.loads((case/version/"sample.json").read_text())
            require(all(isinstance(sample[k],list) and len(sample[k]) == 100
                        and all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in sample[k])
                        for k in ("iters","times")), "wrong raw sample count")
            require(json.loads((case/version/"benchmark.json").read_text())["full_id"] == name,
                    "wrong benchmark identity")
        lower, upper = gates.criterion_interval(case)
        intervals[name] = [lower,upper]
    original_pass = all(lower <= gates.CRITERION_REGRESSION_LIMIT for lower, _ in intervals.values())
    try:
        require(gates.check_criterion(root) == len(EXPECTED), "wrong original gate count")
    except ValueError:
        if original_pass:
            raise
    else:
        require(original_pass, "original gate result disagrees with intervals")
    stable = not control or all(lower >= -gates.CRITERION_REGRESSION_LIMIT and
                    upper <= gates.CRITERION_REGRESSION_LIMIT for lower, upper in intervals.values())
    return {"intervals": intervals, "original_gate_pass": original_pass, "control_pass": stable}


def qualify(head):
    evidence = EVIDENCE
    evidence.mkdir(exist_ok=False,parents=True)
    source_identity = preflight(head)
    write_json(evidence/"source.json", source_identity)
    identity = toolchain()
    write_json(evidence/"toolchain.json", identity)
    native = native_archive()
    # Source acquisition occurs before the measured pair, not inside an arm.
    subprocess.run(["cargo","fetch","--locked","--target","x86_64-unknown-linux-gnu"],
                   cwd=ROOT,check=True,timeout=180)
    records, sources = {}, {}
    with tempfile.TemporaryDirectory(prefix="gigastt-criterion-audio-") as tmp:
        try:
            for side, revision in (("base",BASE),("candidate",head)):
                source = Path(tmp)/side
                git("worktree","add","--detach",str(source),revision)
                sources[side] = source
            for side, revision in (("base",BASE),("candidate",head)):
                target = target_directory(ROOT/"target/criterion-audio-builds",side,revision)
                record = guarded_build(sources[side],target,side,native,evidence)
                require(record["source_revision"] == revision
                        and record["source_tree"] == (TREE if side=="base" else source_identity["tree"]),
                        "wrong revision identity")
                records[side] = record
            # Preserve fixed original per-group process order, independent report directories.
            assessments = {}
            for name, first, second in SCHEDULE:
                report = evidence/name
                report.mkdir()
                for group in CASES:
                    for index, side in enumerate((first,second)):
                        cmd, selected = benchmark_command(records[side],side,group,index==0)
                        env = {**os.environ,"CRITERION_HOME":str(report)}
                        env.pop("GIGASTT_BENCH_GROUP",None)
                        if selected is not None:
                            env["GIGASTT_BENCH_GROUP"] = selected
                        log = evidence/f"{name}-{group}-{index}.log"
                        with log.open("w") as stream:
                            subprocess.run(cmd,cwd=sources[side],env=env,stdout=stream,
                                           stderr=subprocess.STDOUT,check=True,timeout=120)
                        validate_log(log, group)
                assessments[name] = validate_report(report,name=="control")
                write_json(evidence/"assessment.json",assessments)
            for side,record in records.items():
                require(not git("status","--porcelain",cwd=sources[side]), "measurement source changed")
                for artifact in record["executables"]:
                    require(executable_record(artifact["path"],record["target_dir"])["sha256"] == artifact["sha256"],
                            "executable changed during measurement")
            require(toolchain() == identity, "local measurement host identity changed")
            saving = records["base"]["elapsed_ms"]-records["candidate"]["elapsed_ms"]
            write_json(evidence/"result.json",{"saved_build_ms":saving,"threshold_ms":60000,
                       "compile_gate":saving>=60000,"measurement_pairs":3,"logical_cases":8,
                       "physical_executables":{"base":2,"candidate":1},"assessments":assessments})
            require(saving >= 60000 and all(a["original_gate_pass"] and a["control_pass"]
                        for a in assessments.values()), "build or measurement qualification failed")
        finally:
            for source in reversed(list(sources.values())):
                git("worktree","remove","--force",str(source))


if __name__ == "__main__":
    if len(sys.argv)==7 and sys.argv[1]=="--role":
        source,target,side,native,evidence=sys.argv[2:]
        require(side in ("base","candidate"), "wrong role")
        build_role(Path(source),Path(target),side,Path(native),Path(evidence))
    elif len(sys.argv)==2:
        qualify(sys.argv[1])
    else:
        raise SystemExit("expected exact qualification head")
