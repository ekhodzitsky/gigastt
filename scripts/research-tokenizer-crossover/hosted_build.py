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

BASE = "0bc15da229f0ca2d8197195cab12b7f33812e0f2"
CANDIDATE = "3d3ea51f35cb5ff77986c0002f090205f95ec8c2"
EXPECTED_CORE = "381779044d59d76cf5ba38fb699d2af3db7a57f10f9a126dac111bb6a889c205"
EXPECTED_LOCK = "290490459dba4980f971c13ce8ca6d5e6be0bba1d3b63971bd3c5bf459c65207"
EXPECTED_BENCH = "5d2fcef9010614f0f8c6d627e9e2e2005f4423daffc1d87c85b25286e109274c"
HELPERS = Path(__file__).resolve().parent
ROOT = Path.cwd()
MIN_FREE = 3 * 2**30
MAX_TARGET = 12 * 2**30
MAX_SECONDS = 35 * 60
TOOLCHAIN = "1.100.1-x86_64-unknown-linux-gnu"
RUSTC_PREFIX = "rustc 1.100.1 (20ddd0171 2026-11-25)"
OVERLAY = b'\n[[example]]\nname = "tokenizer_crossover"\ncrate-type = ["cdylib"]\nrequired-features = ["__internals"]\n'
EXPECTED_STATUS = (b" M crates/gigastt-core/Cargo.toml",
                   b"?? crates/gigastt-core/examples/tokenizer_crossover.rs")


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
    work=Path(os.environ["RUNNER_TEMP"])/"tokenizer-crossover-immutable"
    if not output.is_dir() or not work.is_dir():
        return
    stat=os.statvfs(work)
    free=stat.f_bavail*stat.f_frsize
    final={"terminal_error":str(error) if error else None,"final_free":free}
    try:
        final["final_target_bytes"]=sum(target_size(work/(r+"-target")) for r in ("base","candidate"))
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


def verify_source_overlay(source, manifest_before, wrapper, lock_hash, receipt):
    # Porcelain is structured bytes: the first column is the index status,
    # including a significant ASCII space for an unstaged modification.
    raw = subprocess.check_output(
        ["git","status","--porcelain=v1","-z","--untracked-files=all"],
        cwd=source)
    receipt.write_bytes(raw)
    if not raw.endswith(b"\0") or tuple(raw[:-1].split(b"\0")) != EXPECTED_STATUS:
        raise RuntimeError("unexpected source overlay diff; raw status retained")
    core=source/"crates/gigastt-core"
    if (core/"Cargo.toml").read_bytes() != manifest_before+OVERLAY:
        raise RuntimeError("manifest overlay bytes changed")
    if (core/"examples/tokenizer_crossover.rs").read_bytes() != wrapper:
        raise RuntimeError("diagnostic wrapper bytes changed")
    if sha(source/"Cargo.lock") != lock_hash:
        raise RuntimeError("Cargo.lock changed")


def verify_toolchain():
    if os.environ.get("RUSTUP_TOOLCHAIN") != TOOLCHAIN:
        raise RuntimeError("missing exact Rustup environment override")
    active=run(["rustup","show","active-toolchain"])
    if active.split()[0] != TOOLCHAIN:
        raise RuntimeError("wrong active Rustup toolchain")
    if run(["rustc","-V"]) != RUSTC_PREFIX:
        raise RuntimeError("wrong compiler pin")
    for tool in ("rustc","cargo"):
        path=Path(run(["rustup","which",tool]))
        if path.parent.name != "bin" or path.parent.parent.name != TOOLCHAIN or path.name != tool:
            raise RuntimeError("wrong Rustup executable path")


def main():
    if os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("hosted-only build; do not run on interactive workstation")
    start = time.monotonic()
    work = Path(os.environ["RUNNER_TEMP"]) / "tokenizer-crossover-immutable"
    work.mkdir()
    output = ROOT / "crossover-result"
    output.mkdir()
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
    targets = [work/"base-target", work/"candidate-target"]
    libraries = []
    provenance = []
    for role, revision, target in zip(("base","candidate"),(BASE,CANDIDATE),targets,strict=True):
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
        wrapper=(HELPERS/"tokenizer_crossover.rs").read_bytes()
        example.write_bytes(wrapper)
        with manifest.open("ab") as m:
            m.write(OVERLAY)
        verify_source_overlay(source,manifest_before,wrapper,lock,
                              output/(role+"-status-before.nul"))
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
                                      output/(role+"-status-after.nul"))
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
        (output/(role+"-elf.txt")).write_text(run(["readelf","-h","-d",str(library)])+"\n")
        provenance.append({"role":role,"source_revision":revision,
            "source_tree":run(["git","-C",str(source),"rev-parse","HEAD^{tree}"]),
            "lock_sha256":lock,"core_sha256":EXPECTED_CORE,"bench_sha256":EXPECTED_BENCH,
            "original_manifest_sha256":manifest_base,"overlay_manifest_sha256":sha(manifest),
            "overlay_source_sha256":sha(example),"library_sha256":sha(library),
            "dynamic_dependencies":ldd,"dynamic_sha256":dynamic_hashes,
            "target_bytes":target_size(target),"command":command})
        (output/"build-provenance.json").write_text(json.dumps(provenance,indent=2)+"\n")
    base,candidate=libraries
    duplicate=work/"base-duplicate.so"
    shutil.copyfile(base,duplicate)
    if sha(duplicate)!=sha(base) or base.stat().st_ino==duplicate.stat().st_ino:
        raise RuntimeError("wrong duplicate control")
    for session in (0,1):
        guard(work,targets,start)
        remaining=MAX_SECONDS-(time.monotonic()-start)
        subprocess.run([sys.executable,str(HELPERS/"crossover.py"),
             "--session",str(session),"--base",str(base),"--duplicate",str(duplicate),
             "--candidate",str(candidate),"--base-sha",sha(base),
             "--candidate-sha",sha(candidate),"--output",str(output/f"session-{session}.jsonl")],
             timeout=min(remaining,180),check=True)
    (output/"proc-stat-after.txt").write_text(Path("/proc/stat").read_text())
    free,total=guard(work,targets,start)
    (output/"resource.json").write_text(json.dumps({"seconds":time.monotonic()-start,
         "free":free,"target_bytes":total,"model_calls":0},indent=2)+"\n")
    outcomes=[json.loads((output/f"session-{i}.jsonl").read_text().splitlines()[-1])
              for i in (0,1)]
    (output/"assessment.json").write_text(json.dumps(outcomes,indent=2)+"\n")
    if not all(x["control_pass"] is True for x in outcomes):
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
