"""Prepare exact build inputs on one runner. No build, network acquisition or publication."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROLE_SOURCE = {
    "base": ("42932fb9856832d05910ba93a3af0996f22de917", "d222a5eeb707faf32dbc1ca74a51e18a7007ec12"),
    "candidate": ("5e1df903a2cbde786bc74e46eb216663934726a6", "834f708232065ddc77a6a4af53c24aa031d49da9"),
}
LOCK = "d6d15a6289aaf1af5da1f82f393937dcbf0a157f6597bab3de58ba6bd741d32f"
COMPILER = "20ddd01716a87c0fcf06ae4752d85a4abc15bcdf"
TRIPLE = "x86_64-unknown-linux-gnu"
ORT = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678"
LIB = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
SIZE = 111701892
LANE_CAP = {"serial": 8 * 2**30, "base-lane": 6 * 2**30, "candidate-lane": 6 * 2**30}
JOBS = {"serial": ("base", "candidate"), "base-lane": ("base",), "candidate-lane": ("candidate",)}
PINS = {
    "admission.py": "ebdc82733f2e82d73992d30689d258d3fa8aba92aa57044b76e1b6bcbe4b6b07",
    "no-codegen.py": "ef722acfd5b970be82e7f2792bfc049204c39620904558bd6e82dfee8e54220c",
    "reference.json": "c87b492e078175f35f0b41fe5d864514a07f7ff167e2ba484b48a1d502cf440a",
}
INPUT_ENV = {"PATH": "/usr/bin:/bin", "LANG": "C", "TZ": "UTC"}


def require(ok, problem):
    if not ok:
        raise ValueError(problem)


def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def run(*args, cwd=None, env=INPUT_ENV, timeout=10):
    return subprocess.run(args, cwd=cwd, env=env, check=True, timeout=timeout, capture_output=True).stdout.decode().strip()


def system_manifest(tasks, tool_bin, fixture, admission):
    os_info = platform.freedesktop_os_release()
    require((os_info.get("ID"), os_info.get("VERSION_ID"), platform.machine()) == ("ubuntu", "26.04", "x86_64"),
            "expected Ubuntu 26.04 x64")
    image = (os.environ.get("ImageOS"), os.environ.get("ImageVersion"))
    if not fixture:
        require(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted"
                and os.environ.get("RUNNER_OS") == "Linux" and os.environ.get("RUNNER_ARCH") == "X64"
                and image[0] == "ubuntu26" and re.fullmatch(r"[0-9.]+", image[1] or ""),
                "actual hosted runner identity unavailable")
    cg_root = Path("/sys/fs/cgroup")
    cg_names = [line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines() if line.startswith("0::")]
    require(len(cg_names) == 1 and cg_names[0].startswith("/"), "missing unified cgroup")
    cg = (cg_root / cg_names[0].lstrip("/")).resolve()
    require(cg.is_relative_to(cg_root) and cg.is_dir(), "process cgroup is not visible")
    chain = []
    for directory in (cg, *cg.parents):
        if not directory.is_relative_to(cg_root):
            break
        quota_path = directory / "cpu.max"
        if quota_path.exists():
            quota = quota_path.read_text().strip()
            require(re.fullmatch(r"(max|[1-9][0-9]*) [1-9][0-9]*", quota), "invalid cpu.max")
            chain.append(quota)
        elif directory == cg_root:
            # The unified root inherently has no cpu.max file.
            chain.append("max 100000")
        elif not fixture:
            raise ValueError("ancestor CPU controller is not observable")
    cpuset = (cg / "cpuset.cpus.effective")
    cpuset = (cpuset if cpuset.is_file() else cg_root / "cpuset.cpus.effective").read_text().strip()
    affinity = sorted(os.sched_getaffinity(0))
    require(cpuset and 0 < tasks <= len(affinity), "Cargo jobs exceed the current affinity")
    hardware = []
    for core in affinity:
        top = Path(f"/sys/devices/system/cpu/cpu{core}/topology")
        hardware.append((core, *((top / field).read_text().strip()
                                  for field in ("physical_package_id", "core_id", "thread_siblings_list"))))
    cpu_lines = Path("/proc/cpuinfo").read_text().splitlines()
    relevant = {"processor", "vendor_id", "cpu family", "model", "model name", "stepping", "microcode", "flags"}
    identity = [line for line in cpu_lines if line.split(":")[0].strip() in relevant]
    rustc = run(tool_bin / "rustc", "-vV")
    require(f"commit-hash: {COMPILER}" in rustc.splitlines() and f"host: {TRIPLE}" in rustc.splitlines(),
            "unexpected rustc identity")
    cargo = run(tool_bin / "cargo", "-V")
    require(cargo == json.loads((admission / "reference.json").read_text())["cargo_version"],
            "unexpected Cargo identity")
    tools = {}
    for name in ("cc", "ld", "protoc", "pkg-config", "xz", "zstd"):
        path = shutil.which(name, path=os.environ["PATH"] if fixture else "/usr/bin:/bin")
        require(path, f"missing {name}")
        executable = Path(path).resolve()
        tools[name] = {"path": str(executable), "sha256": digest(executable),
                       "version": run(executable, "--version").splitlines()[0]}
    for name, version in (("rustc", rustc), ("cargo", cargo)):
        tools[name] = {"path": str(tool_bin / name), "sha256": digest(tool_bin / name), "version": version}
    native = {}
    for name in ("libc.so.6", "libstdc++.so", "libgcc_s.so", "crt1.o", "crti.o", "crtn.o"):
        path = Path(run(tools["cc"]["path"], f"-print-file-name={name}"))
        require(path.is_absolute() and path.is_file(), f"missing native system input {name}")
        native[name] = {"path": str(path.resolve()), "sha256": digest(path.resolve())}
    native["ort"] = {"compressed_sha256": ORT, "library_sha256": LIB}
    build_env = {"CARGO_BUILD_JOBS": str(tasks), "CARGO_INCREMENTAL": "0", "RUSTFLAGS": ""}
    host = {"image": "/".join(image) if not fixture else None, "cpu_max_chain": chain, "effective_cpuset": cpuset,
            "affinity": affinity, "cpu_topology": object_sha({"topology": hardware, "cpuinfo": identity}),
            "cargo_jobs": tasks, "compile_flags": object_sha(build_env), "tools": object_sha(tools)}
    return host, tools, native, build_env


def install_ort(archive, home, scratch):
    require(archive.is_file() and not archive.is_symlink() and 0 < archive.stat().st_size <= 256 * 2**20
            and digest(archive) == ORT, "wrong public ORT archive")
    dest = home / ".cache/ort.pyke.io/dfbin" / TRIPLE / ORT
    with tempfile.TemporaryFile(dir=scratch) as decoded:
        timeout = 15
        subprocess.run(["/usr/bin/prlimit", "--fsize=131072000:131072000", "--", "/usr/bin/xz",
                        "--format=raw", "--lzma2=dict=64MiB", "-dc", archive],
                       stdout=decoded, check=True, timeout=timeout, env=INPUT_ENV)
        require(decoded.tell() == 111703552, "unexpected decoded ORT archive size")
        decoded.seek(0)
        with tarfile.open(fileobj=decoded, mode="r:") as tar:
            members = tar.getmembers()
            require(len(members) == 1, "unexpected ORT inventory")
            member = members[0]
            require((member.name, member.type, member.size, member.offset_data) ==
                    ("libonnxruntime.a", tarfile.REGTYPE, SIZE, 512)
                    and not (member.linkname or member.sparse or member.pax_headers), "invalid ORT member")
            decoded.seek(512 + (SIZE + 511) // 512 * 512)
            tail = decoded.read()
            require(len(tail) >= 1024 and not any(tail), "unexpected ORT archive tail")
            staged = scratch / "libonnxruntime.a"
            with staged.open("xb") as asset:
                shutil.copyfileobj(tar.extractfile(member), asset)
            require(staged.stat().st_size == SIZE and digest(staged) == LIB, "wrong extracted ORT library")
            dest.mkdir(parents=True, mode=0o700)
            os.replace(staged, dest / staged.name)
    return dest / staged.name


def seed_digest(home):
    registry = home / "registry"
    files = [(str(p.relative_to(registry)), digest(p)) for p in sorted(registry.rglob("*")) if p.is_file()]
    require(files and not any(p.is_symlink() for p in registry.rglob("*")), "unsafe projected Cargo cache")
    return object_sha(files)


def role_prepare(args, role, anchor, repo):
    revision, tree = ROLE_SOURCE[role]
    started = time.monotonic()
    temporary = anchor / "_temp"
    source = temporary / "gigastt-benchmark-sources" / role / revision
    target = repo / "target/benchmark-builds" / role / revision
    cargo_home = temporary / "gigastt-benchmark-cargo" / role / revision
    home = temporary / "gigastt-benchmark-home" / role / revision
    scratch = args.evidence / role
    require(all(path.absolute() == path.resolve() and not path.exists() and not path.is_symlink()
                for path in (source, target, cargo_home, home, scratch)), "stale or noncanonical role path")
    for path in (source, target, cargo_home, home):
        path.parent.mkdir(parents=True, exist_ok=True)
    scratch.mkdir()
    run("git", "-c", "core.hooksPath=/dev/null", "clone", "--quiet", "--no-hardlinks", "--shared",
        "--no-checkout", "--", args.repo, source, timeout=20)
    run("git", "-C", source, "-c", "core.hooksPath=/dev/null", "checkout", "--detach", "--quiet", revision, timeout=20)
    require(run("git", "-C", source, "rev-parse", "HEAD") == revision
            and run("git", "-C", source, "rev-parse", "HEAD^{tree}") == tree
            and not run("git", "-C", source, "status", "--porcelain")
            and digest(source / "Cargo.lock") == LOCK, "wrong staged revision or lock")
    target.mkdir()
    home.mkdir()
    ort = install_ort(args.ort, home, scratch)
    with tempfile.TemporaryFile(dir=scratch) as tar_bytes:
        subprocess.run(["git", "-C", source, "archive", revision], check=True, stdout=tar_bytes, timeout=25, env=INPUT_ENV)
        tar_bytes.seek(0)
        with tarfile.open(fileobj=tar_bytes, mode="r:") as tar:
            tar.extractall(scratch / "planner-source", filter="data")
    evidence = scratch / "cargo-plan"
    before = time.monotonic()
    admission = json.loads(run(sys.executable, "-B", args.admission / "admission.py",
                               "--workspace", scratch / "planner-source",
                               "--acquisition-home", getattr(args, role + "_acquisition"),
                               "--role-home", cargo_home, "--tool-bin", args.tool_bin,
                               "--outputs", evidence, timeout=55))
    require(not any(target.iterdir()) and not (evidence / "target").exists()
            and digest(ort) == LIB and digest(source / "Cargo.lock") == LOCK
            and not run("git", "-C", source, "status", "--porcelain"), "role preparation mutated build inputs")
    return {"paths": {"source": str(source), "target": str(target), "cargo_home": str(cargo_home), "home": str(home)},
            "source_pin": {"revision": revision, "tree": tree, "lock": LOCK},
            "initial_target_count": 0, "compiled_state": "absent",
            "seed": seed_digest(cargo_home), "admitted": admission["admitted"],
            "unit_graph_sha256": admission["unit_graph_sha256"], "reference_sha256": PINS["reference.json"],
            "native": {"path": str(ort), "sha256": LIB, "bytes": SIZE},
            "phase_seconds": {"total": round(time.monotonic() - started, 3),
                              "admission": round(time.monotonic() - before, 3)}}


def main(args):
    require(os.environ.get("CARGO_NET_OFFLINE") is None, "CARGO_NET_OFFLINE must be absent")
    require(all(digest(args.admission / name) == checksum for name, checksum in PINS.items()), "admission helper drift")
    for revision, tree in ROLE_SOURCE.values():
        require(run("git", "-C", args.repo, "rev-parse", f"{revision}^{{tree}}") == tree, "pinned accepted source absent")
    if args.fixture_root is None:
        anchor = Path("/home/runner/work")
        repo = anchor / "gigastt/gigastt"
        require(args.repo == repo and os.environ.get("GITHUB_WORKSPACE") == str(repo)
                and os.environ.get("RUNNER_TEMP") == str(anchor / "_temp"), "noncanonical hosted source paths")
    else:
        anchor = args.fixture_root
        require(anchor.is_absolute() and anchor.resolve() == anchor and not anchor.exists(), "fixture root must be new")
        anchor.mkdir()
        repo = anchor / "gigastt/gigastt"
    require(args.evidence.resolve() == args.evidence and not args.evidence.exists(), "evidence path must be fresh")
    cap = LANE_CAP[args.lane]
    require(shutil.disk_usage(anchor).free >= cap + 2**30, "insufficient disk for admitted trial")
    host, tools, native, build_env = system_manifest(args.jobs, args.tool_bin, args.fixture_root is not None, args.admission)
    args.evidence.mkdir(mode=0o700)
    free_before = shutil.disk_usage(anchor).free
    roles = {role: role_prepare(args, role, anchor, repo) for role in JOBS[args.lane]}
    free_after = shutil.disk_usage(anchor).free
    require(free_before - free_after < cap, "storage exceeded 20GiB")
    observation = {"scope": "local fixture" if args.fixture_root else "unbound hosted preparation",
                   "lane": args.lane, "host": host, "tools": tools, "native": native, "build_env": build_env,
                   "roles": roles, "disk": {"before_free_bytes": free_before, "after_free_bytes": free_after},
                   "go": False}
    (args.evidence / "preparation.json").write_text(json.dumps(observation, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"lane": args.lane, "roles": list(roles), "go": False, "scope": observation["scope"]}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("repo", "admission", "tool-bin", "ort", "evidence"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("fixture-root", "base-acquisition", "candidate-acquisition"):
        parser.add_argument(f"--{key}", type=Path)
    parser.add_argument("--lane", choices=JOBS, required=True)
    parser.add_argument("--jobs", type=int, required=True)
    args = parser.parse_args()
    for role in JOBS[args.lane]:
        if getattr(args, role + "_acquisition") is None:
            parser.error(f"missing --{role}-acquisition")
    main(args)
