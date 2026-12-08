"""Reuse only a physically measured accepted performance result for identical inputs.

This is an intentionally narrow CI-only policy, not a performance prediction.
Missing evidence never creates a pass: the original physical path still runs.
"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import time
import zipfile

WORKFLOW = ".github/workflows/ci.yml"
SELF = "scripts/performance_identity.py"
ALLOWED = {"scripts/feature_powerset.py", "scripts/test_feature_powerset.py",
           "docs/performance-regressions.md"}
ORT_ARCHIVE = "02aac0d3b4927026292088986d7a377c657c88761b1c068be217a67b35447678"
ORT_STATIC = "184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
ORT_URL = "https://cdn.pyke.io/0/pyke:ort-rs/ms@1.31.0/x86_64-unknown-linux-gnu.tar.lzma2"
SPEAKER_MODEL = "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb"
PHYSICAL_STEPS = {
    "bench": ("Benchmarks (regression gate)", (
        "Compare independently built revisions", "Require complete measurements and reject regressions")),
    "speaker": ("Speaker performance", ("Compare actual base and candidate speaker resources and quality",)),
    "asr": ("ASR performance", ("Provision both pinned ASR heads", "Compare full ASR revisions")),
    "smoke": ("Model smoke", ("Require performance, bridge and recognition checks",)),
}
MAX_RECEIPT = 16384
MAX_ACCEPTED_ANCHORS = 8
MAX_CANDIDATE_COMMITS = 32
ANCHOR_SEARCH_SECONDS = 90


class NotIdentical(Exception):
    """Evidence unavailable or unequal; physical measurements are required."""


@contextmanager
def stage(label):
    """Preserve a fixed diagnostic stage without printing private paths/values."""
    try:
        yield
    except NotIdentical as error:
        raise NotIdentical(f"{label}: {error}") from None
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        raise NotIdentical(f"{label} unavailable ({type(error).__name__})") from None


def require(ok, reason):
    if not ok:
        raise NotIdentical(reason)


def command(*argv, timeout=45):
    return subprocess.check_output(argv, stderr=subprocess.DEVNULL, timeout=timeout)


def search_timeout(deadline):
    if deadline is None:
        return 45
    remaining = deadline - time.monotonic()
    require(remaining > 0, "physical anchor search time limit reached")
    return min(45, remaining)


def git(*argv):
    return command("git", *argv).decode().strip()


def digest(value):
    return hashlib.sha256(value).hexdigest()


def file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def check_paths(changes):
    require(bool(changes), "no distinct reviewed changes")
    require(all(status == "M" and path in ALLOWED for status, path in changes),
            "changed path outside the reviewed performance-independent set")


def check_transition(base, head):
    raw = command("git", "diff", "--name-status", "--no-renames", "-z", base, head).decode().split("\0")
    require(raw[-1] == "" and len(raw[:-1]) % 2 == 0, "unexpected diff format")
    check_paths(list(zip(raw[:-1:2], raw[1:-1:2])))


def accepted_merge(merge):
    # Only the exact tested second parent of an accepted merge can supply a
    # physical anchor. Its comparison base must be the accepted first parent.
    parents = git("rev-list", "--parents", "-n", "1", merge).split()
    require(len(parents) == 3 and parents[0] == merge, "accepted baseline is not a two-parent merge")
    measured = parents[2]
    require(git("rev-parse", merge + "^{tree}") == git("rev-parse", measured + "^{tree}"),
            "accepted merge tree differs from measured head")
    git("merge-base", "--is-ancestor", parents[1], measured)
    return measured, parents[1]


def source_identity(base, head):
    require(re.fullmatch(r"[0-9a-f]{40}", base) and re.fullmatch(r"[0-9a-f]{40}", head)
            and base != head, "invalid exact revision identity")
    require(git("rev-parse", "HEAD") == head, "candidate checkout differs")
    require(not git("status", "--porcelain", "--untracked-files=normal"), "checkout not clean")
    require(command("git", "show", f"{base}:{SELF}") == command("git", "show", f"{head}:{SELF}"),
            "identity policy differs from accepted baseline")
    require(command("git", "show", f"{base}:{WORKFLOW}")
            == command("git", "show", f"{head}:{WORKFLOW}"), "workflow differs")
    check_linear_chain(base, head)
    return accepted_merge(base)


def check_linear_chain(base, head):
    chain = git("rev-list", "--first-parent", f"--max-count={MAX_CANDIDATE_COMMITS + 1}", head).splitlines()
    require(chain and chain[0] == head and base in chain, "accepted baseline not on bounded candidate first-parent chain")
    # A net diff alone cannot distinguish temporary changes subsequently
    # reverted before the candidate was tested. Reject side ancestry rather
    # than assume that a merge's unseen intermediate inputs were unchanged.
    for newer, older in zip(chain[:chain.index(base)], chain[1:]):
        require(git("rev-list", "--parents", "-n", "1", newer).split() == [newer, older],
                "candidate history is not linear")
        check_transition(older, newer)


def accepted_anchors(base, head):
    measured, previous = source_identity(base, head)
    for index in range(MAX_ACCEPTED_ANCHORS):
        yield measured, previous
        if index + 1 == MAX_ACCEPTED_ANCHORS:
            return
        # The immediately preceding accepted revision is eligible only when
        # this entire first-parent transition preserved the reviewed inputs.
        # A changed input is a hard boundary, never skipped by a later revert.
        try:
            check_transition(previous, base)
            check_linear_chain(previous, measured)
        except NotIdentical:
            return
        base = previous
        measured, previous = accepted_merge(base)


def api(repo, suffix, deadline=None):
    return json.loads(command("gh", "api", f"repos/{repo}/{suffix}", timeout=search_timeout(deadline)))


def check_run(run, repo, workflow_id, measured):
    require(run["workflow_id"] == workflow_id and run["path"] == WORKFLOW
            and run["repository"]["full_name"] == repo and run["head_repository"]["full_name"] == repo
            and run["head_sha"] == measured and run["event"] == "workflow_dispatch"
            and run["status"] == "completed" and run["conclusion"] == "success"
            and type(run["run_attempt"]) is int and run["run_attempt"] > 0
            and type(run["id"]) is int and run["id"] > 0, "physical run identity invalid")


def check_jobs(jobs, role):
    physical = {}
    for key, (name, steps) in PHYSICAL_STEPS.items():
        matching = [job for job in jobs if job["name"] == name]
        require(len(matching) == 1 and matching[0]["status"] == "completed"
                and matching[0]["conclusion"] == "success", "physical job unavailable")

        def conclusion(required):
            actual = [step for step in matching[0]["steps"] if step["name"] == required]
            require(len(actual) == 1 and actual[0]["status"] == "completed", "physical step unavailable")
            return actual[0]["conclusion"]

        if key == "smoke":
            require(all(conclusion(step) == "success" for step in steps), "model smoke unavailable")
            continue
        require(conclusion("Check accepted physical performance identity") == "success",
                "identity check unavailable")
        # ASR model provisioning precedes the identity decision regardless of
        # whether the actual comparison is reused.
        if key == "asr":
            require(conclusion(steps[0]) == "success", "ASR model provisioning unavailable")
            steps = steps[1:]
        enrolled = (*steps, "Record physical performance identity", "Upload physical performance identity")
        states = {conclusion(step) for step in enrolled}
        require(states in ({"success"}, {"skipped"}), "ambiguous physical step history")
        physical[key] = states == {"success"}
    return physical[role]


def find_run(repo, measured, role, deadline=None):
    workflow = api(repo, "actions/workflows/ci.yml", deadline)
    require(workflow["path"] == WORKFLOW and workflow["state"] == "active", "unexpected workflow")
    runs = api(repo, f"actions/workflows/{workflow['id']}/runs?head_sha={measured}&event=workflow_dispatch&per_page=100", deadline)
    require(0 < runs["total_count"] <= 100 and runs["total_count"] == len(runs["workflow_runs"]), "no unambiguous physical run history")
    latest = max(runs["workflow_runs"], key=lambda row: row["created_at"])
    require(sum(row["created_at"] == latest["created_at"] for row in runs["workflow_runs"]) == 1,
            "ambiguous latest physical run")
    run = api(repo, f"actions/runs/{latest['id']}", deadline)
    require(run["id"] == latest["id"], "physical run differs from selected run")
    check_run(run, repo, workflow["id"], measured)
    jobs = api(repo, f"actions/runs/{run['id']}/attempts/{run['run_attempt']}/jobs?per_page=100", deadline)
    require(jobs["total_count"] <= 100 and jobs["total_count"] == len(jobs["jobs"]), "incomplete job inventory")
    return run, check_jobs(jobs["jobs"], role)


def artifact_name(role, attempt):
    return f"performance-identity-{role}-{attempt}"


def load_receipt(repo, run, role, deadline=None):
    artifacts = api(repo, f"actions/runs/{run['id']}/artifacts?per_page=100", deadline)
    require(artifacts["total_count"] <= 100 and artifacts["total_count"] == len(artifacts["artifacts"]),
            "incomplete receipt inventory")
    named = [row for row in artifacts["artifacts"] if row["name"] == artifact_name(role, run["run_attempt"])]
    require(len(named) == 1 and named[0]["expired"] is False
            and 0 < named[0]["size_in_bytes"] < MAX_RECEIPT, "receipt unavailable")
    archive = command("gh", "api", f"repos/{repo}/actions/artifacts/{named[0]['id']}/zip", timeout=search_timeout(deadline))
    require(len(archive) <= MAX_RECEIPT and named[0].get("digest") == "sha256:" + digest(archive),
            "receipt archive integrity or size differs")
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        members = zipped.infolist()
        require(len(members) == 1 and members[0].filename == f"{role}.json"
                and members[0].file_size <= MAX_RECEIPT, "unexpected receipt archive contents")
        return json.loads(zipped.read(members[0]))


def verify_physical_links(role, library):
    roots = {"bench": ("target/criterion", "target/tokenizer-paired"),
             "speaker": ("target/speaker-revisions",), "asr": ("target/asr-revisions",)}
    expected = "native=" + str(library.parent)
    for root in roots[role]:
        for side in ("base", "candidate"):
            rows = [json.loads(line) for line in (Path(root) / f"{side}-build.jsonl").read_text().splitlines()
                    if line.startswith("{")]
            ort = [row for row in rows if row.get("reason") == "build-script-executed"
                   and row.get("package_id") == "registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15"]
            require(len(ort) == 1 and ort[0]["linked_paths"] == [expected]
                    and ort[0]["linked_libs"] == ["stdc++", "static=onnxruntime"],
                    "physical build does not attest the expected native ORT archive")


def native_ort(role, record):
    require(not any(key.startswith("ORT_") for key in os.environ)
            and "DOCS_RS" not in os.environ and "CARGO_NET_OFFLINE" not in os.environ,
            "custom ORT build environment")
    system_ort = subprocess.run(["pkg-config", "--exists", "libonnxruntime"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
    require(system_ort.returncode == 1, "alternate or unknown native ORT provider")
    cache = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    file = cache / "ort.pyke.io/dfbin/x86_64-unknown-linux-gnu" / ORT_ARCHIVE / "libonnxruntime.a"
    if file.is_file():
        require(file_digest(file) == ORT_STATIC, "native ORT hash differs")
        if record:
            verify_physical_links(role, file)
    elif record:
        raise NotIdentical("physical native ORT artifact unavailable")
    else:
        # Independently establish the exact default distribution without
        # changing the cache or the normal physical build path.
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "ort.archive"
            command("curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
                    "--max-time", "35", "--max-filesize", "12000000", "--output", str(archive), ORT_URL)
            require(file_digest(archive) == ORT_ARCHIVE, "pinned native archive differs")
    return ORT_STATIC


def cache_action_identity():
    # A moving tag is already used throughout this project's CI. Compare the
    # actual source extracted by the runner, not a separate tag lookup (which
    # could race the runner's own resolution).
    workspace = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    temp = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    require(temp.name == "_temp" and workspace.parent.parent == temp.parent,
            "unreviewed runner action layout")
    source = temp.parent / "_actions/Swatinem/rust-cache/v2"
    require(source.is_dir() and source.resolve(strict=True) == source
            and (source / "action.yml").is_file(), "cache action source unavailable")
    records = []
    total = 0
    def walk_error(error):
        raise error
    for parent, directories, files in os.walk(source, followlinks=False, onerror=walk_error):
        for name in sorted([*directories, *files]):
            path = Path(parent) / name
            relative = path.relative_to(source).as_posix()
            info = path.lstat()
            mode = stat.S_IMODE(info.st_mode)
            require(len(records) < 256 and len(relative.encode()) < 512,
                    "cache action source inventory exceeds bound")
            if stat.S_ISDIR(info.st_mode):
                records.append([relative, "dir", mode])
                continue
            require(stat.S_ISREG(info.st_mode), "unreviewed cache action source member")
            total += info.st_size
            require(total <= 32 * 1024 * 1024, "cache action source exceeds byte bound")
            hashed = file_digest(path)
            after = path.lstat()
            require((info.st_ino, info.st_size, info.st_mode, info.st_mtime_ns)
                    == (after.st_ino, after.st_size, after.st_mode, after.st_mtime_ns),
                    "cache action source changed during inspection")
            records.append([relative, "file", mode, info.st_size, hashed])
    require(bool(records), "empty cache action source")
    return digest(json.dumps(sorted(records), separators=(",", ":")).encode())


def cgroup_quota_chain(lineage, root):
    require(lineage.is_relative_to(root) and ".." not in lineage.parts and lineage.is_dir()
            and lineage.resolve(strict=True) == lineage,
            "unreviewed CPU control path")
    quotas = []
    for path in (lineage, *lineage.parents):
        if not path.is_relative_to(root):
            break
        try:
            quota = (path / "cpu.max").read_text().strip()
        except FileNotFoundError:
            # The verified cgroup v2 root is inherently unthrottled and does
            # not expose cpu.max. Every non-root controller remains mandatory.
            require(path == root, "non-root CPU quota unavailable")
            quotas.append("root-unlimited")
            continue
        require(re.fullmatch(r"(?:max|[1-9][0-9]*) [1-9][0-9]*", quota),
                "unreviewed CPU quota format")
        quotas.append(quota)
    return quotas


def visible_cpu_quota():
    root = Path("/sys/fs/cgroup")
    mounts = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, separator, right = line.partition(" - ")
        fields = left.split()
        if separator and len(fields) >= 5:
            require(not fields[4].startswith(str(root) + "/"), "nested CPU control mount")
        if separator and len(fields) >= 5 and fields[4] == str(root):
            kind = right.split()
            require(bool(kind), "unreviewed CPU control mount")
            mounts.append((fields[3], kind[0]))
    require(mounts == [("/", "cgroup2")], "unreviewed CPU control mount")
    cgroup = re.fullmatch(r"0::(/[^\n]*)\n?", Path("/proc/self/cgroup").read_text())
    require(cgroup is not None, "unreviewed CPU control hierarchy")
    return cgroup_quota_chain(root / cgroup[1].lstrip("/"), root)


def software_identity(role, record):
    with stage("hosted environment"):
        env = os.environ
        require(env.get("GITHUB_ACTIONS") == "true" and env.get("RUNNER_OS") == "Linux"
                and env.get("RUNNER_ARCH") == "X64" and env.get("ImageOS") and env.get("ImageVersion"),
                "unknown hosted runner image")
        require(not any(key in {"RUSTC", "RUSTC_LINKER", "RUSTDOC", "CARGO", "RUSTUP_OVERRIDE_TOOLCHAIN"}
                        or key.startswith(("CARGO_PROFILE_", "CARGO_TARGET_", "RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS",
                                        "RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "OPENSSL_", "ORT_",
                                        "CARGO_BUILD_", "CARGO_UNSTABLE_", "RUSTC_BOOTSTRAP"))
                        for key in env), "custom build environment")
        cargo_home = Path(env.get("CARGO_HOME", str(Path.home() / ".cargo")))
        config_roots = {cargo_home}
        for start in (Path.cwd(), Path(tempfile.gettempdir())):
            config_roots.update(path / ".cargo" for path in (start, *start.parents))
        require(not any((root / name).exists() for root in config_roots for name in ("config", "config.toml")),
                "unreviewed Cargo configuration")
    with stage("compiler and native tools"):
        tools = [("rustc", "-vV"), ("cargo", "-V"), ("cc", "--version"), ("ld", "--version"),
                 ("protoc", "--version"), ("pkg-config", "--modversion", "openssl"), ("uname", "-mr")]
        software = []
        for tool in tools:
            executable = command("rustup", "which", tool[0]).decode().strip() if tool[0] in ("rustc", "cargo") else shutil.which(tool[0])
            require(executable, "native tool unavailable")
            software.append([digest(command(*tool)), file_digest(executable)])
    with stage("native package inventory"):
        packages = command("dpkg-query", "-W", "-f", "${binary:Package}\t${Version}\n").splitlines()
        require(bool(packages), "empty native package inventory")
    with stage("model inputs"):
        models = {}
        if role == "speaker":
            models["speaker"] = file_digest(Path.home() / ".gigastt/models/wespeaker_resnet34.onnx")
            require(models["speaker"] == SPEAKER_MODEL, "speaker model hash differs")
        if role == "asr":
            for head, files in json.loads(Path("scripts/asr-performance-assets.json").read_text())["models"].items():
                for name, expected in files.items():
                    actual = file_digest(Path.home() / ".gigastt/asr-performance-models" / head / name)
                    require(actual == expected, "ASR model hash differs")
                    models[f"{head}/{name}"] = actual
    # Record normalized software and visible hardware identity, not a claim of
    # equal scheduling/noise. Only hashes of environment values are published.
    relevant = {key: env[key] for key in ("PATH", "RUSTUP_TOOLCHAIN", "CARGO_HOME", "CARGO_INCREMENTAL",
                "CC", "CXX", "CFLAGS", "CXXFLAGS", "LDFLAGS", "PKG_CONFIG_PATH", "LD_LIBRARY_PATH", "XDG_CACHE_HOME", "TMPDIR") if key in env}
    with stage("CPU topology"):
        cpu = Path("/proc/cpuinfo").read_text().splitlines()
        cpu_identity = sorted({row.split(":", 1)[1].strip() for row in cpu
                               if row.startswith(("model name", "flags"))})
        require(cpu_identity, "missing CPU information")
        quota = visible_cpu_quota()
    with stage("native ORT input"):
        ort = native_ort(role, record)
    with stage("cache action source"):
        action = cache_action_identity()
    return {"image": [env["ImageOS"], env["ImageVersion"]], "tools": software,
            "packages": digest(b"\n".join(sorted(packages))), "models": models,
            "native_ort": ort, "cache_action": action, "env": digest(json.dumps(relevant, sort_keys=True).encode()),
            "cpu": digest(json.dumps(cpu_identity).encode()), "affinity": len(os.sched_getaffinity(0)),
            "quota": quota}


def receipt(role, head, base, software, run, attempt):
    return {"schema": 1, "role": role, "head": head, "tree": git("rev-parse", head + "^{tree}"),
            "base": base, "base_tree": git("rev-parse", base + "^{tree}"),
            "run": run, "attempt": attempt, "software": software}


def same_structure(previous, current):
    """Reject malformed receipts before considering another physical anchor."""
    if type(previous) is not type(current):
        return False
    if isinstance(current, dict):
        return previous.keys() == current.keys() and all(
            same_structure(previous[key], value) for key, value in current.items())
    if isinstance(current, list):
        return len(previous) == len(current) and all(
            same_structure(old, new) for old, new in zip(previous, current))
    if isinstance(current, str) and re.fullmatch(r"[0-9a-f]{64}", current):
        return re.fullmatch(r"[0-9a-f]{64}", previous) is not None
    return True


def check(role, base, force):
    if force:
        raise NotIdentical("explicit full or pilot run")
    env = os.environ
    repo, head = env["GITHUB_REPOSITORY"], env["GITHUB_SHA"]
    deadline = time.monotonic() + ANCHOR_SEARCH_SECONDS
    with stage("accepted source"):
        require(api(repo, "branches/main", deadline)["commit"]["sha"] == base, "accepted main changed")
    software = None
    # Iterate lazily: an older anchor is reached only through individually
    # verified unchanged accepted merges and only after concrete misses.
    with stage("accepted physical anchor search"):
        for measured, measured_base in accepted_anchors(base, head):
            run, physical = find_run(repo, measured, role, deadline)
            if not physical:
                # A successful inherited role has no new physical witness.
                # Never load its artifact, even if one exists.
                continue
            previous = load_receipt(repo, run, role, deadline)
            if software is None:
                software = software_identity(role, False)
            expected = receipt(role, measured, measured_base, software, run["id"], run["run_attempt"])
            require(same_structure(previous, expected), "physical receipt structure differs")
            require({**previous, "software": software} == expected, "physical receipt source or run differs")
            if previous != expected:
                # The observed mismatch was CPU fingerprint alone. Other
                # software/input changes retain the conservative physical path.
                mismatched = {key for key, value in software.items()
                              if previous["software"][key] != value}
                require(mismatched == {"cpu"}, "accepted physical input differs outside CPU fingerprint")
                continue
            require(api(repo, "branches/main", deadline)["commit"]["sha"] == base, "accepted main changed")
            print(f"Performance input identity proven for {role}: physical run {run['id']} attempt {run['run_attempt']}.")
            return
    raise NotIdentical("no matching accepted physical role receipt in bounded history")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "record"))
    parser.add_argument("role", choices=("bench", "speaker", "asr"))
    parser.add_argument("--base", default="")
    parser.add_argument("--force", choices=("true", "false"), default="false")
    args = parser.parse_args()
    destination = Path("target/performance-identity") / f"{args.role}.json"
    try:
        if args.mode == "check":
            destination.unlink(missing_ok=True)
            check(args.role, args.base, args.force == "true")
            reused = True
        else:
            destination.unlink(missing_ok=True)
            head = os.environ["GITHUB_SHA"]
            require(git("rev-parse", "HEAD") == head, "physical checkout differs")
            require(not git("status", "--porcelain", "--untracked-files=normal"), "checkout not clean")
            require(re.fullmatch(r"[0-9a-f]{40}", args.base) and args.base != head, "physical baseline invalid")
            git("merge-base", "--is-ancestor", args.base, head)
            value = receipt(args.role, head, args.base, software_identity(args.role, True),
                            int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"]))
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(json.dumps(value, sort_keys=True) + "\n")
            print(f"Recorded physical performance identity for {args.role}.")
            return
    except (NotIdentical, OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError, zipfile.BadZipFile) as error:
        # Never print subprocess commands or ambient environment values.
        reason = str(error) if isinstance(error, NotIdentical) else type(error).__name__
        print(f"Performance identity unavailable ({reason}); physical result required.")
        if args.mode == "record":
            return
        reused = False
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as out:
        out.write(f"reused={str(reused).lower()}\n")


if __name__ == "__main__":
    main()
