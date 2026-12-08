#!/usr/bin/env python3
"""Bounded same-run barrier for an operational stock-runner powerset trial."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import time
import zipfile

BASE = "9836d025f8354c2121cf1e758916d61a4f4d1ed9"
TREE = "9fe4938fffecc0a623ad4227cbac66ec9bdba1ba"
REPO = "ekhodzitsky/gigastt"
REPO_ID = 1206012161
BRANCH = "research/feature-powerset-operational"
WORKFLOW_ID = 258497568
LANES = {"full", "first", "second", "third"}
ACTIONS = f"repos/{REPO}/actions"
FILES = {".github/workflows/ci.yml", "scripts/qualify-powerset-cache.py",
         "scripts/powerset-cache-action.py", "scripts/powerset-rendezvous.py"}
WORKSPACE = Path("/home/runner/work/gigastt/gigastt")
CARGO_HOME = Path("/home/runner/.cargo")
PATHS = [str(CARGO_HOME / name) for name in ("bin", ".crates.toml", ".crates2.json", "registry", "git")]
PATHS.append(str(WORKSPACE / "target"))
spec = importlib.util.spec_from_file_location("qualification", Path(__file__).with_name("qualify-powerset-cache.py"))
qualification = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)
MAX_ARCHIVE = 32 * 1024
MAX_BODY = 4096
READY_SECONDS = 360
ACK_SECONDS = 480


def require(ok, message):
    if not ok:
        raise ValueError(message)


def positive(value):
    return type(value) is int and value > 0


def now():
    return datetime.now(timezone.utc)


def stamp(value):
    require(isinstance(value, str) and re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value),
            "invalid API time")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def decode(value):
    def unique(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON fields")
        return result
    return json.loads(value, object_pairs_hook=unique)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def get(endpoint, limit):
    deadline = time.monotonic() + 8
    with subprocess.Popen(["gh", "api", "--method", "GET", endpoint], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        data = bytearray()
        try:
            with selectors.DefaultSelector() as read_ready:
                read_ready.register(process.stdout, selectors.EVENT_READ)
                while True:
                    remain = deadline - time.monotonic()
                    require(remain > 0 and read_ready.select(remain), "Actions GET timed out")
                    chunk = os.read(process.stdout.fileno(), min(8192, limit + 1 - len(data)))
                    if not chunk:
                        break
                    data.extend(chunk)
                    require(len(data) <= limit, "Actions GET exceeded byte limit")
            require(process.wait(timeout=max(0.1, deadline - time.monotonic())) == 0,
                    "Actions GET failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return bytes(data)


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=6).strip()


def context():
    require(os.environ["GITHUB_REPOSITORY"] == REPO
            and os.environ["GITHUB_REF"] == f"refs/heads/{BRANCH}"
            and os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch"
            and os.environ["GITHUB_RUN_ATTEMPT"] == "1",
            "wrong repository, ref, trigger or attempt")
    head = os.environ["GITHUB_SHA"]
    require(re.fullmatch("[0-9a-f]{40}", head) and git("rev-parse", "HEAD") == BASE
            and git("show", "-s", "--format=%P", head) == BASE
            and git("rev-parse", f"{BASE}^{{tree}}") == TREE
            and set(git("diff", "--name-only", BASE, head).splitlines()) == FILES,
            "unreviewed diagnostic head or parent")
    run_id, lane = int(os.environ["GITHUB_RUN_ID"]), os.environ["LANE"]
    require(run_id > 0 and lane in LANES, "wrong run ID or lane")
    scope = {"repository_id": REPO_ID, "run_id": run_id, "attempt": 1, "head_sha": head}
    path = f"{ACTIONS}/runs/{run_id}"
    return scope, path, lane, await_active_run(scope,path)


def await_active_run(scope, path):
    created = None
    while True:
        require(created is None or now() < created + timedelta(seconds=READY_SECONDS),
                "queued run visibility deadline")
        run = decode(get(f"{path}/attempts/1", 512 * 1024))
        require((run["id"],run["run_attempt"],run["head_sha"],run["head_branch"],
                 run["repository"]["id"],run["head_repository"]["id"],run["workflow_id"],
                 run["path"],run["event"])
                == (scope["run_id"],1,scope["head_sha"],BRANCH,REPO_ID,REPO_ID,WORKFLOW_ID,
                    ".github/workflows/ci.yml","workflow_dispatch"), "wrong actual workflow attempt")
        observed = stamp(run["created_at"])
        require(created is None or observed == created, "attempt creation time changed")
        created = observed
        require(run["conclusion"] is None and run["status"] in ("queued","in_progress"),
                "unexpected actual workflow state")
        if run["status"] == "in_progress":
            return created
        require(now() < created + timedelta(seconds=READY_SECONDS), "queued run visibility deadline")
        time.sleep(3)

def artifact_name(scope, phase, lane):
    return f"powerset-rendezvous-{scope['run_id']}-a1-{phase}-{lane}"


def job_rows(table, scope, *, partial=False):
    names = {f"Feature Powerset ({lane})": lane for lane in LANES}
    rows = table["jobs"]
    count = table["total_count"]
    require(type(count) is int and 0 <= len(rows) <= count <= len(LANES) and (partial or len(rows) == len(LANES)),
            "wrong actual matrix inventory")
    assigned = {}
    for row in rows:
        lane = names.get(row["name"])
        require(lane is not None and lane not in assigned
                and (row["run_id"],row["run_attempt"],row["head_sha"])
                == (scope["run_id"],1,scope["head_sha"]), "foreign or duplicate matrix job")
        assigned[lane] = row
    return assigned


def index_artifacts(table, scope, phase):
    rows = table["artifacts"]
    require(table["total_count"] == len(rows) <= 2 * len(LANES), "wrong artifact list size or pagination")
    expected = {artifact_name(scope, mark, lane) for mark in ("ready","ack") for lane in LANES}
    found = {}
    for row in rows:
        workflow = row["workflow_run"]
        require(row["name"] in expected and row["name"] not in found
                and positive(row["id"]) and type(row["size_in_bytes"]) is int
                and 0 < row["size_in_bytes"] <= MAX_ARCHIVE
                and row["expired"] is False
                and re.fullmatch("sha256:[0-9a-f]{64}", row["digest"])
                and (workflow["id"],workflow["repository_id"],workflow["head_repository_id"],
                     workflow["head_sha"],workflow["head_branch"])
                == (scope["run_id"],REPO_ID,REPO_ID,scope["head_sha"],BRANCH),
                "artifact scope, size, digest or uniqueness mismatch")
        found[row["name"]] = row
    require(len({row["id"] for row in found.values()}) == len(found), "repeated artifact ID")
    return {lane:found[artifact_name(scope,phase,lane)] for lane in LANES
            if artifact_name(scope,phase,lane) in found}


def identity(row, lane, scope):
    require(positive(row["id"]) and positive(row["runner_id"]), "matrix runner not assigned")
    return {**scope,"lane":lane,"job_id":row["id"],"runner_id":row["runner_id"]}


def alive(rows):
    return all(row["status"] == "in_progress" and row["conclusion"] is None
               and row["completed_at"] is None for row in rows.values())


def payload(blob, record, phase):
    require(len(blob) == record["size_in_bytes"] <= MAX_ARCHIVE
            and "sha256:" + sha(blob) == record["digest"], "download artifact length or SHA mismatch")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        require(len(members) == 1 and members[0].filename == phase + ".json"
                and 0 < members[0].file_size <= MAX_BODY, "wrong member or uncompressed receipt size")
        return decode(archive.read(members[0]))


def own_upload(row):
    digest = os.environ["OWN_ARTIFACT_DIGEST"]
    digest = digest.removeprefix("sha256:")
    require(int(os.environ["OWN_ARTIFACT_ID"]) == row["id"] and "sha256:" + digest == row["digest"],
            "action upload output disagrees with artifact API")


CPU_FIELDS = {"cpu", "cpu_affinity", "cpu_quotas"}


def split_configuration(config):
    """Compare all non-CPU inputs; separately bind the actual stock runner CPU."""
    full = config["identity"]
    require(CPU_FIELDS <= full.keys(), "missing stock runner CPU identity")
    cpu = {key: full[key] for key in CPU_FIELDS}
    topology, affinity, quotas = cpu["cpu"], cpu["cpu_affinity"], cpu["cpu_quotas"]
    fields = {"Architecture:", "CPU(s):", "Vendor ID:", "Model name:", "CPU family:",
              "Model:", "Thread(s) per core:", "Core(s) per socket:", "Socket(s):",
              "Stepping:", "Flags:"}
    require(type(topology) is dict and set(topology) == fields
            and all(type(value) is str and value for value in topology.values())
            and topology["Architecture:"] == "x86_64", "invalid stock runner CPU topology")
    require(type(affinity) is list and len(affinity) == 4
            and all(type(n) is int and n >= 0 for n in affinity)
            and affinity == sorted(set(affinity)), "invalid stock runner CPU affinity")
    require(type(quotas) is list and quotas
            and all(type(q) is str and re.fullmatch(r"(?:max|[0-9]+) [0-9]+", q) for q in quotas),
            "invalid stock runner CPU quotas")
    return {**config, "identity": {key: value for key, value in full.items()
                                   if key not in CPU_FIELDS}}, cpu


def cpu_digest(config):
    return sha(encode(split_configuration(config)[1]))


def observe(scope, path, lane, created, phase, cohort, own_cpu=None):
    require((phase == "ready" and isinstance(own_cpu, str)
             and re.fullmatch("[0-9a-f]{64}", own_cpu) is not None)
            or (phase == "ack" and own_cpu is None), "missing or unexpected own CPU binding")
    deadline = created + timedelta(seconds=READY_SECONDS if phase == "ready" else ACK_SECONDS)
    while now() < deadline:
        rows = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope, partial=True)
        before = now()
        found = index_artifacts(decode(get(f"{path}/artifacts?per_page=100", 256*1024)), scope, phase)
        require(all(row["conclusion"] in (None,"success") for row in rows.values()),
                "a peer failed before the visibility check")
        if len(rows) == len(found) == len(LANES):
            break
        time.sleep(3)
    else:
        raise ValueError("artifact visibility deadline missed")
    if phase == "ready":
        require(alive(rows), "producer already terminal before readiness download")
    require(len({r["runner_id"] for r in rows.values()}) == len(LANES)
            and len({r["id"] for r in rows.values()}) == len(LANES), "runner or job identity aliases")
    own_upload(found[lane])
    binding = {}
    for peer, archived in found.items():
        job = rows[peer]
        uploaded = stamp(archived["created_at"])
        require(created <= stamp(job["started_at"]) <= uploaded <= now() <= deadline,
                "artifact outside its job and visibility deadline")
        if job["completed_at"] is not None:
            require(uploaded <= stamp(job["completed_at"]), "artifact created after its job")
        body = payload(get(f"{ACTIONS}/artifacts/{archived['id']}/zip", MAX_ARCHIVE), archived, phase)
        expected = identity(job,peer,scope)
        field = "ready_cohort_sha256" if phase == "ack" else "configuration_sha256"
        expected[field] = cohort
        record = {"id":archived["id"],"digest":archived["digest"],"job_id":job["id"]}
        if phase == "ready":
            cpu_hash = body.get("cpu_sha256")
            require(isinstance(cpu_hash, str) and re.fullmatch("[0-9a-f]{64}", cpu_hash) is not None
                    and (peer != lane or cpu_hash == own_cpu), "invalid or changed CPU receipt binding")
            expected["cpu_sha256"] = cpu_hash
            record["cpu_sha256"] = cpu_hash
        require(body == expected, "foreign receipt or disagreed readiness cohort")
        binding[peer] = record
    require(now() <= deadline, "artifact validation exceeded the deadline")
    witness = None
    if phase == "ready":
        later = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope)
        after = now()
        require(alive(later) and before <= after <= deadline, "peer terminal or late after readiness download")
        require(all(identity(later[key],key,scope) == identity(rows[key],key,scope) for key in LANES),
                "job assignment changed during live read")
        witness = {"before": before.isoformat().replace("+00:00","Z"),
                   "after": after.isoformat().replace("+00:00","Z"),
                   "states": {key: value["status"] for key,value in later.items()}}
    return binding, rows[lane], witness


def write_receipt(path, phase, lane, scope, body):
    raw = encode(body)
    require(0 < len(raw) <= MAX_BODY, "receipt exceeds allowlisted size")
    with (path / (phase + ".json")).open("xb") as file:
        file.write(raw)
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as out:
        out.write(f"{phase}_name={artifact_name(scope,phase,lane)}\n{phase}_path={path / (phase + '.json')}\n")


def prepare_identity(path, scope, lane, created):
    deadline = created + timedelta(seconds=READY_SECONDS)
    while now() < deadline:
        rows = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope, partial=True)
        require(all(row["status"] in ("queued","in_progress") and row["conclusion"] is None
                    for row in rows.values()), "peer terminal before readiness publication")
        if len(rows) == len(LANES):
            own = rows[lane]
            if own["status"] == "in_progress" and positive(own["runner_id"]):
                require(now() <= deadline and own["runner_name"] == os.environ["RUNNER_NAME"],
                        "late preparation or API job is not this assigned runner")
                return identity(own,lane,scope)
        time.sleep(3)
    raise ValueError("matrix assignment visibility deadline")


def matching_cache(table):
    rows = table["actions_caches"]
    exact = [r for r in rows if r["key"] == qualification.CACHE["key"]]
    require(table["total_count"] == len(rows) and len(exact) == 1, "ambiguous or missing cache entry")
    observed, = exact
    expected = qualification.CACHE
    require(all(observed[field] == expected[field] for field in ("id", "key", "version"))
            and observed["size_in_bytes"] == expected["bytes"] and observed["ref"] == "refs/heads/main",
            "cache API row differs from its pin")
    return {**expected, "ref": observed["ref"]}


def restored_configuration():
    expected = qualification.CACHE
    require(os.environ.get("CACHE_FULL_HIT") == "false"
            and os.environ.get("RESTORED_CACHE_KEY") == expected["key"], "wrong actual restore output")
    paths = decode(os.environ.get("RESTORED_CACHE_PATHS", "null"))
    require(paths == PATHS, "wrong exact ordered restored paths")
    cache = matching_cache(decode(get(f"{ACTIONS}/caches?key={expected['key']}&per_page=100", 256*1024)))
    return {"cache": cache, "cache_paths": paths, **qualification.cache_state()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "observe", "finish"))
    step = parser.parse_args().step
    scope, path, lane, created = context()
    local = Path(os.environ["RUNNER_TEMP"]) / "powerset-rendezvous-receipts"
    if step == "prepare":
        assigned = prepare_identity(path, scope, lane, created)
        config = restored_configuration()
        local.mkdir(mode=0o700)
        (local / "configuration.json").write_bytes(encode(config))
        shared, cpu = split_configuration(config)
        write_receipt(local, "ready", lane, scope, {**assigned, "configuration_sha256":sha(encode(shared)),
                                                    "cpu_sha256":sha(encode(cpu))})
    elif step == "observe":
        original = decode((local / "configuration.json").read_bytes())
        shared, cpu = split_configuration(original)
        binding, own, witness = observe(scope, path, lane, created, "ready",
                                        sha(encode(shared)), sha(encode(cpu)))
        body = {**identity(own, lane, scope), "ready_cohort_sha256":sha(encode(binding))}
        (local / "ready-ledger.json").write_bytes(encode(binding))
        (local / "ready-observed.json").write_bytes(encode(witness))
        write_receipt(local, "ack", lane, scope, body)
    else:
        ready = decode((local / "ready-ledger.json").read_bytes())
        cohort = sha(encode(ready))
        acks, own, _ = observe(scope, path, lane, created, "ack", cohort)
        config = restored_configuration()
        require(encode(config) == (local / "configuration.json").read_bytes(), "configuration changed after readiness")
        witness = decode((local / "ready-observed.json").read_bytes())
        shared, cpu = split_configuration(config)
        own_cpu = sha(encode(cpu))
        require(ready[lane]["cpu_sha256"] == own_cpu, "own CPU not bound in acknowledged cohort")
        print("POWERSET_OPERATIONAL_V1 " + encode({
            **identity(own, lane, scope), "ready":ready, "acks":acks, "ready_cohort_sha256":cohort,
            "configuration_sha256":sha(encode(shared)), "cpu_sha256":own_cpu, "readiness_observations":witness,
        }).decode(), flush=True)
        qualification.qualify(lane, {key:config[key] for key in ("identity", "precompile_caches", "initial_bytes")})


if __name__ == "__main__":
    try:
        main()
    except ValueError as error:
        raise SystemExit(str(error)) from None
