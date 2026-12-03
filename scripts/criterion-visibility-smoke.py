#!/usr/bin/env python3
"""Read-only Actions API smoke with tiny, allowlisted metadata receipts."""
import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import selectors
import subprocess
import time
import zipfile

BASE = "42932fb9856832d05910ba93a3af0996f22de917"
TREE = "d222a5eeb707faf32dbc1ca74a51e18a7007ec12"
REPO = "ekhodzitsky/gigastt"
REPO_ID = 1206012161
BRANCH = "research/criterion-artifact-visibility"
WORKFLOW_ID = 258497568
LANES = {"serial", "base-lane", "candidate-lane"}
ACTIONS = f"repos/{REPO}/actions"
FILES = {".github/workflows/ci.yml", "scripts/criterion-visibility-smoke.py"}
MAX_ARCHIVE = 32 * 1024
MAX_BODY = 4096
READY_SECONDS = 120
ACK_SECONDS = 165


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
    require(re.fullmatch("[0-9a-f]{40}", head) and git("rev-parse", "HEAD") == head
            and git("show", "-s", "--format=%P", "HEAD") == BASE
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
    return f"criterion-visibility-{scope['run_id']}-a1-{phase}-{lane}"


def job_rows(table, scope, *, partial=False):
    names = {f"Criterion visibility ({lane})": lane for lane in LANES}
    rows = table["jobs"]
    count = table["total_count"]
    require(type(count) is int and 0 <= len(rows) <= count <= 3 and (partial or len(rows) == 3),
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
    require(table["total_count"] == len(rows) <= 6, "wrong artifact list size or pagination")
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


def observe(scope, path, lane, created, phase, cohort=None):
    deadline = created + timedelta(seconds=READY_SECONDS if phase == "ready" else ACK_SECONDS)
    while now() < deadline:
        rows = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope, partial=True)
        before = now()
        found = index_artifacts(decode(get(f"{path}/artifacts?per_page=100", 256*1024)), scope, phase)
        require(all(row["conclusion"] in (None,"success") for row in rows.values()),
                "a peer failed before the visibility check")
        if len(rows) == len(found) == 3:
            break
        time.sleep(3)
    else:
        raise ValueError("artifact visibility deadline missed")
    if phase == "ready":
        require(alive(rows), "producer already terminal before readiness download")
    require(len({r["runner_id"] for r in rows.values()}) == 3
            and len({r["id"] for r in rows.values()}) == 3, "runner or job identity aliases")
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
        if phase == "ack":
            expected["ready_cohort_sha256"] = cohort
        require(body == expected, "foreign receipt or disagreed readiness cohort")
        binding[peer] = {"id":archived["id"],"digest":archived["digest"],"job_id":job["id"]}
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
        if len(rows) == 3:
            own = rows[lane]
            if own["status"] == "in_progress" and positive(own["runner_id"]):
                require(now() <= deadline and own["runner_name"] == os.environ["RUNNER_NAME"],
                        "late preparation or API job is not this assigned runner")
                return identity(own,lane,scope)
        time.sleep(3)
    raise ValueError("matrix assignment visibility deadline")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare","observe","finish"))
    step = parser.parse_args().step
    scope,path,lane,created = context()
    local = Path(os.environ["RUNNER_TEMP"]) / "criterion-visibility-receipts"
    if step == "prepare":
        assigned = prepare_identity(path,scope,lane,created)
        local.mkdir(mode=0o700)
        write_receipt(local,"ready",lane,scope,assigned)
    elif step == "observe":
        binding,own,witness = observe(scope,path,lane,created,"ready")
        body = {**identity(own,lane,scope),"ready_cohort_sha256":sha(encode(binding))}
        (local / "ready-ledger.json").write_bytes(encode(binding))
        (local / "ready-observed.json").write_bytes(encode(witness))
        write_receipt(local,"ack",lane,scope,body)
    else:
        ready = decode((local / "ready-ledger.json").read_bytes())
        cohort = sha(encode(ready))
        acks,own,_ = observe(scope,path,lane,created,"ack",cohort)
        witness = decode((local / "ready-observed.json").read_bytes())
        print("CRITERION_VISIBILITY_V1 " + encode({
            **identity(own,lane,scope), "ready":ready, "acks":acks, "ready_cohort_sha256":cohort,
            "readiness_observations":witness,"cargo_invocations":0,
        }).decode())


if __name__ == "__main__":
    main()
