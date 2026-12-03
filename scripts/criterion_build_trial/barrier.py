#!/usr/bin/env python3
"""Read-only exact-run readiness and acknowledgement for the build-only trial."""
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

BASE = "5e1df903a2cbde786bc74e46eb216663934726a6"
TREE = "834f708232065ddc77a6a4af53c24aa031d49da9"
REPO = "ekhodzitsky/gigastt"
REPO_ID = 1206012161
BRANCH = "research/criterion-build-comparison"
WORKFLOW_ID = 258497568
LANES = {"serial", "base-lane", "candidate-lane"}
ACTIONS = f"repos/{REPO}/actions"
PREFIX = "scripts/criterion_build_trial/"
CAPSULE_MAX = 248 * 2**20
MAX_ARCHIVE = 32 * 1024
MAX_BODY = 8192
READY_SECONDS = 420
ACK_SECONDS = 470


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
    require(re.fullmatch(r"age1[0-9a-z]{58}",os.environ.get("EVIDENCE_RECIPIENT","")),
            "invalid evidence recipient")
    require(os.environ["GITHUB_REPOSITORY"] == REPO
            and os.environ["GITHUB_REF"] == f"refs/heads/{BRANCH}"
            and os.environ["GITHUB_EVENT_NAME"] == "workflow_dispatch"
            and os.environ["GITHUB_RUN_ATTEMPT"] == "1",
            "wrong repository, ref, trigger or attempt")
    head = os.environ["GITHUB_SHA"]
    require(re.fullmatch("[0-9a-f]{40}", head) and git("rev-parse", "HEAD") == head
            and git("show", "-s", "--format=%P", "HEAD") == BASE
            and git("rev-parse", f"{BASE}^{{tree}}") == TREE
            and ".github/workflows/ci.yml" in git("diff", "--name-only", BASE, head).splitlines()
            and all(name == ".github/workflows/ci.yml" or name.startswith(PREFIX)
                    for name in git("diff", "--name-only", BASE, head).splitlines()),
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
    return f"criterion-build-{scope['run_id']}-a1-{phase}-{lane}"


def job_rows(table, scope, *, partial=False):
    names = {f"Criterion build comparison ({lane})": lane for lane in LANES}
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
    require(table["total_count"] == len(rows) <= 9, "wrong artifact list size or pagination")
    expected = {artifact_name(scope, mark, lane) for mark in ("ready","ack","build") for lane in LANES}
    found = {}
    for row in rows:
        workflow = row["workflow_run"]
        require(row["name"] in expected and row["name"] not in found
                and positive(row["id"]) and type(row["size_in_bytes"]) is int
                and 0 < row["size_in_bytes"] <= (CAPSULE_MAX if row["name"] in
                        {artifact_name(scope,"build",peer) for peer in LANES - {"serial"}} else MAX_ARCHIVE)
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



def make_preparation(prepared):
    tool_identity = {**prepared["host"], "system_native": sha(encode(prepared["native"]))}
    roles = {role: {key: value[key] for key in
                   ("paths", "source_pin", "seed", "unit_graph_sha256", "native", "admitted",
                    "compiled_state", "initial_target_count")}
             for role, value in prepared["roles"].items()}
    return {"host": tool_identity, "roles": roles}


def verify_preparation(value, lane):
    from prepare import JOBS, ROLE_SOURCE, LOCK, LIB, SIZE, TRIPLE, ORT
    require(isinstance(value, dict) and set(value) == {"host", "roles"}, "invalid preparation")
    host, roles = value["host"], value["roles"]
    require(isinstance(host, dict) and set(host) == {
        "image", "cpu_max_chain", "effective_cpuset", "affinity", "cpu_topology",
        "cargo_jobs", "compile_flags", "tools", "system_native"}, "incomplete matching host")
    require(host["image"] == os.environ["EXPECTED_IMAGE"] and host["cargo_jobs"] == 4
            and len(host["affinity"]) >= host["cargo_jobs"] and host["cpu_max_chain"], "wrong image or quota schema")
    require(all(re.fullmatch(r"[0-9a-f]{64}", host[key]) for key in
                ("cpu_topology", "compile_flags", "tools", "system_native")), "wrong host digests")
    require(set(roles) == set(JOBS[lane]), "wrong owned roles")
    for role, item in roles.items():
        revision, tree = ROLE_SOURCE[role]
        temporary, target = "/home/runner/work/_temp", "/home/runner/work/gigastt/gigastt/target"
        paths = {"source": f"{temporary}/gigastt-benchmark-sources/{role}/{revision}",
                 "target": f"{target}/benchmark-builds/{role}/{revision}",
                 "cargo_home": f"{temporary}/gigastt-benchmark-cargo/{role}/{revision}",
                 "home": f"{temporary}/gigastt-benchmark-home/{role}/{revision}"}
        native = f"{paths['home']}/.cache/ort.pyke.io/dfbin/{TRIPLE}/{ORT}/libonnxruntime.a"
        reference = decode((Path(__file__).parent / "reference.json").read_bytes())
        require(set(item) == {"paths", "source_pin", "seed", "unit_graph_sha256", "native", "admitted",
                              "compiled_state", "initial_target_count"}
                and item["source_pin"] == {"revision":revision,"tree":tree,"lock":LOCK}
                and item["paths"] == paths and item["admitted"] == 315
                and item["unit_graph_sha256"] == reference["graph_sha256"]
                and item["compiled_state"] == "absent" and item["initial_target_count"] == 0
                and re.fullmatch(r"[0-9a-f]{64}", item["seed"])
                and item["native"] == {"path":native,"sha256":LIB,"bytes":SIZE}, "wrong role structure or pins")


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
    ready_hashes = {}
    recipient = None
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
        if phase == "ready":
            if peer == "base-lane":
                recipient = body.pop("age_recipient", None)
                require(isinstance(recipient,str) and re.fullmatch(r"age1[0-9a-z]{58}",recipient),
                        "receiver public key missing or invalid")
            ready_hash = body.pop("preparation", None)
            from prepare import JOBS
            require(isinstance(ready_hash,dict) and set(ready_hash) == {"host_sha256","roles"}
                    and set(ready_hash["roles"]) == set(JOBS[peer])
                    and all(re.fullmatch(r"[0-9a-f]{64}",value) for value in
                            (ready_hash["host_sha256"],*ready_hash["roles"].values())),
                    "invalid scope-bound preparation digests")
            ready_hashes[peer] = ready_hash
        expected["evidence_recipient_sha256"] = sha(os.environ["EVIDENCE_RECIPIENT"].encode())
        require(body == expected, "foreign receipt or disagreed readiness cohort")
        binding[peer] = {"id":archived["id"],"digest":archived["digest"],"job_id":job["id"]}
    require(now() <= deadline, "artifact validation exceeded the deadline")
    witness = None
    if phase == "ready":
        serial = ready_hashes["serial"]
        require(all(current["host_sha256"] == serial["host_sha256"] for current in ready_hashes.values()),
                "runner image, CPU, quota, tool or system native mismatch")
        require(all(ready_hashes[f"{role}-lane"]["roles"][role] == serial["roles"][role]
                    for role in ("base", "candidate")), "source, role roots or public seed mismatch")
        later = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope)
        after = now()
        require(alive(later) and before <= after <= deadline, "peer terminal or late after readiness download")
        require(all(identity(later[key],key,scope) == identity(rows[key],key,scope) for key in LANES),
                "job assignment changed during live read")
        witness = {"before": before.isoformat().replace("+00:00","Z"),
                   "after": after.isoformat().replace("+00:00","Z"),
                   "states": {key: value["status"] for key,value in later.items()}}
    return binding, rows[lane], witness, recipient, ready_hashes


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
    parser.add_argument("step", choices=("check-run","prepare","observe","finish","attest-build","attest-received"))
    step = parser.parse_args().step
    scope,path,lane,created = context()
    local = Path(os.environ["RUNNER_TEMP"]) / "criterion-build-receipts"
    if step.startswith("attest-"):
        phase = step.removeprefix("attest-")
        require(phase == "build" or lane == "base-lane", "wrong upload witness lane")
        artifact_id = int(os.environ["OWN_ARTIFACT_ID"])
        require(artifact_id > 0 and now() <= created + timedelta(minutes=60), "late or invalid upload witness")
        row = decode(get(f"{ACTIONS}/artifacts/{artifact_id}",256*1024))
        name = (artifact_name(scope,"build",lane) if phase=="build" else
                f"criterion-build-{scope['run_id']}-a1-received")
        workflow = row["workflow_run"]
        require(row["name"] == name and row["id"] == artifact_id and row["expired"] is False and
                re.fullmatch(r"sha256:[0-9a-f]{64}",row["digest"]) and
                (workflow["id"],workflow["repository_id"],workflow["head_repository_id"],workflow["head_sha"],
                 workflow["head_branch"]) == (scope["run_id"],REPO_ID,REPO_ID,scope["head_sha"],BRANCH),
                "upload witness is not the immutable same-run object")
        own_upload(row)
        jobs = job_rows(decode(get(f"{path}/attempts/1/jobs?per_page=100",1024*1024)),scope)
        own = jobs[lane]
        require(own["status"]=="in_progress" and own["runner_name"]==os.environ["RUNNER_NAME"] and
                stamp(own["started_at"]) <= stamp(row["created_at"]) <= now(),
                "upload witness is not this active job")
        print("CRITERION_BUILD_UPLOAD_V1 " + encode({
            **identity(own,lane,scope), "phase":phase,
            "artifact":{key:row[key] for key in ("id","digest","size_in_bytes","created_at","name")}}).decode())
        return
    if step == "check-run":
        require(now() < created + timedelta(seconds=READY_SECONDS), "precompile deadline already exhausted")
        return
    if step == "prepare":
        assigned = prepare_identity(path,scope,lane,created)
        local.mkdir(mode=0o700)
        prepared = decode((Path(os.environ["RUNNER_TEMP"]) / "criterion-build-private/preparation.json").read_bytes())
        require(prepared["scope"] == "unbound hosted preparation" and prepared["lane"] == lane
                and prepared["go"] is False, "not an exact preparation receipt")
        readiness = make_preparation(prepared)
        verify_preparation(readiness, lane)
        projection = {"host_sha256":sha(encode(readiness["host"])),
                      "roles":{role:sha(encode(data)) for role,data in readiness["roles"].items()}}
        body = {**assigned,"preparation":projection,
                "evidence_recipient_sha256":sha(os.environ["EVIDENCE_RECIPIENT"].encode())}
        if lane == "base-lane":
            body["age_recipient"] = (local.parent/"criterion-build-inputs/recipient.txt").read_text().strip()
            require(re.fullmatch(r"age1[0-9a-z]{58}",body["age_recipient"]), "invalid receiver public key")
        write_receipt(local,"ready",lane,scope,body)
    elif step == "observe":
        binding,own,witness,recipient,hashes = observe(scope,path,lane,created,"ready")
        body = {**identity(own,lane,scope),"ready_cohort_sha256":sha(encode(binding)),
                "evidence_recipient_sha256":sha(os.environ["EVIDENCE_RECIPIENT"].encode())}
        (local / "ready-ledger.json").write_bytes(encode(binding))
        (local / "ready-observed.json").write_bytes(encode(witness))
        (local/"recipient.txt").write_text(recipient)
        (local/"preparation-hashes.json").write_bytes(encode(hashes))
        write_receipt(local,"ack",lane,scope,body)
    else:
        ready = decode((local / "ready-ledger.json").read_bytes())
        cohort = sha(encode(ready))
        acks,own,_,_,_ = observe(scope,path,lane,created,"ack",cohort)
        witness = decode((local / "ready-observed.json").read_bytes())
        launch = {
            **identity(own,lane,scope), "ready":ready, "acks":acks, "ready_cohort_sha256":cohort,
            "created":created.isoformat().replace("+00:00","Z"),
            "readiness_observations":witness,"cargo_invocations":0,
        }
        proof = decode((local/"preparation-hashes.json").read_bytes())
        (local / "launch.json").write_bytes(encode({**launch,"preparations":proof}))
        print("CRITERION_BUILD_READY_V1 " + encode(launch).decode())


if __name__ == "__main__":
    main()
