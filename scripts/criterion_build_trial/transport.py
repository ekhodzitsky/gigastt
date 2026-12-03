"""Transfer and verify only the nine ELF build artifacts and their manifest."""
from datetime import timedelta
import hashlib
import io
import json
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tarfile
import time
import zipfile

import barrier
from prepare import digest, require, ROLE_SOURCE, LOCK

FILES = {"ctc_beam", "decode", "file_scheduling", "mel", "raw_telephony", "resample",
         "tokenizer", "transcript_snapshot", "tokenizer_crossover.so"}
RAW_LIMIT = 2**31
MANIFEST_LIMIT = 32768
CAPSULE_LIMIT = 247 * 2**20


def member(name, size, mode=0o644):
    item = tarfile.TarInfo(name)
    item.size = size
    item.mode = mode
    return item


def verify_capsule(path, *, expected):
    require(0 < path.stat().st_size <= CAPSULE_LIMIT, "capsule size outside cap")
    with subprocess.Popen(["timeout", "--kill-after=2", "90", "zstd", "-dc", "--", path], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as process:
        try:
            with tarfile.open(fileobj=process.stdout, mode="r|") as tar:
                metadata = tar.next()
                require(metadata is not None and metadata.name == "manifest.json" and metadata.isreg()
                        and 0 < metadata.size <= MANIFEST_LIMIT, "invalid capsule manifest member")
                manifest = barrier.decode(tar.extractfile(metadata).read())
                expected(manifest)
                files = manifest["files"]
                require(set(files) == FILES and all(type(x["bytes"]) is int and x["bytes"] > 0 for x in files.values())
                        and sum(x["bytes"] for x in files.values()) <= RAW_LIMIT, "wrong artifact set or size")
                for name in sorted(FILES):
                    item = tar.next()
                    require(item is not None and item.name == f"artifacts/{name}" and item.isreg()
                            and not item.linkname and not item.pax_headers and not item.sparse
                            and item.mode == files[name]["mode"] and item.size == files[name]["bytes"],
                            "wrong ordered capsule member")
                    with tar.extractfile(item) as stream:
                        checksum = hashlib.sha256()
                        header = stream.read(20)
                        require(header[:7] == b"\x7fELF\x02\x01\x01" and header[18:20] == b"\x3e\x00", "not a pinned ELF type")
                        checksum.update(header)
                        while chunk := stream.read(2**20):
                            checksum.update(chunk)
                    require(checksum.hexdigest() == files[name]["sha256"], f"artifact digest mismatch: {name}")
                require(tar.next() is None and not any(tar.fileobj.read(10240)) and not tar.fileobj.read(1),
                        "unexpected extra capsule member or bytes")
            require(process.wait(timeout=3) == 0, "capsule decoder failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    return manifest


def package(output, manifest, binaries):
    require(set(binaries) == set(manifest["files"]) == FILES, "wrong package inventory")
    raw = barrier.encode(manifest)
    require(0 < len(raw) <= MANIFEST_LIMIT, "manifest exceeds bounded shape")
    path = output / "capsule.tar.zst"
    with path.open("xb") as file, subprocess.Popen(
        ["timeout", "--kill-after=2", "90", "prlimit", f"--fsize={CAPSULE_LIMIT}:{CAPSULE_LIMIT}", "--",
         "zstd", "-6", "-T1", "-q"], stdin=subprocess.PIPE, stdout=file,
    ) as process:
        try:
            with tarfile.open(fileobj=process.stdin, mode="w|", format=tarfile.USTAR_FORMAT) as tar:
                tar.addfile(member("manifest.json", len(raw)), io.BytesIO(raw))
                for name, binary in sorted(binaries.items()):
                    info = manifest["files"][name]
                    require(not binary.is_symlink() and info["bytes"] == binary.stat().st_size
                            and digest(binary) == info["sha256"], "artifact changed before packaging")
                    with binary.open("rb") as source:
                        tar.addfile(member(f"artifacts/{name}", info["bytes"], info["mode"]), source)
            process.stdin.close()
            require(process.wait(timeout=90) == 0, "capsule compression failed")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
    verify_capsule(path, expected=lambda candidate: require(candidate == manifest, "capsule manifest drifted"))
    return path


def age_binary():
    path = Path(os.environ["RUNNER_TEMP"]) / "criterion-age/age"
    require(digest(path) == "6626cb0c408c915ed7a0142e07a372407b7026acc851ae9850bdfed17f5707af",
            "unexpected capsule encryption tool")
    return path


def encrypt(capsule, recipient):
    encrypted = capsule.with_name(capsule.name + ".age")
    require(not encrypted.exists(), "stale encrypted capsule")
    subprocess.run([age_binary(), "-r", recipient, "-o", encrypted, capsule], check=True, timeout=90)
    require(0 < encrypted.stat().st_size <= CAPSULE_LIMIT, "encrypted capsule size exceeded")
    capsule.unlink()
    return encrypted


def download(row, destination):
    deadline = time.monotonic() + 90
    checksum = hashlib.sha256()
    transferred = 0
    endpoint = f"{barrier.ACTIONS}/artifacts/{row['id']}/zip"
    with destination.open("xb") as output, subprocess.Popen(
        ["gh", "api", "--method", "GET", endpoint], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
    ) as child:
        try:
            with selectors.DefaultSelector() as selected:
                selected.register(child.stdout, selectors.EVENT_READ)
                while True:
                    remaining = deadline - time.monotonic()
                    require(remaining > 0 and selected.select(remaining), "capsule download deadline")
                    chunk = os.read(child.stdout.fileno(), 2**20)
                    if not chunk:
                        break
                    transferred += len(chunk)
                    require(transferred <= row["size_in_bytes"] <= barrier.CAPSULE_MAX, "capsule exceeds byte budget")
                    checksum.update(chunk)
                    output.write(chunk)
            require(child.wait(timeout=max(0.1, deadline - time.monotonic())) == 0, "capsule download failed")
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
    require(transferred == row["size_in_bytes"] and "sha256:" + checksum.hexdigest() == row["digest"],
            "uploaded outer archive length or digest mismatch")


def validate_remote(manifest, scope, peer, job, row):
    expected = {"base-lane": "base", "candidate-lane": "candidate"}[peer]
    revision, tree = ROLE_SOURCE[expected]
    require(manifest["scope"] == scope and manifest["lane"] == peer and manifest["job_id"] == job["id"]
            and manifest["role"] == expected and manifest["runtime_calls"] == 0,
            "unexpected actual artifact role/run")
    require(manifest["preparation"]["source_pin"] == {"revision":revision,"tree":tree,"lock":LOCK},
            "unexpected actual artifact release inputs")
    began, verified, uploaded = map(barrier.stamp, (manifest["started_at"],manifest["verified_at"],row["created_at"]))
    require(barrier.stamp(job["started_at"]) <= began <= verified < uploaded + timedelta(seconds=1) and uploaded <= barrier.now(),
            "invalid producer phase chronology")


def collect():
    scope, path, lane, created = barrier.context()
    require(lane == "base-lane", "wrong artifact consumer lane")
    root = Path(os.environ["RUNNER_TEMP"]) / "criterion-build-private"
    destination = root / "received"
    destination.mkdir(mode=0o700)
    deadline = created + timedelta(minutes=59)
    results = {}
    baseline = int((root.parent / "criterion-free-bytes").read_text())
    peak = int((root / "producer-peak.txt").read_text())

    def resources():
        nonlocal peak
        current = shutil.disk_usage(root).free
        peak = max(peak, baseline - current)
        require(peak < 6 * 2**30 and current >= 2**30,
                "collector exceeded its reserved storage budget")
        require(barrier.now() < deadline, "collector missed its global deadline")
    while len(results) < 2:
        resources()
        jobs = barrier.job_rows(barrier.decode(barrier.get(f"{path}/attempts/1/jobs?per_page=100", 1024*1024)), scope)
        found = barrier.index_artifacts(barrier.decode(barrier.get(f"{path}/artifacts?per_page=100", 256*1024)), scope, "build")
        require(all(job["conclusion"] in (None,"success") for job in jobs.values()), "peer build did not succeed")
        for peer in ("base-lane", "candidate-lane"):
            if peer in results or peer not in found:
                continue
            row = found[peer]
            if peer == lane:
                barrier.own_upload(row)
            archive = destination / f"{peer}.zip"
            before = barrier.now()
            download(row, archive)
            downloaded = barrier.now()
            resources()
            encrypted = destination / f"{peer}.tar.zst.age"
            capsule = destination / f"{peer}.tar.zst"
            with zipfile.ZipFile(archive) as zipfile_object:
                entries = zipfile_object.infolist()
                require(len(entries) == 1 and entries[0].filename == "capsule.tar.zst.age"
                        and 0 < entries[0].file_size <= CAPSULE_LIMIT, "invalid upload archive inventory")
                with zipfile_object.open(entries[0]) as file, encrypted.open("xb") as output:
                    shutil.copyfileobj(file, output)
            key = root.parent / "criterion-build-inputs/recipient.key"
            require(key.is_file() and not key.is_symlink() and key.stat().st_mode & 0o777 == 0o600,
                    "receiver identity absent or has unsafe permissions")
            subprocess.run([age_binary(), "-d", "-i", key, "-o", capsule, encrypted], check=True, timeout=90)
            manifest = verify_capsule(capsule, expected=lambda item: validate_remote(item, scope, peer, jobs[peer], row))
            launch = barrier.decode((root.parent/"criterion-build-receipts/launch.json").read_bytes())
            comparison = launch["preparations"][peer]
            require(manifest["host_sha256"] == comparison["host_sha256"] and
                    manifest["preparation_sha256"] == comparison["roles"][manifest["role"]],
                    "received artifact preparation disagrees with readiness")
            resources()
            results[peer] = {"manifest": manifest, "artifact": {key:row[key] for key in ("id","digest","size_in_bytes","created_at")},
                             "download_started_at": before.isoformat().replace("+00:00","Z"),
                             "downloaded_at": downloaded.isoformat().replace("+00:00","Z"),
                             "verified_at": barrier.now().isoformat().replace("+00:00","Z")}
            archive.unlink()
            encrypted.unlink()
            capsule.unlink()
        if len(results) < 2:
            time.sleep(5)
    transferred = 2 * sum(item["artifact"]["size_in_bytes"] for item in results.values())
    require(transferred <= 4 * barrier.CAPSULE_MAX < 2**30, "outer archive roundtrip cap exceeded")
    report = {"scope": scope, "created_at": created.isoformat().replace("+00:00","Z"),
              "roundtrip_archive_payload_bytes": transferred, "peak_allocated_bytes": peak, "received": results}
    key = root.parent / "criterion-build-inputs/recipient.key"
    key.unlink()
    receipt = destination / "received.json"
    receipt.write_bytes(barrier.encode(report))
    receipt = encrypt(receipt, os.environ["EVIDENCE_RECIPIENT"])
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"receipt_path={receipt}\n")


if __name__ == "__main__":
    collect()
