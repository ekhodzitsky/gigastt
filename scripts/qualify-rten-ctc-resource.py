#!/usr/bin/env python3
"""One bounded, same-binary v4 CTC resource comparison on a standard hosted VM.

No transcript, audio, feature or tensor bytes are printed or uploaded.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request

CASES = (
    ("ru_ru", 251, 1772, 101760, "e810708e2f669fe1e05e88c51e9d3761db4575d48f9ad4eefca49fdcdab6b8b3", "db5580114b58b73bd8f0cae784b01323830da635dc7b9cf315c2b394714037b8"),
    ("ru_ru", 34, 1769, 189120, "b6673f320a413cbe5283288d79a42fb3b4ca25a225453215823d829f9124a214", "5154e0c07848255f8e8ef7f044d4ac25adbd11c99662fa4fb171485235e74579"),
    ("ru_ru", 281, 1680, 214080, "3d292d95ac894f52ddc962f94fb49f3f6ebbd52a4df643f062d25143f2d74818", "73769f74cc42ded574910736bf4c7cd04377156aeb3b3720a6136312dbf4821c"),
    ("en_us", 236, 1699, 126720, "64122df2e0a1bab9772f426e4d6a8b400ec62cd52c34dd630482c52b23e63578", "a41a60a3aaaa0b5d4e5e4292e3b3e5481eb92174fa77b660ca431c64ed399438"),
    ("en_us", 83, 1896, 240000, "85cc9b1b455849836fec004ea6904ab05f67b63c2a9766227f0e3e721850e8f6", "86a6272580596a307ed4c98abb32f6abe17281421fdedb7a010b199d4fdb46bd"),
    ("en_us", 73, 1911, 238080, "823457aee2465b8539b56730ac60a84e6d83bf4e9fb7e8d6b733d48c0c97375d", "db8b4799964b295293a25e6d1119dc9be362a93716b84bb25712f0c9b3222c00"),
)
# Canonical text/word/time/duration digests from both independently
# verified local arms, excluding floating confidence values.
EXPECTED = (
    "924724695e686aea20f6ac494aa24ede876373520aae14db8f45aa7f98b8fd04",
    "5a1f326104ea6cb1706e65dce212daea4a67f7f1653bd2236896a8b00589ebb2",
    "6f5876f75d4d02bafe8e4d43ea4ca60a418ee1d42c6246c3fee530c63594861a",
    "beee8ba4c570c4e766cef1ba9d43d7f436c4c6c5f2feb74298b5e20ee615442a",
    "540eb2e7078a97f3c1b53fa18491820ffba616d4b762c561088af2cfb809522e",
    "ac231720e3766eaee8615ac0e58c0a057be6708db11e7bced6b5cc541e7a31de",
)
ORDER = ("ort", "rten", "rten", "ort")
PEAK_METRICS = ("peak_rss_kib", "peak_pss_kib", "peak_uss_kib")
TIME_METRICS = ("cold_s", "steady_cpu_s", "steady_rtf")
LIMIT = 6 * 1024 ** 3
ARM_SECONDS = 300
BASE = "http://127.0.0.1:9876"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def identity(config, row):
    return f"{config}-{row:04d}"


def extract(directory):
    import pyarrow.parquet as pq

    for config in ("ru_ru", "en_us"):
        wanted = {case[1]: case for case in CASES if case[0] == config}
        index = 0
        for batch in pq.ParquetFile(directory / f"{config}.parquet").iter_batches(
            batch_size=16, columns=["audio", "id", "num_samples", "raw_transcription"]
        ):
            for row in batch.to_pylist():
                if index in wanted:
                    _, _, sentence, samples, sha, reference_sha = wanted.pop(index)
                    require(row["id"] == sentence and row["num_samples"] == samples,
                            "source metadata mismatch")
                    data = row["audio"]["bytes"]
                    require(digest(data) == sha, "audio mismatch")
                    require(digest(row["raw_transcription"].encode()) == reference_sha,
                            "reference mismatch")
                    (directory / f"{identity(config, index)}.wav").write_bytes(data)
                index += 1
            if not wanted:
                break
        require(not wanted, "missing selected rows")


def read_kib(path):
    values = {}
    for line in path.read_text().splitlines():
        key, _, tail = line.partition(":")
        fields = tail.split()
        if len(fields) == 2 and fields[1] == "kB":
            values[key] = int(fields[0])
    return values


def snapshot(pid):
    root = Path("/proc") / str(pid)
    stat = (root / "stat").read_text().rsplit(")", 1)[1].split()
    status = read_kib(root / "status")
    smaps = read_kib(root / "smaps_rollup")
    values = {
        "cpu_s": (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK"),
        "peak_rss_kib": status["VmHWM"],
        "peak_pss_kib": smaps["Pss"],
        "peak_uss_kib": smaps["Private_Clean"] + smaps["Private_Dirty"],
    }
    require(smaps["Swap"] == 0, "unexpected process swap")
    return values


def response_identity(result, samples):
    require(isinstance(result["text"], str) and result["text"].strip(),
            "empty transcript")
    duration = result["duration"]
    require(math.isfinite(duration) and abs(duration - samples / 16000) <= 2 / 16000,
            "wrong duration")
    words = []
    prev = 0
    for word in result["words"]:
        start, end = word["start"], word["end"]
        require(math.isfinite(start) and math.isfinite(end) and
                prev <= start <= end <= duration + 2 / 16000, "invalid word time")
        words.append((word["word"], start, end))
        prev = end
    require(bool(words), "empty words")
    return digest(json.dumps([result["text"], words, duration],
                             ensure_ascii=False, separators=(",", ":")).encode())


def request(payload, samples, timeout):
    req = urllib.request.Request(
        BASE + "/v1/transcribe?model_family=gigaam_v4&model_head=ctc&transcript_style=raw",
        data=payload, headers={"Content-Type": "application/octet-stream"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        require(response.status == 200, "REST failed")
        return response_identity(json.load(response), samples)


def negative_requests(payload, remaining):
    observed = []
    for query, status, code in (
        ("transcript_style=e2e", 409, "variant_not_loaded"),
        ("diarization=true", 400, "unsupported_v4_option"),
    ):
        req = urllib.request.Request(
            BASE + "/v1/transcribe?" + query, data=payload,
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(req, timeout=remaining()):
                raise ValueError("unsupported request unexpectedly succeeded")
        except urllib.error.HTTPError as error:
            with error:
                require(error.code == status and json.load(error)["code"] == code,
                        "wrong error contract")
            observed.append([status, code])
    return observed


def compare(rows):
    require(tuple(row["executor"] for row in rows) == ORDER, "wrong run order")
    require(all(tuple(row["outputs"]) == EXPECTED for row in rows),
            "response text/timestamp mismatch")
    require(all(row["errors"] == [[409, "variant_not_loaded"],
                                  [400, "unsupported_v4_option"]] for row in rows),
            "public error contract mismatch")
    summary = {}
    unstable = []
    failed = []
    for metric in (*PEAK_METRICS, *TIME_METRICS):
        ort = [row[metric] for row in rows if row["executor"] == "ort"]
        rten = [row[metric] for row in rows if row["executor"] == "rten"]
        require(all(math.isfinite(x) and x > 0 for x in ort + rten), "missing metric")
        if any(max(group) / min(group) > 1.05 for group in (ort, rten)):
            unstable.append(metric)
        baseline = sum(ort) / len(ort)
        candidate = sum(rten) / len(rten)
        if metric in PEAK_METRICS:
            passed = candidate <= 0.8 * baseline and baseline - candidate >= 256 * 1024
        else:
            passed = candidate <= 1.05 * baseline
        summary[metric] = {"ort": baseline, "rten": candidate, "passed": passed}
        if not passed:
            failed.append(metric)
    return {"status": "INCONCLUSIVE_UNSTABLE" if unstable else "NO_GO" if failed else "GO",
            "unstable": unstable, "failed": failed, "metrics": summary}


def check_affinity(pid, cpu):
    tasks = list((Path("/proc") / str(pid) / "task").iterdir())
    require(bool(tasks), "no process threads")
    for task in tasks:
        try:
            require(os.sched_getaffinity(int(task.name)) == {cpu},
                    "worker affinity escaped")
        except ProcessLookupError:
            # A thread exited between enumeration and query.
            continue


def arm(executor, binary, pack, runtime, inputs, cpu):
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith(("GIGASTT_", "MKL_", "OMP_", "ORT_", "RTEN_"))
        and key not in {"LD_PRELOAD", "LD_AUDIT"}
    }
    env.update(GIGASTT_PRIVATE_CTC_EXECUTOR=executor, RUST_LOG="off")
    args = [str(binary), "--offline", "serve", "--host", "127.0.0.1", "--port", "9876",
            "--model-family", "gigaam_v4", "--model-head", "ctc",
            "--model-precision", "fp32", "--transcript-style", "raw",
            "--execution-provider", "cpu", "--encoder-intra-threads", "1",
            "--pool-size", "1", "--pool-min-size", "1",
            "--model-dir", str(pack), "--v4-mkl-runtime-dir", str(runtime)]
    def child_setup():
        os.sched_setaffinity(0, {cpu})
        resource.setrlimit(resource.RLIMIT_AS, (LIMIT, LIMIT))

    def remaining(deadline):
        value = deadline - time.monotonic()
        require(value > 0, "arm deadline elapsed")
        require(not error, "resource sampling failed")
        return min(value, 120)

    maximum = dict.fromkeys(PEAK_METRICS, 0)
    error = []
    stop = threading.Event()
    started = time.monotonic()
    deadline = started + ARM_SECONDS
    with tempfile.TemporaryFile() as log:
        child = subprocess.Popen(args, env=env, stdout=log, stderr=log,
                                 preexec_fn=child_setup)
        def sample():
            try:
                while not stop.is_set():
                    state = snapshot(child.pid)
                    for key in PEAK_METRICS:
                        maximum[key] = max(maximum[key], state[key])
                    stop.wait(0.05)
            except (FileNotFoundError, ProcessLookupError):
                if not stop.is_set():
                    error.append("process disappeared before sampling completed")
            except Exception:
                error.append("resource sampling failed")
        sampler = threading.Thread(target=sample)
        sampler.start()
        stage = "ready"
        try:
            while True:
                require(child.poll() is None, "server exited before ready")
                try:
                    with urllib.request.urlopen(BASE + "/ready", timeout=min(remaining(deadline), 1)) as r:
                        if r.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.02)
            ready_s = time.monotonic() - started
            check_affinity(child.pid, cpu)
            stage = "first"
            first_started = time.monotonic()
            first = request(*inputs[0], remaining(deadline))
            first_s = time.monotonic() - first_started
            require(first == EXPECTED[0], "first response differs from local proof")
            cold_s = time.monotonic() - started
            begin_cpu = snapshot(child.pid)["cpu_s"]
            begin_steady = time.monotonic()
            stage = "steady"
            outputs = []
            for (data, samples), expected in zip(inputs, EXPECTED, strict=True):
                output = request(data, samples, remaining(deadline))
                require(output == expected, "steady response differs from local proof")
                outputs.append(output)
            steady_elapsed = time.monotonic() - begin_steady
            end_state = snapshot(child.pid)
            check_affinity(child.pid, cpu)
            require(tuple(outputs) == EXPECTED, "steady response differs from local proof")
            remaining(deadline)
            require(outputs[0] == first, "first/steady response mismatch")
            # End measured scope before checking public negative requests.
            stop.set()
            sampler.join(timeout=2)
            require(not sampler.is_alive() and not error, "resource sampling incomplete")
            stage = "negative"
            errors = negative_requests(inputs[0][0], lambda: remaining(deadline))
            remaining(deadline)
        except Exception as failure:
            # Snapshot log identity without moving the child's shared fd offset.
            size = os.fstat(log.fileno()).st_size
            hasher = hashlib.sha256()
            for offset in range(0, size, 1024 * 1024):
                hasher.update(os.pread(log.fileno(), min(1024 * 1024, size - offset), offset))
            print(json.dumps({"executor": executor, "failure_stage": stage,
                              "error_type": type(failure).__name__,
                              "exit_code": child.poll(),
                              "log_bytes": size, "log_sha256": hasher.hexdigest()}),
                  flush=True)
            raise
        finally:
            stop.set()
            sampler.join(timeout=2)
            try:
                child.send_signal(signal.SIGTERM)
                exit_code = child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise ValueError("server shutdown timeout") from None
            require(not sampler.is_alive() and not error, "resource sampling incomplete")
            require(exit_code == 0, "server shutdown failed")
        for key in PEAK_METRICS:
            maximum[key] = max(maximum[key], end_state[key])
        return {
            "executor": executor, "outputs": outputs, "errors": errors,
            "ready_s": ready_s, "first_s": first_s,
            "cold_s": cold_s, "steady_cpu_s": end_state["cpu_s"] - begin_cpu,
            "steady_rtf": steady_elapsed / (sum(samples for _, samples in inputs) / 16000),
            **maximum,
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["extract", "run"])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.directory)
        return
    allowed = sorted(os.sched_getaffinity(0))
    require(len(allowed) == 2, "expected two admitted CPUs")
    cpu, controller = allowed
    os.sched_setaffinity(0, {controller})
    cgroup = Path("/sys/fs/cgroup")
    require(int((cgroup / "memory.max").read_text()) == LIMIT, "wrong memory cap")
    require(int((cgroup / "memory.swap.max").read_text()) == 0, "wrong swap cap")
    inputs = []
    for config, row, _, samples, sha, _ in CASES:
        data = (args.directory / f"{identity(config, row)}.wav").read_bytes()
        require(digest(data) == sha, "input changed")
        inputs.append((data, samples))
    binary = Path("/usr/local/bin/gigastt")
    pack = args.directory / "ctc/file"
    runtime = args.directory / "runtime"
    print(json.dumps({"cpu": cpu, "controller": controller,
                      "binary_sha256": digest(binary.read_bytes()), "sample_interval_ms": 50}), flush=True)
    rows = []
    for executor in ORDER:
        # Warm exact graph/runtime file pages identically before every arm.
        for root in (pack, runtime):
            for file in sorted(root.rglob("*")):
                if file.is_file():
                    with file.open("rb") as stream:
                        while stream.read(1024 * 1024):
                            pass
        row = arm(executor, binary, pack, runtime, inputs, cpu)
        rows.append(row)
        print(json.dumps(row), flush=True)
    events = dict(line.split() for line in (cgroup / "memory.events").read_text().splitlines())
    print(json.dumps({"cgroup_memory_peak_bytes": int((cgroup / "memory.peak").read_text()),
                      "cgroup_memory_events": events}), flush=True)
    require(all(int(events[key]) == 0 for key in ("max", "oom", "oom_kill")), "memory cap event")
    result = compare(rows)
    print(json.dumps(result), flush=True)
    require(result["status"] == "GO", "qualification did not pass")


if __name__ == "__main__":
    main()
