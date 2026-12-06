#!/usr/bin/env python3
"""Offline paired load/fault qualification of actual gigastt HTTP binaries.

Only creates loopback servers owned by this process. Media/caches/logs stay in
the explicitly selected output directory; responses retain hashes, never text.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time

from historical_io import digest, normalized, percentile, request, rss
from qualification_contract import close


def post(port, payload, timeout=90):
    start = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request("POST", "/v1/transcribe", payload,
                     {"Content-Type": "application/octet-stream"})
        response = conn.getresponse()
        body = json.loads(response.read())
        text = normalized(body.get("text", ""))
        return {"status": response.status, "code": body.get("code"),
                "retry_after": response.getheader("Retry-After"),
                "retry_after_ms": body.get("retry_after_ms"),
                "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "word_count": len(text.split()), "duration": body.get("duration"),
                "wall_ms": (time.monotonic() - start) * 1000}
    except (OSError, ValueError, http.client.HTTPException) as error:
        return {"status": None, "error": type(error).__name__,
                "wall_ms": (time.monotonic() - start) * 1000}
    finally:
        conn.close()


def memory_kib(memory, key="VmRSS"):
    return int(memory[key].split()[0])


def matches(response, expected):
    return (response["status"] == 200 and response.get("word_count", 0) > 0
            and response.get("text_sha256") == expected["text_sha256"]
            and close(response.get("duration"), expected["duration"]))


def upload_busy(response):
    try:
        delay = float(response["retry_after"])
        return (response["status"] == 503 and response.get("code") == "upload_busy"
                and math.isfinite(delay) and 0 < delay <= 60
                and abs(response["retry_after_ms"] - delay * 1000) <= 1)
    except (KeyError, TypeError, ValueError):
        return False


class Server:
    def __init__(self, name, binary, args, profile):
        self.out = args.out.resolve() / f"{profile}-{name}"
        self.out.mkdir(parents=True, exist_ok=True)
        ports = []
        for _ in range(2):
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                ports.append(sock.getsockname()[1])
        if ports[0] == ports[1]:
            raise RuntimeError("port collision; rerun")
        self.port, self.metrics_port = ports
        self.pool = 2 if profile == "load" else 1
        self.admission = args.upload_admission
        cmd = [str(binary.resolve()), "serve", "--offline", "--host", "127.0.0.1",
               "--port", str(self.port), "--model-dir", str(args.model_dir.resolve()),
               "--model-variant", "rnnt", "--pool-size", str(self.pool),
               "--encoder-intra-threads", "2" if profile in {"load", "canary"} else "1",
               "--punctuation", "off", "--itn", "off", "--execution-provider", "cpu",
               "--metrics", "--metrics-listen", f"127.0.0.1:{self.metrics_port}",
               "--shutdown-drain-secs", "1", "--pool-checkout-timeout-secs",
               "30" if profile == "load" and not self.admission else "1", "--inference-timeout-secs",
               "1" if profile == "watchdog" else "600"]
        if self.admission and profile == "queue-cancel":
            cmd.append("--enable-jobs")
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIGASTT_")}
        env.update(GIGASTT_OFFLINE="1",
                   GIGASTT_OPTIMIZED_CACHE_DIR=str(self.out / "cache"), RAYON_NUM_THREADS="2")
        self.log = (self.out / "server.log").open("w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT,
                                     env=env, start_new_session=True)
        self.record = {"command": cmd, "binary_sha256": digest(binary),
                       "memory_samples": [], "profile": profile}
        self.stop_event = threading.Event()
        self.sampler = threading.Thread(target=self.sample, daemon=True)
        self.sampler.start()

    def sample(self):
        while not self.stop_event.is_set():
            memory = rss(self.proc.pid)
            if "VmRSS" in memory:
                self.record["memory_samples"].append(
                    {"monotonic": time.monotonic(), **memory})
            self.stop_event.wait(0.05)

    def health(self):
        status, body, _ = request(f"http://127.0.0.1:{self.port}/health", timeout=2)
        if status != 200:
            raise RuntimeError(f"health returned {status}")
        status, ready, _ = request(f"http://127.0.0.1:{self.port}/ready", timeout=2)
        if status not in (200, 503):
            raise RuntimeError(f"readiness returned {status}")
        body.update(readiness=ready.get("status"), pool_available=ready.get("pool_available"),
                    pool_total=ready.get("pool_total"), reason=ready.get("reason"))
        return body

    def wait(self, predicate, seconds=30):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited {self.proc.returncode}")
            try:
                value = self.health()
                if predicate(value):
                    return value
            except (OSError, ConnectionError):
                pass
            time.sleep(0.02)
        raise TimeoutError("health/pool condition did not recover")

    def ready(self):
        return self.wait(lambda h: h.get("model") not in (None, "loading")
                         and h.get("pool_available") == self.pool, 180)

    def recovered(self):
        start = time.monotonic()
        health = self.wait(lambda h: h.get("model") not in (None, "loading")
                           and h.get("pool_available") == self.pool, 30)
        return {"wall_ms": (time.monotonic() - start) * 1000, "health": health}

    def metrics(self, label):
        conn = http.client.HTTPConnection("127.0.0.1", self.metrics_port, timeout=5)
        try:
            conn.request("GET", "/metrics")
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"metrics returned {response.status}")
            text = response.read().decode()
            (self.out / f"{label}.prom").write_text(text)
            return text
        finally:
            conn.close()

    def close(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.stop_event.set()
        self.sampler.join(timeout=2)
        self.log.close()
        self.record["exit_code"] = self.proc.returncode
        self.record["clean_shutdown"] = self.proc.returncode == 0


def burst(server, cases, expected, concurrency):
    start = time.monotonic()
    def one(case):
        started = time.monotonic()
        payload = Path(case["path"]).read_bytes()
        attempts = []
        while True:
            response = post(server.port, payload)
            attempts.append(response)
            if not (server.admission and concurrency > server.pool and upload_busy(response)):
                break
            delay = float(response["retry_after"])
            if time.monotonic() + delay - started > 60:
                break
            time.sleep(delay)
        row = {"id": case["id"], "response": response,
               "pass": matches(response, expected[case["id"]])}
        if server.admission:
            row.update(attempts=attempts, client_wall_ms=(time.monotonic() - started) * 1000)
        return row
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        rows = list(executor.map(one, cases))
    values = [row["response"]["wall_ms"] for row in rows]
    result = {"concurrency": concurrency, "rows": rows, "pass": all(r["pass"] for r in rows),
            "elapsed_ms": (time.monotonic() - start) * 1000,
            "p95_ms": percentile(values, .95), "p99_ms": percentile(values, .99),
            "recovery": server.recovered(), "memory_after": rss(server.proc.pid)}
    if server.admission:
        client = [r["client_wall_ms"] for r in rows]
        result.update(client_p95_ms=percentile(client, .95), client_p99_ms=percentile(client, .99),
                      upload_busy_retries=sum(len(r["attempts"]) - 1 for r in rows))
    return result


def disconnect(server, payload, mode):
    conn = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    try:
        conn.request("POST", "/v1/transcribe", payload,
                     {"Content-Type": "application/octet-stream"})
        busy = server.wait(lambda h: h.get("pool_available") == 0, 5)
        observed = "disconnect"
        if mode == "read-timeout":
            conn.sock.settimeout(.001)
            try:
                response = conn.getresponse()
                observed = f"unexpected-response-{response.status}"
            except TimeoutError:
                observed = "TimeoutError"
        conn.sock.shutdown(socket.SHUT_RDWR)
    finally:
        conn.close()
    return {"mode": mode, "busy_health": busy, "observed": observed,
            "recovery": server.recovered()}


def faults(server, short, long, expected, watchdog):
    rows = {}
    server.record["faults"] = rows
    if watchdog:
        rows["timeout"] = post(server.port, long)
        rows["recovery"] = server.recovered()
        rows["pass"] = (rows["timeout"]["status"] == 504
                        and rows["timeout"].get("code") == "inference_timeout")
    else:
        with ThreadPoolExecutor(max_workers=9) as executor:
            held = executor.submit(post, server.port, long)
            rows["busy_health"] = server.wait(lambda h: h.get("pool_available") == 0, 5)
            responses = list(executor.map(lambda _: post(server.port, short), range(8)))
            rows["admission_rejections" if server.admission else "queue_timeouts"] = responses
            rows["held_response"] = held.result(timeout=90)
        rows["queue_recovery"] = server.recovered()
        admission_pass = True
        if server.admission:
            admission_pass = all(upload_busy(r) for r in responses)
            # A job releases its upload permit after store insertion but keeps
            # the sole inference slot. REST can now exercise real pool waiting,
            # independently from the pre-body upload admission rejection.
            url = f"http://127.0.0.1:{server.port}/v1/jobs"
            status, body, _ = request(url, long)
            if status != 202 or not isinstance(body.get("job_id"), str):
                raise RuntimeError(f"job submission returned {status}")
            job_url = url + "/" + body["job_id"]
            server.wait(lambda h: h.get("pool_available") == 0, 5)
            responses = [post(server.port, short) for _ in range(8)]
            rows["queue_timeouts"] = responses
            deadline = time.monotonic() + 90
            while time.monotonic() < deadline:
                status, body, _ = request(job_url, timeout=5)
                if status != 200 or body.get("status") in ("failed", "cancelled"):
                    raise RuntimeError(f"holding job failed: HTTP {status}, state {body.get('status')}")
                if body.get("status") == "done":
                    break
                time.sleep(.05)
            else:
                raise TimeoutError("holding job did not finish")
            status, body, _ = request(job_url + "/result", timeout=5)
            text_sha = hashlib.sha256(normalized(body.get("text", "")).encode()).hexdigest()
            rows["holding_job"] = {"status": status, "text_sha256": text_sha,
                                   "duration": body.get("duration")}
            admission_pass &= (status == 200 and text_sha == rows["held_response"]["text_sha256"]
                               and body.get("duration") == rows["held_response"].get("duration"))
            rows["job_recovery"] = server.recovered()
        rows["cancellations"] = []
        for _ in range(3):
            for mode in ["disconnect", "read-timeout"]:
                row = disconnect(server, long, mode)
                row["probe"] = post(server.port, short)
                row["pass"] = (matches(row["probe"], expected)
                               and row["recovery"]["wall_ms"] <= 30000
                               and row["observed"] == ("TimeoutError" if mode == "read-timeout"
                                                       else "disconnect"))
                rows["cancellations"].append(row)
        rows["pass"] = (admission_pass and all(r["status"] == 503 and r.get("code") == "timeout"
                            and r.get("retry_after") is not None for r in responses)
                        and rows["held_response"]["status"] == 200
                        and all(r["pass"] for r in rows["cancellations"]))
    rows["probes"] = [post(server.port, short) for _ in range(10)]
    rows["pass"] &= all(matches(r, expected) for r in rows["probes"])
    rows["final_health"] = server.ready()
    metrics = server.metrics("final")
    counter = "gigastt_inference_timeouts_total" if watchdog else "gigastt_pool_timeouts_total"
    rows["timeout_counter"] = sum(float(line.split()[-1]) for line in metrics.splitlines()
                                  if line.startswith(counter + " "))
    rows["pass"] &= rows["timeout_counter"] >= (1 if watchdog else 8)
    return rows
