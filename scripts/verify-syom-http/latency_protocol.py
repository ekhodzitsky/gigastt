#!/usr/bin/env python3
"""Fixed prospective paired HTTP latency qualification; no product changes.

Source-only module for the separate hosted diagnostic. The historical
qualification and every negative result remain immutable.
"""
from contextlib import contextmanager
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import threading
import time

from historical_io import digest, percentile
from load_engine import Server, burst, matches, memory_kib, post
from qualification_contract import CASE_IDS, NAMES, SCHEDULE, THRESHOLDS, finite_number, verify_binding
from qualify import affinity_witness, cpu_snapshot, preflight, require_ready, write_json
from summarize import preflight_summary, read

BLOCKS = 4
WARMUPS = 4
POST_WARM_IDLE_SECS = 1
POSITIVE_DELAY_SECS = 1
POOL_SIZE = 2
MAX_PAYLOAD = 1024 * 1024
METRICS = ("p95_ms", "p99_ms", "client_p95_ms", "client_p99_ms")
SERVICE_LIMIT = THRESHOLDS["latency_ratio"]
CASES_PER_WAVE = len(CASE_IDS) * BLOCKS
TOTAL_MEASURED = 2 * 2 * len(SCHEDULE) * CASES_PER_WAVE + 2 * CASES_PER_WAVE
NONFAULT_GATES = (
    "baseline_responses", "baseline_steady_memory", "candidate_responses",
    "candidate_steady_memory", "latency", "client_latency_with_retries",
    "upload_admission_exercised", "peak_rss",
)
assert CASES_PER_WAVE == 128 and TOTAL_MEASURED == 3840 and SERVICE_LIMIT == 1.5


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def pair_order(wave, block):
    """Counterbalance first-role pattern ABBA / BAAB in each concurrency wave."""
    require(type(wave) is int and 0 <= wave < len(SCHEDULE), "invalid wave")
    require(type(block) is int and 0 <= block < BLOCKS, "invalid block")
    first = (0, 1, 1, 0)[block] ^ (wave % 2)
    return NAMES if first == 0 else tuple(reversed(NAMES))


def wave_summary(blocks, expected, concurrency):
    """Recheck all original per-block operands, then pool the full fixed population."""
    require(len(blocks) == BLOCKS, "wrong block count")
    service, client, block_summaries = [], [], []
    response_count = response_pass_count = retries = 0
    for block in blocks:
        require(block["concurrency"] == concurrency, "wrong concurrency")
        rows = block["rows"]
        require(tuple(row["id"] for row in rows) == CASE_IDS, "missing/reordered case")
        observed = []
        for row in rows:
            response = row["response"]
            verdict = matches(response, expected[row["id"]])
            require(row["pass"] == verdict, "recorded response gate mismatch")
            require(row["attempts"] and row["attempts"][-1] == response,
                    "missing final request attempt")
            observed.append(verdict)
        require(block["pass"] == all(observed), "recorded block gate mismatch")
        service_values = [r["response"]["wall_ms"] for r in rows]
        client_values = [r["client_wall_ms"] for r in rows]
        require(all(finite_number(v) and v > 0 for v in service_values + client_values),
                "non-positive/non-finite timing")
        for q, key in ((.95, "p95_ms"), (.99, "p99_ms")):
            require(block[key] == percentile(service_values, q)
                    and block["client_" + key] == percentile(client_values, q),
                    "block percentile mismatch")
        block_retries = sum(len(r["attempts"]) - 1 for r in rows)
        require(block["upload_busy_retries"] == block_retries, "retry count mismatch")
        memory = memory_kib(block["memory_after"])
        require(memory > 0, "missing RSS")
        block_summaries.append({
            **{key: block[key] for key in METRICS},
            "response_count": len(rows), "response_pass_count": sum(observed),
            "retries": block_retries, "steady_rss_kib": memory,
        })
        response_count += len(rows)
        response_pass_count += sum(observed)
        retries += block_retries
        service.extend(service_values)
        client.extend(client_values)
    require(response_count == CASES_PER_WAVE, "wrong pooled population")
    # Same percentile definition as the historical gate; the new prospective
    # population is 128, so p99 is no longer the maximum of 32 observations.
    values = {"p95_ms": percentile(service, .95), "p99_ms": percentile(service, .99),
              "client_p95_ms": percentile(client, .95), "client_p99_ms": percentile(client, .99)}
    ranks = {}
    for key, value in values.items():
        samples = client if key.startswith("client_") else service
        q = .95 if "p95" in key else .99
        rank = min(len(samples) - 1, int((len(samples)-1)*q + .999999))
        ranks[key] = {"n": len(samples), "zero_based_rank": rank,
                      "below": sum(v < value for v in samples),
                      "equal": sum(v == value for v in samples)}
        require(ranks[key]["below"] <= rank < ranks[key]["below"] + ranks[key]["equal"],
                "rank witness mismatch")
    return {**values, "rank_witness": ranks, "concurrency": concurrency,
            "response_count": response_count, "response_pass_count": response_pass_count,
            "retries": retries, "blocks": block_summaries}


def summarize_waves(records, expected, schedule):
    """Sanitized exact gate operands; no raw rows, paths, transcripts or logs."""
    require(set(records) == set(NAMES) and set(expected) == set(NAMES), "roles mismatch")
    require(all(set(expected[n]) == set(CASE_IDS) for n in NAMES), "reference mismatch")
    waves, peak, clean = {}, {}, {}
    gates = {}
    for name in NAMES:
        record = records[name]
        require(len(record["waves"]) == len(schedule), "wave count mismatch")
        waves[name] = [
            wave_summary(blocks, expected[name], concurrency)
            for blocks, concurrency in zip(record["waves"], schedule)
        ]
        peak[name] = record["peak_rss_kib"]
        require(type(peak[name]) is int and peak[name] > 0, "invalid peak RSS")
        clean[name] = record["clean_shutdown"] is True
        count = sum(w["response_count"] for w in waves[name])
        passed = sum(w["response_pass_count"] for w in waves[name])
        gates[name + "_responses"] = count == len(schedule) * CASES_PER_WAVE == passed
    ratios = []
    for i, (base, candidate) in enumerate(zip(waves[NAMES[0]], waves[NAMES[1]])):
        row = {key: candidate[key] / base[key] for key in METRICS}
        row.update(wave=i+1, concurrency=schedule[i],
                   legacy_block_ratios=[{key: b[key] / a[key] for key in METRICS}
                                        for a, b in zip(base["blocks"], candidate["blocks"])])
        ratios.append(row)
    gates["latency"] = all(b[key] <= a[key]*SERVICE_LIMIT
                           for a,b in zip(waves["baseline"], waves["candidate"])
                           for key in ("p95_ms", "p99_ms"))
    gates["client_latency_with_retries"] = all(
        b[key] <= a[key]*SERVICE_LIMIT for a,b in zip(waves["baseline"], waves["candidate"])
        for key in ("client_p95_ms", "client_p99_ms"))
    gates["peak_rss"] = peak["candidate"] <= peak["baseline"] * THRESHOLDS["peak_rss_ratio"] + THRESHOLDS["rss_slack_mib"] * 1024
    steady = {}
    if schedule == SCHEDULE:
        for name in NAMES:
            # Include every c=8 block, not just the last block of each wave.
            observed = [block["steady_rss_kib"] for w in waves[name][3:] for block in w["blocks"]]
            require(len(observed) == 16, "steady RSS population mismatch")
            steady[name] = max(observed) - observed[0]
            gates[name + "_steady_memory"] = steady[name] <= THRESHOLDS["steady_growth_mib"] * 1024
        gates["upload_admission_exercised"] = all(sum(w["retries"] for w in waves[n]) > 0 for n in NAMES)
        require(set(gates) == set(NONFAULT_GATES), "unexpected nonfault gate set")
    return {"gates": gates, "waves": waves, "wave_ratios": ratios,
            "peak_rss_kib": peak, "steady_growth_kib": steady, "clean_shutdown": clean}


def aa_pass(report):
    require(len(report["wave_ratios"]) == len(SCHEDULE), "incomplete A/A")
    both_directions = all(
        b[key] <= a[key]*SERVICE_LIMIT and a[key] <= b[key]*SERVICE_LIMIT
        for a,b in zip(report["waves"]["baseline"], report["waves"]["candidate"])
        for key in METRICS)
    # All existing response/admission/steady-memory/peak checks remain active.
    # Also require peak memory to satisfy the same numeric bound in reverse.
    peak = report["peak_rss_kib"]
    reverse_memory = peak["baseline"] <= peak["candidate"] * THRESHOLDS["peak_rss_ratio"] + THRESHOLDS["rss_slack_mib"] * 1024
    return (both_directions and reverse_memory and all(report["gates"].values())
            and all(report["clean_shutdown"].values()))


def positive_pass(report):
    require(len(report["wave_ratios"]) == 1, "incomplete slowdown control")
    delays = report["forwarding_delay"]
    require(set(delays) == set(NAMES), "missing delayed HTTP witnesses")
    require(all(delays[n]["count"] == CASES_PER_WAVE for n in NAMES), "incomplete forwarding control")
    require(delays["baseline"]["configured_secs"] == 0
            and delays["candidate"]["configured_secs"] == POSITIVE_DELAY_SECS
            and delays["candidate"]["minimum_observed_secs"] >= POSITIVE_DELAY_SECS,
            "incorrect live delay stimulus")
    # Demonstrates measurement sensitivity only, not a slower ASR binary.
    base, delayed = (report["waves"][n][0] for n in NAMES)
    return (all(delayed[key] > base[key]*SERVICE_LIMIT for key in METRICS)
            and report["gates"]["latency"] is False
            and report["gates"]["client_latency_with_retries"] is False
            and report["gates"]["peak_rss"]
            and all(report["gates"][n + "_responses"] for n in NAMES)
            and all(report["clean_shutdown"].values()))


class ForwardingServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, target, delay):
        super().__init__(("127.0.0.1", 0), ForwardingHandler)
        self.target = target
        self.delay = delay
        self.observed_delays = []
        self.observation_lock = threading.Lock()

    def witness(self):
        with self.observation_lock:
            return {"count": len(self.observed_delays), "configured_secs": self.delay,
                    "minimum_observed_secs": min(self.observed_delays, default=None),
                    "maximum_observed_secs": max(self.observed_delays, default=None)}


class ForwardingHandler(BaseHTTPRequestHandler):
    """Single owned loopback endpoint, bounded sealed short inputs only."""
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        if self.path != "/v1/transcribe":
            self.send_error(404)
            return
        length = self.headers.get("Content-Length")
        if length is None or not length.isdecimal() or not 0 < int(length) <= MAX_PAYLOAD:
            self.send_error(413)
            return
        payload = self.rfile.read(int(length))
        if len(payload) != int(length):
            self.send_error(400)
            return
        conn = http.client.HTTPConnection("127.0.0.1", self.server.target, timeout=90)
        try:
            conn.request("POST", "/v1/transcribe", payload,
                         {"Content-Type": "application/octet-stream"})
            response = conn.getresponse()
            body = response.read(MAX_PAYLOAD + 1)
            if len(body) > MAX_PAYLOAD:
                self.send_error(502)
                return
            status = response.status
            content_type = response.getheader("Content-Type")
            retry_after = response.getheader("Retry-After")
        finally:
            conn.close()
        start = time.monotonic()
        # No artificial timestamps or modification of measurements: the client
        # sees a real delay before the exact same response body is delivered.
        if self.server.delay:
            deadline = start + self.server.delay
            while (remaining := deadline - time.monotonic()) > 0:
                time.sleep(remaining)
        elapsed = time.monotonic() - start
        with self.server.observation_lock:
            self.server.observed_delays.append(elapsed)
        self.send_response(status)
        if content_type is not None:
            self.send_header("Content-Type", content_type)
        if retry_after is not None:
            self.send_header("Retry-After", retry_after)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)


class RoutedServer:
    """Only measured POSTs use forwarding; readiness and RSS stay real."""
    def __init__(self, server, proxy):
        self._server = server
        self.port = proxy.server_address[1]

    def __getattr__(self, name):
        return getattr(self._server, name)


@contextmanager
def forward(server, delay):
    proxy = ForwardingServer(server.port, delay)
    thread = threading.Thread(target=proxy.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
    thread.start()
    try:
        yield proxy
    finally:
        proxy.shutdown()
        proxy.server_close()
        thread.join(timeout=2)
        require(not thread.is_alive(), "forwarding control failed clean shutdown")


def warm(server, payload, expected):
    results = [post(server.port, payload) for _ in range(WARMUPS)]
    require(all(matches(row, expected) for row in results), "warmup response mismatch")
    server.recovered()
    # Equally prewarm each arm immediately before its own measured burst,
    # instead of only warming both before the entire sequential experiment.
    started = time.monotonic()
    time.sleep(POST_WARM_IDLE_SECS)
    return time.monotonic() - started


def run_cohort(args, cases, expected, out, cpus, observe, kind):
    require(kind in ("same_binary", "known_http_delay", "candidate"), "unknown cohort")
    out.mkdir()
    schedule = (1,) if kind == "known_http_delay" else SCHEDULE
    if kind != "candidate":
        expected = {name: expected["baseline"] for name in NAMES}
    binaries = {name: getattr(args, name) if kind == "candidate" else args.baseline for name in NAMES}
    payload = Path(next(c["path"] for c in cases if c["id"] == "golos_00-aac")).read_bytes()
    holder, admission = args.out, args.upload_admission
    args.out, args.upload_admission = out, True
    records, servers, timeline = {}, {}, []
    raw = {"kind": kind, "qualified": False, "stage": "preflight", "records": records, "timeline": timeline}
    start = time.monotonic()
    delay_witness = {}
    report = None
    try:
        preflight(cpus, observe, out, "measurement")
        raw["stage"] = "startup"
        for name in NAMES:
            server = Server(name, binaries[name], args, "load")
            servers[name] = server
            records[name] = server.record
            server.record["waves"] = [[] for _ in schedule]
            affinity_witness(server, cpus)
            require_ready(server)
            server.record["initial_warm_idle_secs"] = warm(server, payload, expected[name]["golos_00-aac"])
        # Keep identical resident servers and cache state across all blocks.
        from contextlib import ExitStack
        with ExitStack() as stack:
            measured = servers.copy()
            proxies = {}
            if kind == "known_http_delay":
                for name in NAMES:
                    delay = POSITIVE_DELAY_SECS if name == "candidate" else 0
                    proxies[name] = stack.enter_context(forward(servers[name], delay))
                    measured[name] = RoutedServer(servers[name], proxies[name])
            raw["stage"] = "measurement"
            for wave, concurrency in enumerate(schedule):
                for block in range(BLOCKS):
                    for position, name in enumerate(pair_order(wave, block), 1):
                        server = servers[name]
                        idle = warm(server, payload, expected[name]["golos_00-aac"])
                        before = cpu_snapshot(observe)
                        begin = time.monotonic()
                        result = burst(measured[name], cases, expected[name], concurrency)
                        end = time.monotonic()
                        after = cpu_snapshot(observe)
                        records[name]["waves"][wave].append(result)
                        timeline.append({"wave": wave+1, "block": block+1, "position": position,
                                         "role": name, "concurrency": concurrency,
                                         "idle_after_warm_secs": idle, "start_s": begin-start,
                                         "end_s": end-start, "cpu_before": before, "cpu_after": after})
            delay_witness = {name: proxy.witness() for name, proxy in proxies.items()}
        raw["stage"] = "shutdown"
        for server in servers.values():
            server.metrics("final")
            require(bool(server.record["memory_samples"]), "missing sampled memory")
            server.record["peak_rss_kib"] = max(memory_kib(m) for m in server.record["memory_samples"])
            server.close()
        raw["stage"] = "summary"
        report = summarize_waves(records, expected, schedule)
        if delay_witness:
            report["forwarding_delay"] = delay_witness
        # Only relative timing/PSI/position are published; raw counters and
        # response observations remain private in the hosted temporary tree.
        report["absolute_order"] = [
            {**{key: row[key] for key in ("wave", "block", "position", "role", "concurrency",
                                         "idle_after_warm_secs", "start_s", "end_s")},
             "psi_before": row["cpu_before"]["psi_avg10"], "psi_after": row["cpu_after"]["psi_avg10"]}
            for row in timeline
        ]
        report["preflight"] = preflight_summary(read(out / "measurement-preflight.json"))
        raw["stage"] = "complete"
        return report
    finally:
        for server in servers.values():
            if "clean_shutdown" not in server.record:
                server.close()
        raw["forwarding_delay"] = delay_witness
        write_json(out / "private-observations.json", raw)
        args.out, args.upload_admission = holder, admission


def run_measurement(args, cases, expected, out, cpus, observe):
    """A/A and live HTTP sensitivity must qualify before any candidate timing.

    Publish only the returned summary plus digest. No claim of complete
    qualification here; the separately validated four fault gates are required.
    """
    require(os.environ.get("GITHUB_ACTIONS") == "true" and os.environ.get("GITHUB_RUN_ATTEMPT") == "1",
            "one standard hosted attempt required")
    require(tuple(c["id"] for c in cases) == CASE_IDS, "incorrect case order")
    out.mkdir()
    binding = verify_binding(args)[0]
    summary = {"scope": "prospective balanced HTTP measurement only",
               "qualified": False, "controls_pass": False, "candidate_measurement_pass": False,
               "candidate_load_gates": {}, "cohorts": {}, "fixed_measured_budget": TOTAL_MEASURED,
               "initial_warmups_per_role_per_cohort": WARMUPS,
               "block_warmups_per_role": WARMUPS, "post_warm_idle_secs": POST_WARM_IDLE_SECS,
               "blocks_per_wave": BLOCKS, "responses_per_role_per_wave": CASES_PER_WAVE,
               "thresholds": dict(THRESHOLDS)}
    try:
        for kind, check in (("same_binary", aa_pass), ("known_http_delay", positive_pass),
                            ("candidate", lambda report: all(report["gates"].values())
                             and all(report["clean_shutdown"].values()))):
            require(verify_binding(args)[0] == binding, "input/build binding changed")
            folder = out / kind
            try:
                report = run_cohort(args, cases, expected, folder, cpus, observe, kind)
            except Exception:
                # Preserve bounded preflight/stage and hash without exposing
                # arbitrary error messages, paths or request data.
                raw_path = folder / "private-observations.json"
                raw = read(raw_path)
                summary["cohorts"][kind] = {
                    "protocol_pass": False, "stage": raw.get("stage", "unknown"),
                    "preflight": preflight_summary(read(folder / "measurement-preflight.json")),
                    "private_observations_sha256": digest(raw_path) if raw_path.is_file() else None,
                }
                raise
            report["private_observations_sha256"] = digest(folder / "private-observations.json")
            summary["cohorts"][kind] = report
            require(verify_binding(args)[0] == binding, "input/build binding changed")
            passed = check(report)
            report["protocol_pass"] = passed
            if kind == "candidate":
                summary["candidate_load_gates"] = report["gates"]
            if not passed:
                return summary
            if kind == "known_http_delay":
                summary["controls_pass"] = True
            if kind == "candidate":
                summary["candidate_measurement_pass"] = True
        return summary
    finally:
        # A partially executed experiment is never a successful qualification.
        write_json(out / "measurement-summary.json", summary)
