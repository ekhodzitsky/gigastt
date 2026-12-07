import copy
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import patch

import latency_protocol as p
from historical_io import percentile
from qualification_contract import CASE_IDS, NAMES, SCHEDULE


def ref():
    return {cid: {"text_sha256": hashlib.sha256(cid.encode()).hexdigest(), "duration": 1.0} for cid in CASE_IDS}


def sample(index, factor=1.0, *, retries=False, memory=100_000):
    rows = []
    expected = ref()
    for i, cid in enumerate(CASE_IDS):
        elapsed = (100 + index*32 + i) * factor
        response = {"status":200, "word_count":1, **expected[cid], "wall_ms":elapsed}
        attempts = [{"status":503,"code":"upload_busy"}] if retries and i==0 else []
        rows.append({"id":cid, "response":response, "pass":True,
                     "attempts":[*attempts,response], "client_wall_ms":elapsed+1})
    service = [r["response"]["wall_ms"] for r in rows]
    client = [r["client_wall_ms"] for r in rows]
    return {"concurrency":8 if retries else 1, "rows":rows, "pass":True,
            "p95_ms":percentile(service,.95), "p99_ms":percentile(service,.99),
            "client_p95_ms":percentile(client,.95), "client_p99_ms":percentile(client,.99),
            "memory_after":{"VmRSS":f"{memory} kB"}, "upload_busy_retries":int(retries)}


def records(factor=1.0, schedule=SCHEDULE):
    result={}
    for role in NAMES:
        waves=[]
        for c in schedule:
            group=[]
            for i in range(4):
                b=sample(i, factor if role=="candidate" else 1.0, retries=c==8)
                b["concurrency"]=c
                group.append(b)
            waves.append(group)
        result[role]={"waves":waves,"peak_rss_kib":100_000,"clean_shutdown":True}
    return result


class MeasurementTests(unittest.TestCase):
    def test_fixed_balanced_schedule_and_population(self):
        order=[p.pair_order(w,b) for w in range(7) for b in range(4)]
        for w in range(7):
            first=[x[0] for x in order[4*w:4*w+4]]
            self.assertEqual(first, ["baseline","candidate","candidate","baseline"] if w%2==0
                             else ["candidate","baseline","baseline","candidate"])
        self.assertEqual(p.TOTAL_MEASURED,3840)
        self.assertEqual(p.CASES_PER_WAVE,128)

    def test_exact_pooled_rank_not_median_of_block_ratios_or_max(self):
        report=p.wave_summary([sample(i) for i in range(4)], ref(), 1)
        self.assertEqual(report["p95_ms"],221)
        self.assertEqual(report["p99_ms"],226)
        self.assertEqual(report["rank_witness"]["p95_ms"],{"n":128,"zero_based_rank":121,"below":121,"equal":1})
        self.assertEqual(report["rank_witness"]["p99_ms"],{"n":128,"zero_based_rank":126,"below":126,"equal":1})
        self.assertEqual(report["blocks"][-1]["p99_ms"],227)
        self.assertEqual(report["response_count"],128)

    def test_missing_reordered_and_mutated_operands_rejected(self):
        blocks=[sample(i) for i in range(4)]
        for mutate in (lambda b:b.pop(), lambda b:b[1]["rows"].reverse(),
                       lambda b:b[0].__setitem__("p99_ms",0),
                       lambda b:b[0].__setitem__("upload_busy_retries",1),
                       lambda b:b[0]["rows"][0].__setitem__("attempts",[]),
                       lambda b:b[0]["rows"][0]["response"].__setitem__("wall_ms",float("nan"))):
            bad=copy.deepcopy(blocks); mutate(bad)
            with self.assertRaises(ValueError):
                p.wave_summary(bad,ref(),1)

    def test_all_eight_nonfault_gates_have_original_names(self):
        report=p.summarize_waves(records(),{n:ref() for n in NAMES},SCHEDULE)
        self.assertEqual(set(report["gates"]),set(p.NONFAULT_GATES))
        self.assertTrue(all(report["gates"].values()))
        self.assertTrue(p.aa_pass(report))
        self.assertTrue(all(w["response_count"]==128 for ws in report["waves"].values() for w in ws))

    def test_a_a_control_both_directions(self):
        # One-sided legacy candidate gate would accept very fast A2. The
        # same-binary control must validate in both directions.
        report=p.summarize_waves(records(.5),{n:ref() for n in NAMES},SCHEDULE)
        self.assertTrue(report["gates"]["latency"])
        self.assertFalse(p.aa_pass(report))
        report=p.summarize_waves(records(1.5001),{n:ref() for n in NAMES},SCHEDULE)
        self.assertFalse(report["gates"]["latency"])
        self.assertFalse(p.aa_pass(report))

    def test_exact_limit_and_steady_memory_all_16_blocks(self):
        result=records(1.5)
        result["candidate"]["waves"][3][1]["memory_after"]["VmRSS"]="165536 kB"
        report=p.summarize_waves(result,{n:ref() for n in NAMES},SCHEDULE)
        self.assertTrue(report["gates"]["latency"])
        self.assertEqual(report["steady_growth_kib"]["candidate"],65536)
        self.assertTrue(report["gates"]["candidate_steady_memory"])
        result["candidate"]["waves"][3][1]["memory_after"]["VmRSS"]="165537 kB"
        report=p.summarize_waves(result,{n:ref() for n in NAMES},SCHEDULE)
        self.assertFalse(report["gates"]["candidate_steady_memory"])

    def test_positive_requires_all_actual_delays_and_metrics(self):
        report=p.summarize_waves(records(2,(1,)),{n:ref() for n in NAMES},(1,))
        report["forwarding_delay"]={"baseline":{"count":128,"configured_secs":0,"minimum_observed_secs":0},
                                    "candidate":{"count":128,"configured_secs":1,"minimum_observed_secs":1.001}}
        self.assertTrue(p.positive_pass(report))
        report["forwarding_delay"]["candidate"]["count"]=127
        with self.assertRaises(ValueError): p.positive_pass(report)
        report["forwarding_delay"]["candidate"]["count"]=128
        report["waves"]["candidate"][0]["client_p99_ms"]=report["waves"]["baseline"][0]["client_p99_ms"]
        self.assertFalse(p.positive_pass(report))

    def test_control_failure_does_not_run_candidate(self):
        # Mock only the outer execution edges; acceptance checks are real.
        controls=p.summarize_waves(records(2),{n:ref() for n in NAMES},SCHEDULE)
        holder=SimpleNamespace()
        cases=[{"id":cid} for cid in CASE_IDS]
        with TemporaryDirectory() as temp:
            out=Path(temp)/"new"
            def fake_cohort(args,cases,expected,folder,cpus,observe,kind):
                folder.mkdir()
                (folder/"private-observations.json").write_text("{}")
                self.assertEqual(kind,"same_binary")
                return controls
            with patch.dict("os.environ",{"GITHUB_ACTIONS":"true","GITHUB_RUN_ATTEMPT":"1"}), \
                 patch.object(p,"verify_binding", return_value=({"identity":"fixed"},[],None)), \
                 patch.object(p,"run_cohort",side_effect=fake_cohort) as mock:
                result=p.run_measurement(holder,cases,{n:ref() for n in NAMES},out,[0,1,2,3],[0,1,2,3])
                self.assertFalse(result["controls_pass"])
                self.assertFalse(result["candidate_measurement_pass"])
                self.assertEqual(mock.call_count,1)
                self.assertIs((out/"measurement-summary.json").is_file(),True)

    def test_positive_failure_stops_before_candidate_and_preserves_report(self):
        aa=p.summarize_waves(records(),{n:ref() for n in NAMES},SCHEDULE)
        positive=p.summarize_waves(records(schedule=(1,)),{n:ref() for n in NAMES},(1,))
        positive["forwarding_delay"]={"baseline":{"count":128,"configured_secs":0,"minimum_observed_secs":0},
                                       "candidate":{"count":128,"configured_secs":1,"minimum_observed_secs":1.001}}
        cases=[{"id":cid} for cid in CASE_IDS]
        with TemporaryDirectory() as temp:
            out=Path(temp)/"new"
            visited=[]
            def fake_cohort(args,cases,expected,folder,cpus,observe,kind):
                folder.mkdir()
                (folder/"private-observations.json").write_text("{}")
                visited.append(kind)
                return {"same_binary":aa,"known_http_delay":positive}[kind]
            with patch.dict("os.environ",{"GITHUB_ACTIONS":"true","GITHUB_RUN_ATTEMPT":"1"}), \
                 patch.object(p,"verify_binding", return_value=({"identity":"fixed"},[],None)), \
                 patch.object(p,"run_cohort",side_effect=fake_cohort):
                result=p.run_measurement(SimpleNamespace(),cases,{n:ref() for n in NAMES},out,[0,1,2,3],[0,1,2,3])
                self.assertEqual(visited,["same_binary","known_http_delay"])
                self.assertFalse(result["controls_pass"])
                self.assertFalse(result["candidate_measurement_pass"])
                self.assertFalse(result["cohorts"]["known_http_delay"]["protocol_pass"])

    def test_completed_negative_candidate_keeps_all_eight_gates(self):
        aa=p.summarize_waves(records(),{n:ref() for n in NAMES},SCHEDULE)
        positive=p.summarize_waves(records(2,(1,)),{n:ref() for n in NAMES},(1,))
        positive["forwarding_delay"]={"baseline":{"count":128,"configured_secs":0,"minimum_observed_secs":0},
                                       "candidate":{"count":128,"configured_secs":1,"minimum_observed_secs":1.001}}
        candidate=p.summarize_waves(records(2),{n:ref() for n in NAMES},SCHEDULE)
        cases=[{"id":cid} for cid in CASE_IDS]
        with TemporaryDirectory() as temp:
            out=Path(temp)/"new"
            visited=[]
            def fake_cohort(args,cases,expected,folder,cpus,observe,kind):
                folder.mkdir()
                (folder/"private-observations.json").write_text("{}")
                visited.append(kind)
                return {"same_binary":aa,"known_http_delay":positive,"candidate":candidate}[kind]
            with patch.dict("os.environ",{"GITHUB_ACTIONS":"true","GITHUB_RUN_ATTEMPT":"1"}), \
                 patch.object(p,"verify_binding", return_value=({"identity":"fixed"},[],None)), \
                 patch.object(p,"run_cohort",side_effect=fake_cohort):
                result=p.run_measurement(SimpleNamespace(),cases,{n:ref() for n in NAMES},out,[0,1,2,3],[0,1,2,3])
                self.assertEqual(visited,["same_binary","known_http_delay","candidate"])
                self.assertTrue(result["controls_pass"])
                self.assertFalse(result["candidate_measurement_pass"])
                self.assertEqual(set(result["candidate_load_gates"]),set(p.NONFAULT_GATES))
                self.assertFalse(result["candidate_load_gates"]["latency"])
                self.assertFalse(result["qualified"])


class StubHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_POST(self):
        payload=self.rfile.read(int(self.headers["Content-Length"]))
        self.server.payloads.append(payload)
        body=b'{"text":"control","duration":1}'
        self.send_response(200)
        self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body)))
        self.send_header("Retry-After","1")
        self.end_headers()
        self.wfile.write(body)


class ForwardingTests(unittest.TestCase):
    def test_actual_loopback_delay_exact_response_not_timestamp_edit(self):
        source=ThreadingHTTPServer(("127.0.0.1",0),StubHandler)
        source.payloads=[]
        thread=threading.Thread(target=source.serve_forever,daemon=True)
        thread.start()
        server=SimpleNamespace(port=source.server_address[1])
        try:
            results=[]
            for delay in (0,1):
                with p.forward(server,delay) as proxy:
                    result=p.post(proxy.server_address[1],b"test-only")
                    results.append(result)
                    self.assertEqual(proxy.witness()["count"],1)
                    self.assertGreaterEqual(proxy.witness()["minimum_observed_secs"],delay)
            self.assertEqual(source.payloads,[b"test-only",b"test-only"])
            common=lambda row:{k:v for k,v in row.items() if k!="wall_ms"}
            self.assertEqual(common(results[0]),common(results[1]))
            self.assertGreaterEqual(results[1]["wall_ms"],1000)
            self.assertEqual(results[1]["status"],200)
            self.assertEqual(results[1]["retry_after"],"1")
        finally:
            source.shutdown()
            source.server_close()
            thread.join(timeout=2)


if __name__=="__main__":
    unittest.main()
