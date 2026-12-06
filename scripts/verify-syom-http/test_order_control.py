"""Model-free same-byte A/A diagnostic instrumentation contracts."""
from pathlib import Path
import itertools
import json
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import order_control as control
import qualification_contract as qc
import load_engine as le
import qualify as q

HERE=Path(__file__).resolve().parent


class OrderControlTests(unittest.TestCase):
    def test_original_modules_are_unchanged(self):
        pins={
            "qualification_contract.py":"74d4c1410d3a1fbfa1097aff3a42377d941620e26e26e85b814e4437c8b4c847",
            "load_engine.py":"2964f3dcd8653da0e060cfbe917457f2cd3abf73fed314d3624ef818e515860b",
            "qualify.py":"b90e8f1409b671d9cd8df92d0986d870f5bfa675804432ef5fd384d7c049b3cb",
            "summarize.py":"e7525cb13d96c8bb1b2959750b3baf85b368f1440f7bb946260ae44cd80e5c18",
            "prepare_fixtures.py":"84b5861e7084a1b0eeeb128e10cf936f1ea71e273cfe4316983d91c14da30ecc",
            "build_fdk.sh":"a7ea70477e6f52278496f5a90888bade6d5b020638a7a878defa0a361b88a5e9",
            "fixture-pins.json":qc.FIXTURE_SHA,
        }
        for file,sha in pins.items():
            self.assertEqual(q.digest(HERE/file),sha)
        self.assertEqual(qc.SCHEDULE,(1,2,4,8,8,8,8))
        self.assertEqual(len(qc.CASE_IDS)*len(qc.SCHEDULE),224)
        self.assertEqual(qc.THRESHOLDS["latency_ratio"],1.5)
        self.assertEqual(len(control.summarize.LOAD_GATES),12)

    def test_one_build_same_prior_paths_and_attempt_guard(self):
        prepare=(HERE/"prepare_order.sh").read_text()
        run=(HERE/"run_order.sh").read_text()
        self.assertEqual(prepare.count("cargo build --locked --release"),1)
        self.assertNotIn("candidate-target",prepare)
        self.assertNotIn("--features extended-aac",prepare)
        self.assertIn("exact_baseline_build(root)",prepare)
        self.assertIn(qc.BASE_COMMIT,prepare)
        for source in (prepare,run):
            self.assertIn('OUT=${RUNNER_TEMP:?}/syom-http-qualification',source)
            self.assertIn('GITHUB_RUN_ATTEMPT:-} == 1',source)

    def test_exact_prior_binary_identity_required(self):
        receipt={"binary_sha256":control.PRIOR_BINARY_SHA,"rustc":qc.RUSTC,
                 "ort_archive_sha256":qc.ORT_SHA}
        with patch.object(control.attest,"attest",return_value=(receipt,Path("ort"))):
            self.assertEqual(control.exact_baseline_build(Path("."))[0],receipt)
        with patch.object(control.attest,"attest",return_value=({**receipt,"binary_sha256":"0"*64},Path("ort"))):
            with self.assertRaisesRegex(ValueError,"byte-identical"):
                control.exact_baseline_build(Path("."))

    def test_pair_quality_retains_native_baseline_bound(self):
        case={"kind":"adts","baseline_native_he_geometry":{"output_samples":66217}}
        oracle={"frames":66219,"coded_frames":66219}
        a={"status":200,"text":"Known baseline words","duration":66217/16000}
        self.assertTrue(control.same_baseline_pair(case,a,a,oracle))
        self.assertFalse(control.same_baseline_pair(case,a,{**a,"duration":66219/16000},oracle))
        self.assertFalse(control.same_baseline_pair(case,a,{**a,"text":"Other words"},oracle))
        self.assertFalse(control.same_baseline_pair(case,a,{**a,"status":503},oracle))
        m4a={"kind":"m4a"}
        a={**a,"duration":1024/16000}
        self.assertTrue(control.same_baseline_pair(m4a,a,a,{"frames":1000,"coded_frames":1024}))

    def test_queue_observer_no_extra_calls_and_private_fields(self):
        post=Mock(side_effect=[{"status":503,"code":"timeout","retry_after":"1","wall_ms":1001,
                                "text_sha256":"SECRET"}]*7+[{"status":200,"code":None,"wall_ms":100}])
        request=Mock(side_effect=[(202,{"job_id":"PRIVATE"},1),(200,{"status":"done"},1)])
        wait=Mock(side_effect=[{"pool_available":0},{"pool_available":1}])
        server=SimpleNamespace(pool=1,wait=wait)
        clock=itertools.count().__next__
        with patch.object(le,"post",post),patch.object(le,"request",request):
            with control.observe_fault(server,clock) as observed:
                le.request("http://127.0.0.1/v1/jobs",b"PRIVATE")
                server.wait(lambda _:True,5)
                responses=[le.post(1,b"PRIVATE") for _ in range(8)]
                le.request("http://127.0.0.1/v1/jobs/PRIVATE",timeout=5)
                server.wait(lambda _:True,30)
            self.assertIs(le.post,post)
            self.assertIs(le.request,request)
        self.assertIs(server.wait,wait)
        self.assertEqual(post.call_count,8)
        self.assertEqual(request.call_count,2)
        self.assertEqual(wait.call_count,2)
        self.assertEqual([r["status"] for r in observed["queue_requests"]],[503]*7+[200])
        self.assertEqual([r["code"] for r in observed["queue_requests"]],["timeout"]*7+[None])
        self.assertFalse(observed["precise_slot_release_observed"])
        self.assertEqual(observed["release_bracket_s"],[observed["first_busy_observation"]["start_s"],observed["first_available_after_done"]["end_s"]])
        self.assertNotIn("PRIVATE",json.dumps(observed))
        self.assertNotIn("SECRET",json.dumps(observed))
        self.assertEqual(len(responses),8)

    def test_queue_observer_restores_after_exception(self):
        server=SimpleNamespace(pool=1,wait=Mock())
        original_post,original_request,original_wait=le.post,le.request,server.wait
        with self.assertRaisesRegex(RuntimeError,"sentinel"):
            with control.observe_fault(server,lambda:1):
                raise RuntimeError("sentinel")
        self.assertIs(le.post,original_post)
        self.assertIs(le.request,original_request)
        self.assertIs(server.wait,original_wait)

    def test_response_sanitization_and_counter_deltas(self):
        row={"status":503,"code":"SECRET","error":"PRIVATE/path","retry_after":"1","wall_ms":1.1,
             "body":"SECRET","text":"SECRET"}
        value=control.safe_response(row)
        self.assertEqual(value["code"],"unknown")
        self.assertEqual(value["client_error"],"unknown")
        self.assertNotIn("SECRET",json.dumps(value))
        self.assertNotIn("PRIVATE",json.dumps(value))
        self.assertEqual(control.counter_delta({"a":1},{"a":2}),{"a":1})
        self.assertIsNone(control.counter_delta({"a":2},{"a":1}))
        self.assertIsNone(control.counter_delta(None,{"a":1}))
        before={"cpu":{0:[0]*8},"psi_avg10":0}
        after={"cpu":{0:[2,0,0,5,1,0,0,2]},"psi_avg10":0.1}
        self.assertEqual(control.cpu_context(before,after)["logical_cpus"]["0"],
                         {"busy_percent":40,"steal_percent":20})

    def test_existing_stage_log_aggregates_only(self):
        raw=b"private path encoder_inference elapsed_ms=10\nencoder_inference elapsed_ms=20\n\x1b[32mgreedy_decode\x1b[0m elapsed_ms=2\n"
        result=control.stage_summary(raw)
        self.assertEqual(result["encoder_inference"],{"count":2,"p95_ms":20,"p99_ms":20})
        self.assertEqual(result["greedy_decode"]["count"],1)
        self.assertNotIn("private",json.dumps(result))
        self.assertEqual(control.stage_summary(b"no valid log")["encoder_inference"]["count"],0)

    def test_order_diagnostic_reproduction(self):
        ratios=[]
        for i in range(7):
            values=1.6 if i%2==0 else 1/1.6
            ratios.append({k:values for k in ("p95_ms","p99_ms","client_p95_ms","client_p99_ms")})
        result=control.reproduction({"wave_ratios":ratios})
        self.assertTrue(result["reproduced_all_seven_both_service_percentiles"])
        self.assertTrue(result["any_service_ratio_at_least_original_limit"])
        self.assertEqual(result["second_first"]["p95_ms"]["median"],1.6)
        ratios[2]["p99_ms"]=1
        self.assertFalse(control.reproduction({"wave_ratios":ratios})["reproduced_all_seven_both_service_percentiles"])


if __name__=="__main__":
    unittest.main()
