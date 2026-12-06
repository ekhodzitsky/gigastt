"""Model-free checks for hosted preparation and publication boundaries."""
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

import attest
import prepare_fixtures as fixtures
import qualification_contract as qc
import summarize

HERE = Path(__file__).resolve().parent


class HostedTests(unittest.TestCase):
    def test_source_pins_and_fixture_identity(self):
        for name in attest.REVISIONS:
            self.assertEqual(attest.REVISIONS[name], qc.SOURCE_IDENTITIES[name]["source_commit"])
            self.assertEqual(attest.TREES[name], qc.SOURCE_IDENTITIES[name]["source_tree"])
            self.assertEqual(attest.LOCKS[name], qc.SOURCE_IDENTITIES[name]["cargo_lock_sha256"])
        self.assertEqual(attest.ORT_SHA, qc.ORT_SHA)
        for key, other in ((fixtures.MANIFEST_SHA, qc.FIXTURE_SHA), (fixtures.LONG_M4A_SHA, qc.LONG_SHA),
                           (fixtures.FFMPEG_SHA, qc.FFMPEG_SHA), (fixtures.FFPROBE_SHA, qc.FFPROBE_SHA)):
            self.assertEqual(key, other)
        self.assertEqual(fixtures.digest(fixtures.PIN_FILE), qc.FIXTURE_SHA)
        rows = json.loads(fixtures.PIN_FILE.read_text())
        self.assertEqual(tuple(r["id"] for r in rows), qc.CASE_IDS)
        self.assertTrue(all(re.fullmatch("[0-9a-f]{64}", r["sha256"]) for r in rows))

    def test_shell_tool_revision_pins(self):
        shell=(HERE/"prepare.sh").read_text()
        for name, value in (("BASE", attest.REVISIONS["baseline"]), ("CANDIDATE", attest.REVISIONS["candidate"])):
            self.assertEqual(re.search(r"^"+name+r"=([0-9a-f]+)$", shell, re.M).group(1), value)
        for label, value in (("ffmpeg", fixtures.FFMPEG_SHA), ("ffprobe", fixtures.FFPROBE_SHA)):
            self.assertRegex(shell, re.escape(value)+r' "\$OUT/tools/'+label+r'"')
        self.assertTrue(all(len(x)==64 for x in re.findall(r":([0-9a-f]{40,})", (HERE/"build_fdk.sh").read_text())))

    def test_export_does_not_publish_raw_result_fields(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"raw/canary").mkdir(parents=True)
            (root/"evidence").mkdir()
            raw={"stage":"canary","correctness":False,"failure":"SECRET/path", "identity":{"text":"SECRET"}}
            (root/"raw/summary.json").write_text(json.dumps(raw))
            raw={"cases":[{"id":"golos_00-wav","text":"SECRET", "quality":{"pass":False,"errors":["SECRET"]}},
                          {"id":"SECRET","quality":{"pass":False}}],
                 "instances":{},"gates":{"quality":False}}
            (root/"raw/canary/result.json").write_text(json.dumps(raw))
            summarize.export(root, 1)
            value=(root/"evidence/http-qualification.json").read_text()
            self.assertNotIn("SECRET",value)
            self.assertEqual(json.loads(value)["canary"]["failed_ids"],["golos_00-wav"])
            self.assertFalse(json.loads(value)["qualified"])

    def test_load_aggregate_fields_are_reconcileable(self):
        response={"status":200,"word_count":2,"text_sha256":"PRIVATE","duration":4.0}
        expected={"text_sha256":"PRIVATE","duration":4.0}
        retry={"status":503,"code":"upload_busy","retry_after":"1","retry_after_ms":1000}
        queue={"status":503,"code":"timeout","retry_after":"1"}
        fault={"pass":True,"timeout_counter":8,"probes":[response]*10,
               "admission_rejections":[retry]*8,"queue_timeouts":[queue]*8,
               "held_response":response,"holding_job":response,
               "cancellations":[{"mode":mode,"observed":"disconnect" if mode=="disconnect" else "TimeoutError",
                                  "probe":response,"recovery":{"wall_ms":25}}
                                 for mode in ("disconnect","read-timeout") for _ in range(3)]}
        result=summarize.fault_summary(fault,expected)
        self.assertEqual(result["valid_admission_rejections"],8)
        self.assertEqual(result["valid_queue_timeouts"],8)
        self.assertEqual(result["valid_cancel_count"],6)
        self.assertEqual(result["matching_post_fault_probes"],10)
        self.assertTrue(result["job_equals_held"])
        self.assertNotIn("PRIVATE",json.dumps(result))
        watchdog={"pass":True,"timeout_counter":1,"probes":[response]*10,
                  "timeout":{"status":504,"code":"inference_timeout"}}
        result=summarize.fault_summary(watchdog,expected)
        self.assertEqual(result["watchdog_status"],504)
        self.assertTrue(result["watchdog_timeout_code_valid"])
        self.assertEqual(result["matching_post_fault_probes"],10)
        wave={"concurrency":8,"rows":[{"pass":True}]*32,"upload_busy_retries":1,
              "p95_ms":10,"p99_ms":12,"client_p95_ms":20,"client_p99_ms":25,
              "memory_after":{"VmRSS":"1024 kB"}}
        raw={"instances":{"load-baseline":{"bursts":[wave]*7,"peak_rss_kib":2048},
                          "load-candidate":{"bursts":[wave]*7,"peak_rss_kib":2048}}}
        result=summarize.load_summary(raw,{})
        self.assertEqual(result["response_pass_count"],{"baseline":224,"candidate":224})
        self.assertEqual(result["steady_growth_kib"],{"baseline":0,"candidate":0})
        self.assertEqual(result["wave_ratios"][0]["p99_ms"],1)
        self.assertEqual(result["waves"]["baseline"][0]["p99_ms"],12)

    def test_full_gate_and_schedule_shape(self):
        self.assertEqual(len(summarize.LOAD_GATES), 12)
        self.assertEqual(qc.SCHEDULE, (1,2,4,8,8,8,8))
        self.assertEqual(len(qc.CASE_IDS)*len(qc.SCHEDULE),224)
        self.assertEqual(qc.THRESHOLDS["latency_ratio"],1.5)


if __name__ == "__main__":
    unittest.main()
