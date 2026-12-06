"""Model-free deterministic verification of new admission and historical gate math."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import qualification_contract as qc
from qualify import pcm_frames,parse_cpu_list
from historical_io import percentile


class QualityTests(unittest.TestCase):
    def response(self,text="это не было",duration=4):
        return {"status":200,"text":text,"duration":duration}

    def test_exact_presentation_and_corrected_human_word(self):
        case={"human":"это не было","kind":"m4a"}
        a=self.response("это было",4.096)
        b=self.response()
        oracle={**b,"frames":64000,"coded_frames":65536}
        self.assertTrue(qc.quality_gate(case,a,b,oracle)["pass"])

    def test_no_losing_previously_correct_negation_even_if_wer_reduces(self):
        case={"human":"это не было вчера вечером","kind":"m4a"}
        a=self.response("это не было утром")
        b=self.response("это было вчера вечером")
        oracle={**b,"frames":64000,"coded_frames":65536}
        verdict=qc.quality_gate(case,a,b,oracle)
        self.assertFalse(verdict["pass"])
        self.assertIn(1,verdict["lost_human_token_indices"])

    def test_oracle_match_is_mandatory(self):
        case={"human":"это не было","kind":"m4a"}
        a=self.response("это было")
        b=self.response()
        oracle={**a,"frames":64000,"coded_frames":65536}
        self.assertFalse(qc.quality_gate(case,a,b,oracle)["pass"])

    def he_case(self):
        name="golos_00-he1.adts"
        sha=qc.HE_HASHES[name]
        return {"human":"это не было","kind":"adts","path":name,"sha256":sha,
                "baseline_native_he_geometry":{"sha256":sha,"output_samples":66217}}

    def test_wav_and_he_no_wholesale_changes(self):
        for case in ({"human":"это не было","kind":"wav"},self.he_case()):
            a=self.response("это было",66217/16000);b=self.response(duration=66219/16000)
            self.assertFalse(qc.quality_gate(case,a,b,{**b,"frames":66219,"coded_frames":66219})["pass"])

    def test_he_baseline_native_and_candidate_presentation_each_one_sample(self):
        case=self.he_case()
        for base_delta in range(-2,3):
            for candidate_delta in range(-2,3):
                a=self.response(duration=(66217+base_delta)/16000)
                b=self.response(duration=(66219+candidate_delta)/16000)
                oracle={**self.response(duration=66219/16000),"frames":66219,"coded_frames":66219}
                result=qc.quality_gate(case,a,b,oracle)
                self.assertEqual(result["pass"],abs(base_delta)<=1 and abs(candidate_delta)<=1)

    def test_he_baseline_cannot_borrow_presentation_or_unrelated_geometry(self):
        case=self.he_case()
        b=self.response(duration=66219/16000)
        oracle={**b,"frames":66219,"coded_frames":66219}
        self.assertFalse(qc.quality_gate(case,b,b,oracle)["pass"])
        a=self.response(duration=66217/16000)
        for change in ("missing","sha","path","frames"):
            case=self.he_case()
            if change=="missing":del case["baseline_native_he_geometry"]
            elif change=="sha":case["baseline_native_he_geometry"]["sha256"]="0"*64
            elif change=="path":case["path"]="unsealed.adts"
            elif change=="frames":case["baseline_native_he_geometry"]["output_samples"]=True
            with self.assertRaises(ValueError):qc.quality_gate(case,a,b,oracle)

    def test_duration_tolerance_exact_one_sample(self):
        self.assertTrue(qc.close(3.2039375,3.204))
        self.assertFalse(qc.close(3.2039375,3.2040625))

    def test_m4a_baseline_cannot_use_arbitrary_duration(self):
        case={"human":"это не было","kind":"m4a"}
        a=self.response(duration=4.003);b=self.response()
        self.assertFalse(qc.quality_gate(case,a,b,{**b,"frames":64000,"coded_frames":65536})["pass"])

    def test_pcm_and_cpu_input(self):
        self.assertEqual(pcm_frames(b"\0"*16),4)
        for value in (b"",b"x",bytes.fromhex("0000c07f")):
            with self.assertRaises(ValueError):pcm_frames(value)
        self.assertEqual(parse_cpu_list("0-2,4"),[0,1,2,4])
        with self.assertRaises(ValueError):parse_cpu_list("0-2,2")


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.expected={n:{cid:{"text_sha256":"x","duration":4} for cid in qc.CASE_IDS} for n in qc.NAMES}
        self.instances={}
        for name in qc.NAMES:
            bursts=[]
            for wave in qc.SCHEDULE:
                rows=[]
                for i,cid in enumerate(qc.CASE_IDS):
                    resp={"status":200,"word_count":6,"text_sha256":"x","duration":4,"wall_ms":100.0}
                    # one observed admission response per 8-client burst.
                    attempts=[resp] if i or wave!=8 else [{"status":503,"code":"upload_busy"},resp]
                    rows.append({"id":cid,"response":resp,"client_wall_ms":120.0,"attempts":attempts,"pass":True})
                bursts.append({"rows":rows,"concurrency":wave,"p95_ms":100.0,"p99_ms":100.0,
                               "client_p95_ms":120.0,"client_p99_ms":120.0,"pass":True,
                               "upload_busy_retries":int(wave==8),"memory_after":{"VmRSS":"100000 kB"}})
            self.instances["load-"+name]={"bursts":bursts,"peak_rss_kib":200000}
            for profile in ("queue-cancel","watchdog"):
                self.instances[profile+"-"+name]={"faults":{"pass":True}}

    def gate(self):return qc.load_gates(self.instances,self.expected)

    def test_exact_12_gate_pass(self):
        result=self.gate()
        self.assertEqual(len(result),12)
        self.assertTrue(all(result.values()))

    def test_failed_final_burst_not_averaged_away(self):
        burst=self.instances["load-candidate"]["bursts"][-1]
        burst["rows"][-1]["response"]["wall_ms"]=495.0
        value=[r["response"]["wall_ms"] for r in burst["rows"]]
        burst["p95_ms"]=percentile(value,.95);burst["p99_ms"]=percentile(value,.99)
        self.assertFalse(self.gate()["latency"])

    def test_resource_boundaries(self):
        i=self.instances["load-candidate"];i["peak_rss_kib"]=282768
        self.assertTrue(self.gate()["peak_rss"])
        i["peak_rss_kib"]+=1
        self.assertFalse(self.gate()["peak_rss"])
        i["bursts"][-1]["memory_after"]["VmRSS"]="165537 kB"
        self.assertFalse(self.gate()["candidate_steady_memory"])

    def test_p95_exact_1_5_limit(self):
        burst=self.instances["load-candidate"]["bursts"][-1]
        for row in burst["rows"]:row["response"]["wall_ms"]=150.0
        burst["p95_ms"]=burst["p99_ms"]=150.0
        self.assertTrue(self.gate()["latency"])
        for row in burst["rows"]:row["response"]["wall_ms"]=150.0001
        burst["p95_ms"]=burst["p99_ms"]=150.0001
        self.assertFalse(self.gate()["latency"])

    def test_missing_or_duplicate_response_cannot_pass(self):
        b=self.instances["load-candidate"]["bursts"][-1];b["rows"][-1]["id"]=b["rows"][-2]["id"]
        with self.assertRaises(ValueError):self.gate()

    def test_false_pass_flags_rejected(self):
        self.instances["load-candidate"]["bursts"][-1]["rows"][-1]["response"]["text_sha256"]="changed"
        with self.assertRaises(ValueError):self.gate()

    def test_false_percentile_rejected(self):
        self.instances["load-candidate"]["bursts"][-1]["p99_ms"]=99
        with self.assertRaises(ValueError):self.gate()

    def test_fault_result_not_ignored(self):
        self.instances["watchdog-candidate"]["faults"]["pass"]=False
        self.assertFalse(self.gate()["watchdog-candidate"])


class BindingTests(unittest.TestCase):
    @staticmethod
    def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    def test_pin_rejects_wrong_digest(self):
        with TemporaryDirectory() as t:
            path=Path(t)/"a";path.write_bytes(b"pinned")
            self.assertEqual(qc.verified(path,self.sha(path)),self.sha(path))
            path.write_bytes(b"modified")
            with self.assertRaises(ValueError):qc.verified(path,hashlib.sha256(b"pinned").hexdigest())

    def test_build_attestations_require_exact_source_and_link_identity(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            def put(name):
                p=root/name;p.write_bytes(name.encode());p.chmod(0o755);return p
            a,b,ort,ffmpeg,ffprobe=(put(n) for n in ("base","cand","ort","ffmpeg","ffprobe"))
            model_dir=root/"models";model_dir.mkdir()
            model=model_dir/"model.onnx";model.write_bytes(b"model")
            record={}
            for name,path in (("baseline",a),("candidate",b)):
                record[name]={"binary_sha256":self.sha(path),"ort_archive_sha256":self.sha(ort),
                              **qc.SOURCE_IDENTITIES[name],"rustc":qc.RUSTC,
                              "profile":"release","target":"x86_64-unknown-linux-gnu",
                              "features":["default"] if name=="baseline" else ["default","extended-aac"]}
            att=root/"attestation.json"
            att.write_text(json.dumps(record))
            args=SimpleNamespace(fixture_dir=root,baseline=a,candidate=b,
                baseline_source=root/"base-source",candidate_source=root/"cand-source",registry_source=root/"registry",
                baseline_sha256=self.sha(a),candidate_sha256=self.sha(b),
                model_dir=model_dir,ort=ort,ffmpeg=ffmpeg,ffprobe=ffprobe,
                build_attestation=att,build_attestation_sha256=self.sha(att))
            with patch.object(qc,"verify_inputs",return_value=([],root/"unused")),patch.object(qc,"verify_checkout",side_effect=lambda p,n:qc.SOURCE_IDENTITIES[n]),patch.object(qc,"bind_baseline_he_geometry",return_value={}),patch.multiple(
                qc,MODEL_FILES={"model.onnx":self.sha(model)},ORT_SHA=self.sha(ort),FFMPEG_SHA=self.sha(ffmpeg),FFPROBE_SHA=self.sha(ffprobe)):
                self.assertEqual(qc.verify_binding(args)[0]["binary_sha256"]["baseline"],self.sha(a))
                frozen=copy.deepcopy(record)
                failures=(
                    ("candidate","source_commit",qc.BASE_COMMIT),
                    ("candidate","source_commit","c"*40),
                    ("candidate","source_tree","d"*40),
                    ("baseline","source_tree","d"*40),
                    ("candidate","cargo_lock_sha256","e"*64),
                    ("baseline","cargo_lock_sha256","e"*64),
                    ("candidate","ort_archive_sha256","d"*64),
                    ("candidate","rustc","other compiler"),
                    ("baseline","features",["default","extended-aac"]),
                    ("candidate","target","aarch64-unknown-linux-gnu"),
                    ("candidate","profile","debug"),
                    ("candidate","binary_sha256","a"*64),
                )
                for name,field,bad in failures:
                    with self.subTest(name=name,field=field):
                        record=copy.deepcopy(frozen);record[name][field]=bad
                        att.write_text(json.dumps(record));args.build_attestation_sha256=self.sha(att)
                        with self.assertRaises(ValueError):qc.verify_binding(args)

    def test_checkout_rejects_tracked_change_and_wrong_identity(self):
        with TemporaryDirectory() as t:
            root=Path(t)
            def git(*args):
                return subprocess.check_output(["git","-C",str(root),*args],text=True,stderr=subprocess.DEVNULL).strip()
            git("init","-q")
            lock=root/"Cargo.lock";lock.write_text("synthetic fixture lock")
            git("add","Cargo.lock")
            git("-c","user.name=fixture","-c","user.email=fixture@example.invalid","commit","-qm","test")
            pins={"source_commit":git("rev-parse","HEAD"),"source_tree":git("rev-parse","HEAD^{tree}"),"cargo_lock_sha256":self.sha(lock)}
            with patch.dict(qc.SOURCE_IDENTITIES,{"baseline":pins}):
                self.assertEqual(qc.verify_checkout(root,"baseline"),pins)
                lock.write_text("changed")
                with self.assertRaises(ValueError):qc.verify_checkout(root,"baseline")
            with self.assertRaises(ValueError):qc.verify_checkout(root,"baseline")


if __name__=="__main__":unittest.main()
