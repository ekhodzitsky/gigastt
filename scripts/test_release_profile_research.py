#!/usr/bin/env python3
"""Model-free contract checks for the bounded release-profile early screen."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import release_profile_research as q


class Tests(unittest.TestCase):
    def test_exact_single_profile_change(self):
        old=q.git("show",q.BASE+":Cargo.toml")
        new=old.replace(b"lto = true\n",b'lto = "thin"\n',1)
        q.exact_manifest(old,new)
        for candidate in (old,new.replace(b"codegen-units = 1",b"codegen-units = 4"),
                          new+b"\n[profile.bench]\nlto=false\n",new.replace(b"strip = false",b"strip = true")):
            with self.subTest(candidate=q.sha(candidate)),self.assertRaises(ValueError):
                q.exact_manifest(old,candidate)

    def test_material_exact_thresholds(self):
        self.assertTrue(q.material(300000,240000,100,110,100,110)["pass"])
        self.assertTrue(q.material(500000,400000,100,110,100,110)["pass"])
        for a in ((300000,240001,100,110,100,110),(500000,400001,100,110,100,110),
                  (299999,240000,100,100,100,100),(300000,240000,100,111,100,110),
                  (300000,240000,100,110,100,111)):
            with self.subTest(a=a):self.assertFalse(q.material(*a)["pass"])
        with self.assertRaises(ValueError):q.material(0,1,1,1,1,1)

    def test_compile_admission_fail_closed_before_model_inputs(self):
        base={"elapsed_ms":300000,"bytes":100,"archive_bytes":100,"native_closure":{"lib":"same"}}
        candidate={**base,"elapsed_ms":240000,"bytes":110,"archive_bytes":110}
        with tempfile.TemporaryDirectory() as raw:
            out=Path(raw)
            self.assertTrue(q.compile_admission({"base":base,"candidate":candidate},out)["pass"])
            for wrong in ({**candidate,"elapsed_ms":240001},{**candidate,"native_closure":{"lib":"other"}}):
                with self.assertRaises(ValueError):q.compile_admission({"base":base,"candidate":wrong},out)
                self.assertTrue((out/"compile-assessment.json").is_file())

    def test_public_lexical_contract(self):
        good={"text":"не было","words":[{"word":"не","start":0,"end":.5,"confidence":.9},
              {"word":"было","start":.5,"end":1.0,"confidence":.8}],"duration":1.0}
        self.assertEqual(q.cli_contract(good),{"text":"не было","words":["не","было"],"duration":1.0})
        self.assertNotEqual(q.cli_contract(good),q.cli_contract({**good,"text":"было","words":good["words"][1:]}))
        for candidate in ({**good,"text":""},{**good,"words":[]},{**good,"duration":float("nan")},
                          {**good,"words":[{**good["words"][0],"confidence":float("nan")}]},
                          {**good,"words":[{**good["words"][0],"end":-1}]}):
            with self.subTest(candidate=candidate),self.assertRaises(ValueError):q.cli_contract(candidate)

    def test_full_required_quality_detail_inventory(self):
        manifest=json.loads((q.ROOT/"crates/gigastt/tests/fixtures/manifest.json").read_text())
        rows=[{"file":sample["filename"],"reference":sample["reference"],"hypothesis":sample["reference"]}
              for sample in manifest]
        report={"pass":True,"status":"measured","skipped":False,"set":"bundled","samples":15,"details":rows}
        self.assertEqual(q.quality_details(report,manifest),rows)
        for candidate in ({**report,"pass":False},{**report,"skipped":True},{**report,"samples":14},
                          {**report,"details":rows[:-1]},{**report,"details":rows[::-1]},
                          {**report,"details":[{**rows[0],"reference":"wrong"},*rows[1:]]}):
            with self.subTest(candidate=candidate),self.assertRaises(ValueError):q.quality_details(candidate,manifest)
        changed=[{**rows[0],"hypothesis":"different"},*rows[1:]]
        self.assertNotEqual(q.quality_details({**report,"details":changed},manifest),rows)

    def test_native_receipt_requires_actual_optimized_target(self):
        with tempfile.TemporaryDirectory() as raw:
            root=Path(raw);source=root/"source";target=root/"target";target.mkdir()
            binary=target/"gigastt";binary.write_bytes(b"fake ELF")
            native=root/"libonnxruntime.a";native.write_bytes(b"fake native")
            receipt={"reason":"compiler-artifact","package_id":"path+"+(source/"crates/gigastt").as_uri()+"#2.24.0","executable":str(binary),"fresh":False,
                     "profile":{"opt_level":"3","debug_assertions":False,"overflow_checks":False,"debuginfo":0},
                     "target":{"name":"gigastt","kind":["bin"],"src_path":str(source/"crates/gigastt/src/main.rs")},
                     "features":["default","v4-mkl","diarization","quantize"]}
            ort={"reason":"build-script-executed","package_id":"registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15",
                 "linked_libs":["stdc++","static=onnxruntime"],"linked_paths":[f"native={native.parent}"],
                 "cfgs":["pyke"],"env":[]}
            finish={"reason":"build-finished","success":True}
            log=root/"build.jsonl"
            def write(rows):log.write_text("".join(json.dumps(row)+"\n" for row in rows))
            with patch.object(q,"ORT_SHA",q.file_sha(native)):
                write([receipt,ort,finish])
                self.assertEqual(q.build_receipt(log,"gigastt",source,target,native)["binary"]["sha256"],q.file_sha(binary))
                for rows in ([receipt,ort,ort,finish],[{**receipt,"fresh":True},ort,finish],
                             [{**receipt,"profile":{**receipt["profile"],"opt_level":"0"}},ort,finish],
                             [receipt,{**ort,"linked_libs":["onnxruntime"]},finish],[receipt,ort],
                             [receipt,{**ort,"linked_paths":["native=/unreviewed"]},finish]):
                    with self.subTest(rows=rows),self.assertRaises(ValueError):
                        write(rows);q.build_receipt(log,"gigastt",source,target,native)

    def test_loader_diagnostic_is_non_gating(self):
        with tempfile.TemporaryDirectory() as raw:
            out=Path(raw)
            q.loader_diagnostic(out)
            self.assertTrue((out/"system-loader-diagnostic.json").is_file())
            with patch.object(q.subprocess,"run",side_effect=subprocess.TimeoutExpired("loader",1)):
                q.loader_diagnostic(out)
            self.assertEqual(json.loads((out/"system-loader-diagnostic.json").read_text()),{"available":False})


if __name__=="__main__":
    unittest.main()
