"""Model-free checks for the isolated qualification contract."""
from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import criterion_audio_research as q


class Tests(unittest.TestCase):
    def test_allocation_guard_deduplicates_hardlinks_and_only_tolerates_disappearance(self):
        with tempfile.TemporaryDirectory() as raw:
            root=Path(raw)
            (root/"a").write_bytes(b"x"*4096)
            os.link(root/"a",root/"b")
            expected=(root.lstat().st_blocks+(root/"a").lstat().st_blocks)*512
            self.assertEqual(q.allocated(root),expected)
            with patch.object(q.os,"walk",return_value=[(root,[],["a","b","vanished"])]):
                self.assertEqual(q.allocated(root),expected)
            original=Path.lstat
            def blocked(path):
                if path.name=="blocked":
                    raise PermissionError("not an ephemeral disappearance")
                return original(path)
            with patch.object(q.os,"walk",return_value=[(root,[],["a","blocked"])]), patch.object(Path,"lstat",blocked):
                with self.assertRaises(PermissionError):
                    q.allocated(root)
            def blocked_walk(path,onerror):
                onerror(PermissionError("unreadable directory"))
                return []
            with patch.object(q.os,"walk",side_effect=blocked_walk):
                with self.assertRaises(PermissionError):
                    q.allocated(root)

    def native_fixture(self, root):
        target=root/"target"
        native=root/"native/libonnxruntime.a"
        out=target/"release/build/ort-sys/bbeb1ea0fba95cb2/out"
        out.mkdir(parents=True)
        stdout=out.parent/"run/stdout"
        stdout.parent.mkdir()
        row={"reason":"build-script-executed",
             "package_id":"registry+https://github.com/rust-lang/crates.io-index#ort-sys@2.0.0-rc.15",
             "linked_libs":["stdc++","static=onnxruntime"],
             "linked_paths":[f"native={native.parent}"],"cfgs":["pyke"],"env":[],
             "out_dir":str(out)}
        directives=["cargo:rustc-cfg=pyke","cargo:rustc-link-lib=stdc++",
                    f"cargo:rustc-link-search=native={native.parent}","cargo:rustc-link-lib=static=onnxruntime"]
        stdout.write_text("other line\n"+"\n".join(directives)+"\n")
        return row,target,native,stdout

    def test_exact_cargo_native_receipt_resolves_new_layout(self):
        with tempfile.TemporaryDirectory() as raw:
            row,target,native,stdout=self.native_fixture(Path(raw))
            self.assertEqual(q.native_link_output([row],target,native),(row,stdout))

    def test_wrong_native_receipt_rejected(self):
        with tempfile.TemporaryDirectory() as raw:
            row,target,native,stdout=self.native_fixture(Path(raw))
            altered=[[],[row,row]]
            for key,value in (("package_id","ort-sys@wrong"),("linked_libs",["onnxruntime"]),
                              ("linked_paths",["native=/alternate"]),("cfgs",[]),
                              ("env",[["unexpected","value"]]),("out_dir",str(target.parent/"outside")),
                              ("out_dir",str(target/"release/build/ort-sys/bad/out")),
                              ("out_dir",str(target/"release/build/ort-sys-legacy/out"))):
                altered.append([{**row,key:value}])
            for rows in altered:
                with self.subTest(rows=rows),self.assertRaises(ValueError):
                    q.native_link_output(rows,target,native)

    def test_native_stdout_must_match_receipt_and_regular_path(self):
        with tempfile.TemporaryDirectory() as raw:
            row,target,native,stdout=self.native_fixture(Path(raw))
            content=stdout.read_text()
            stdout.write_text(content.replace("static=onnxruntime","onnxruntime"))
            with self.assertRaises(ValueError):
                q.native_link_output([row],target,native)
            stdout.unlink()
            with self.assertRaises(ValueError):
                q.native_link_output([row],target,native)
            other=stdout.parent/"other";other.write_text(content)
            stdout.symlink_to(other)
            with self.assertRaises(ValueError):
                q.native_link_output([row],target,native)

    def test_fixed_group_process_plan(self):
        records = {
            "base": {"executables":[{"target":"decode","path":"base/decode"},
                                    {"target":"resample","path":"base/resample"}]},
            "candidate": {"executables":[{"target":"decode","path":"candidate/decode"}]},
        }
        observed = []
        for comparison, first, second in q.SCHEDULE:
            for group in q.CASES:
                for i, side in enumerate((first,second)):
                    command, selection = q.benchmark_command(records[side],side,group,i==0)
                    observed.append((comparison, group, side, command[0], selection, command[-2]))
        expected = [
            ("forward","decode","base","base/decode",None,"--save-baseline"),
            ("forward","decode","candidate","candidate/decode","decode","--baseline"),
            ("forward","resample","base","base/resample",None,"--save-baseline"),
            ("forward","resample","candidate","candidate/decode","resample","--baseline"),
            ("reverse","decode","candidate","candidate/decode","decode","--save-baseline"),
            ("reverse","decode","base","base/decode",None,"--baseline"),
            ("reverse","resample","candidate","candidate/decode","resample","--save-baseline"),
            ("reverse","resample","base","base/resample",None,"--baseline"),
            ("control","decode","base","base/decode",None,"--save-baseline"),
            ("control","decode","base","base/decode",None,"--baseline"),
            ("control","resample","base","base/resample",None,"--save-baseline"),
            ("control","resample","base","base/resample",None,"--baseline"),
        ]
        self.assertEqual(observed,expected)

    def test_missing_duplicate_or_wrong_group_is_rejected(self):
        for rows, group in [([], "decode"),
                            ([{"target":"decode","path":"a"}]*2,"decode"),
                            ([{"target":"resample","path":"a"}],"resample"),
                            ([{"target":"decode","path":"a"}],"all")]:
            with self.subTest(rows=rows,group=group), self.assertRaises(ValueError):
                q.benchmark_command({"executables":rows},"candidate",group,True)

    def test_exact_log_rejects_changed_schedule(self):
        with tempfile.TemporaryDirectory() as raw:
            log=Path(raw)/"case.log"
            first,second=q.CASES["resample"]
            lines = [
                f"Benchmarking {name}: {step}" for name in (first,second)
                for step in ("Warming up for 3.0000 s","Collecting 100 samples in estimated 5.2000 s (200 iterations)")
            ]
            good="\n".join(lines)+"\n"
            log.write_text(good)
            q.validate_log(log,"resample")
            for wrong in (good.replace("100 samples","99 samples"),good.replace("3.0000","2.0000"),
                          good+"\n"+lines[-1],good.replace(first,"decode_audio/pcm16_wav_3s")):
                log.write_text(wrong)
                with self.assertRaises(ValueError):
                    q.validate_log(log,"resample")

    def report(self, root):
        for case in q.EXPECTED:
            directory=root/case
            for version in ("main","new"):
                part=directory/version
                part.mkdir(parents=True)
                for name,value in (
                    ("sample.json",{"iters":[1]*100,"times":[100]*100}),
                    ("benchmark.json",{"full_id":case}),
                    ("estimates.json",{"mean":{"point_estimate":100}}),
                ):
                    (part/name).write_text(json.dumps(value))
            (directory/"change").mkdir()
            (directory/"change/estimates.json").write_text(json.dumps({
                "mean":{"confidence_interval":{"lower_bound":-0.01,"upper_bound":0.01}}
            }))

    def test_original_gate_and_strict_control(self):
        with tempfile.TemporaryDirectory() as raw:
            root=Path(raw)
            self.report(root)
            good=q.validate_report(root,True)
            self.assertTrue(good["original_gate_pass"] and good["control_pass"])
            change=root/q.CASES["resample"][0]/"change/estimates.json"
            for lower,upper,control,expected in [
                (0.06,0.08,False,(False,True)),
                (-0.01,0.06,True,(True,False)),
                (-0.05,0.05,True,(True,True)),
            ]:
                change.write_text(json.dumps({"mean":{"confidence_interval":{"lower_bound":lower,"upper_bound":upper}}}))
                result=q.validate_report(root,control)
                self.assertEqual((result["original_gate_pass"],result["control_pass"]),expected)

    def test_missing_case_sample_and_wrong_case_identity_rejected(self):
        for relative,value in [("main/sample.json",{"iters":[1]*99,"times":[1]*100}),
                               ("new/benchmark.json",{"full_id":"wrong"}),
                               ("new/estimates.json",None)]:
            with tempfile.TemporaryDirectory() as raw:
                root=Path(raw);self.report(root)
                path=root/q.CASES["decode"][0]/relative
                if value is None:path.unlink()
                else:path.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    q.validate_report(root,False)


if __name__ == "__main__":
    unittest.main()
