#!/usr/bin/env python3
"""Model-free tests for the protected tokenizer comparison and provenance gate."""
import collections
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import tokenizer_comparison as tc
from tokenizer_measurement import paired as p


def synthetic(revision=900):
    ratios={"same_pointer":1000,"duplicate":1000,"revision":revision,
            "near":1084,"subthreshold":1031,"strong":1250}
    rows=[]
    for block,contrast,direction,length,labels in p.planned_blocks(0):
        samples=[]
        for label in labels:
            value=ratios[contrast] if p.arm_is_perturbed(label,direction) else 1000
            api,internal=p.expected_counts(contrast,direction,length,label)
            samples.append(dict(wall_ns=value,thread_ns=value,decode_calls=api,
                                internal_work_calls=internal))
        rows.append(dict(block=block,contrast=contrast,direction=direction,
                         length=length,labels=labels,samples=samples))
    return rows


def uniform_fixture_interval(block_pairs, _seed):
    if len(block_pairs) != p.BLOCKS:
        raise ValueError("expected a full set of uniform fixture blocks")
    first = block_pairs[0]
    if (any(pair != first for pair in block_pairs)
            or any(type(value) is not int or value <= 0 for value in first)):
        raise ValueError("expected identical positive fixture block pairs")
    a, b = first
    # Every bootstrap resample uses the same pair in every draw.
    ratio = b / a - 1
    return ratio, ratio, ratio


class EstimatorTests(unittest.TestCase):
    def test_schedule_counts_and_control_semantics(self):
        self.assertEqual(p.schedule_budget(),(13824,30767040,30767040))
        counts=collections.Counter((c,d,n,labels) for _,c,d,n,labels in p.planned_blocks(0))
        self.assertEqual(len(counts),48)
        self.assertTrue(all(v==72 for v in counts.values()))
        self.assertTrue(p.decision("revision",(-.2,-.1,-.05)))
        self.assertTrue(p.decision("revision",(0.05,0.06,0.07)))
        self.assertFalse(p.decision("revision",(0.05001,.06,.07)))
        self.assertFalse(p.decision("same_pointer",(-.06,0,.01)))
        self.assertFalse(p.decision("near",(.05,.08,.09)))
        self.assertFalse(p.decision("subthreshold",(.001,.03,.05001)))
    def test_arithmetic_ratio_and_reverse(self):
        self.assertAlmostEqual(p.ratio_interval([(1,2),(100,101)]*72,1)[1],103/101-1)
        raw=p.ratio_interval([(1084,1000)]*144,4)
        self.assertAlmostEqual(p.canonical_interval(raw,"reverse")[1],.084)
        self.assertEqual(p.ratio_interval([(i,2*i) for i in range(1,145)],2),(1,1,1))
        with self.assertRaisesRegex(ValueError, "identical positive fixture block pairs"):
            uniform_fixture_interval([(1, 2)] * (p.BLOCKS - 1) + [(2, 3)], 0)
        for invalid in (float("nan"),float("inf"),-1):
            with self.assertRaises(ValueError):p.decision("revision",(invalid,0,.05))
    def test_descriptive_serial_diagnostics(self):
        flat=p.describe_cycles([(1000,1031)]*144,"forward")
        self.assertIsNone(flat["lag_one_autocorrelation"])
        self.assertEqual(flat["quarter_ratios"],[1031/1000-1]*4)
        self.assertEqual(flat["cycle_ratio_sample_sd"],0)
        pairs=[(1000,1000+i) for i in range(144)]
        actual=p.describe_cycles(pairs,"forward")
        self.assertGreater(actual["lag_one_autocorrelation"],.9)
        self.assertEqual(actual["quarter_ratios"],sorted(actual["quarter_ratios"]))
        self.assertEqual(actual,p.describe_cycles([(b,a) for a,b in pairs],"reverse"))

    def test_strict_raw_schema_and_expected_counts(self):
        rows=synthetic()
        for invalid in (rows[:-1],rows+[rows[0]],rows[1:]+[rows[0]]):
            with self.assertRaises(ValueError):p.assess(0,invalid)
        for key,value in (("wall_ns",True),("thread_ns",0),("decode_calls",1),
                          ("internal_work_calls",1),("unexpected",1)):
            bad=copy.deepcopy(rows);bad[0]["samples"][0][key]=value
            with self.assertRaises(ValueError):p.assess(0,bad)
        bad=copy.deepcopy(rows);bad[0]["direction"]="reverse"
        with self.assertRaises(ValueError):p.assess(0,bad)


class ReportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.good_rows=synthetic()
        cls.bad_rows=synthetic(1084)
        # Only the expected fixture values use the closed form. The real
        # report validator still runs the full bootstrap for both reports.
        with patch.object(p, "ratio_interval", new=uniform_fixture_interval):
            cls.good_result=p.assess(0,cls.good_rows)
            cls.bad_result=p.assess(0,cls.bad_rows)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.paths=[self.root/x for x in ("base.so","duplicate.so","candidate.so")]
        for i,path in enumerate(self.paths):path.write_bytes(b"candidate" if i==2 else b"base")
        self.addresses=[1,2,3]
        self.header={"protocol":"production-tokenizer-comparison-v2","blocks_per_cell":144,
            "vm_slot":0,"cpu":1,"allowed_cpus":[1,2],
            "library_addresses":self.addresses,"base_sha":tc.sha(self.paths[0]),
            "candidate_sha":tc.sha(self.paths[2])}
        self.before=[]
        for role,path,address in zip(("base","duplicate","candidate"),self.paths,self.addresses):
            self.before.append({"role":role,**tc.file_record(path),"address":address,
                                "outputs":copy.deepcopy(tc.OUTPUT_PINS)})
    def write_session(self,rows=None,outcome=None,header=None):
        records=[header or self.header,*(rows or self.good_rows),outcome or self.good_result]
        (self.root/"session.jsonl").write_text("".join(json.dumps(x)+"\n" for x in records))
    def write_outputs(self,receipt=None):
        tc.write_json(self.root/"output-verification.json",receipt or
                      {"vm_slot":0,"mode":"timed","before":self.before,"after":self.before})
    def test_real_revision_speedup_and_regression_gate(self):
        self.assertTrue(self.good_result["control_pass"])
        self.assertFalse(self.bad_result["control_pass"])
        self.assertEqual(len(self.bad_result["invalid_controls"]),8)
        with patch.object(p, "ratio_interval", wraps=p.ratio_interval) as bootstrap:
            self.write_session()
            self.assertEqual(tc.validate_session(self.root,self.paths,self.addresses),self.good_result)
            self.write_session(self.bad_rows,self.bad_result)
            with self.assertRaisesRegex(ValueError,"regression or invalid controls"):
                tc.validate_session(self.root,self.paths,self.addresses)
        self.assertEqual(bootstrap.call_count, 96)
    def test_wrong_session_header_or_missing_rows(self):
        self.write_session(header={**self.header,"candidate_sha":"0"*64})
        with self.assertRaises(ValueError):tc.validate_session(self.root,self.paths,self.addresses)
        self.write_session(rows=self.good_rows[:-1])
        with self.assertRaises(ValueError):tc.validate_session(self.root,self.paths,self.addresses)
        self.write_session(outcome={**self.good_result,"control_pass":False})
        with patch.object(tc.paired,"assess",return_value=self.good_result):
            with self.assertRaises(ValueError):tc.validate_session(self.root,self.paths,self.addresses)
    def test_live_rejects_legacy_48_and_mutated_diagnostics(self):
        old={k:v for k,v in self.header.items() if k not in {"protocol","blocks_per_cell"}}
        old_result={k:v for k,v in self.good_result.items() if k not in {"serial_diagnostics","blocks_per_cell"}}
        old_result["qualification"]="production-tokenizer-comparison-v1"
        self.write_session(rows=self.good_rows[:48*24],header=old,outcome=old_result)
        with self.assertRaisesRegex(ValueError,"incomplete tokenizer raw session"):
            tc.validate_session(self.root,self.paths,self.addresses)
        for header in (old,{**self.header,"protocol":"production-tokenizer-comparison-v1"},
                       {**self.header,"blocks_per_cell":48}):
            self.write_session(header=header)
            with self.assertRaises(ValueError):
                tc.validate_session(self.root,self.paths,self.addresses)
        altered=copy.deepcopy(self.good_result)
        altered["serial_diagnostics"]["same_pointer/forward/64/wall_ns"]["quarter_ratios"][0]=.123
        self.write_session(outcome=altered)
        with patch.object(tc.paired,"assess",return_value=self.good_result):
            with self.assertRaisesRegex(ValueError,"raw interval assessment mismatch"):
                tc.validate_session(self.root,self.paths,self.addresses)

    def test_output_receipt_exact_pre_post_oracle_and_module_identity(self):
        self.write_outputs()
        self.assertEqual(tc.validate_outputs(self.root,self.paths),self.addresses)
        for mode,after in (("verify-only",self.before),("timed",None)):
            self.write_outputs({"vm_slot":0,"mode":mode,"before":self.before,"after":after})
            with self.assertRaises(ValueError):tc.validate_outputs(self.root,self.paths)
        for field,value in (("address",2),("path","wrong"),("sha256","0"*64),
                            ("inode",1),("outputs",{})):
            bad=copy.deepcopy(self.before);bad[0][field]=value
            self.write_outputs({"vm_slot":0,"mode":"timed","before":bad,"after":bad})
            with self.assertRaises(ValueError):tc.validate_outputs(self.root,self.paths)


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.top=Path(self.temp.name);self.root=self.top/"repo";self.root.mkdir()
        self.source=self.top/"detached"
        base=self.root/tc.CORE
        (base/"src/inference").mkdir(parents=True);(base/"benches").mkdir();(base/"examples").mkdir()
        (self.root/tc.MANIFEST).write_bytes(b"fixture-manifest\n")
        (self.root/tc.TOKENIZER).write_bytes(b"fixture-tokenizer\n")
        (self.root/tc.BENCH).write_bytes(b"fixture-bench\n")
        (self.root/"Cargo.lock").write_bytes(b"lock\n")
        (self.root/"Cargo.toml").write_text('[profile.release]\nlto=true\ncodegen-units=1\nstrip=true\n')
        (self.root/"rust-toolchain.toml").write_text('[toolchain]\nchannel="stable"\n')
        subprocess.check_call(["git","init","-q"],cwd=self.root)
        subprocess.check_call(["git","add","."],cwd=self.root)
        subprocess.check_call(["git","-c","user.name=Test","-c","user.email=test@example.invalid","commit","-qm","base"],cwd=self.root)
        self.revision=tc.command(["git","rev-parse","HEAD"],cwd=self.root)
        subprocess.check_call(["git","worktree","add","--detach",str(self.source),self.revision],cwd=self.root,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        (self.source/tc.EXAMPLE).parent.mkdir(exist_ok=True)
        self.patch=patch.multiple(tc,ROOT=self.root,BENCH_SHA=tc.sha(self.root/tc.BENCH))
        self.patch.start();self.addCleanup(self.patch.stop)
        self.identity=tc.source_identity(self.revision)
        self.original=(self.source/tc.MANIFEST).read_bytes();self.wrapper=b"fixture-wrapper"
        self.receipt=self.top/"status.nul"
    def test_owned_clean_detached_and_exact_overlay(self):
        self.assertEqual(tc.validate_owned_source(self.source,self.revision),self.identity)
        with self.assertRaises(ValueError):tc.validate_owned_source(self.root,self.revision)
        (self.source/tc.MANIFEST).write_bytes(self.original+tc.OVERLAY)
        (self.source/tc.EXAMPLE).write_bytes(self.wrapper)
        tc.checked_overlay(self.source,self.original,self.wrapper,self.identity,self.receipt)
        self.assertEqual(self.receipt.read_bytes(),tc.EXPECTED_STATUS)
        (self.source/"unexpected").write_bytes(b"x")
        with self.assertRaises(RuntimeError):tc.checked_overlay(self.source,self.original,self.wrapper,self.identity,self.receipt)
        self.assertIn(b"?? unexpected",self.receipt.read_bytes())
    def test_changed_qualified_profile_rejected(self):
        original=tc.from_revision
        def altered(revision,path):
            if path=="Cargo.toml":return b"[profile.release]\nlto=false\ncodegen-units=1\nstrip=true\n"
            return original(revision,path)
        with patch.object(tc,"from_revision",side_effect=altered):
            with self.assertRaises(ValueError):tc.source_identity(self.revision)
    def test_wrong_benchmark_workload(self):
        with patch.object(tc,"BENCH_SHA","0"*64):
            with self.assertRaises(ValueError):tc.source_identity(self.revision)
    def test_exact_byte_changes_rejected(self):
        (self.source/tc.MANIFEST).write_bytes(self.original+tc.OVERLAY+b"x")
        (self.source/tc.EXAMPLE).write_bytes(self.wrapper)
        with self.assertRaises(RuntimeError):
            tc.checked_overlay(self.source,self.original,self.wrapper,self.identity,self.receipt)


class ProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.output=self.root/"report";self.output.mkdir()
        self.base="a"*40;self.head="b"*40
        self.runner={"GITHUB_RUN_ID":"123","GITHUB_RUN_ATTEMPT":"1"}
        self.patch=patch.object(tc,"ROOT",self.root);self.patch.start();self.addCleanup(self.patch.stop)
        self.provenance={};self.closure={"/lib/test":"c"*64}
        for role,rev in zip(tc.ROLES,(self.base,self.head)):
            target=tc.expected_target(role,rev);built=target/"release/examples/libtokenizer_crossover.so";built.parent.mkdir(parents=True)
            lib=tc.copy_directory(target,self.runner)/f"{role}.so";lib.parent.mkdir(parents=True)
            built.write_bytes(role.encode());lib.write_bytes(role.encode())
            source=Path(self.temp.name).parent/f"fixture-{role}"
            pins={"source_revision":rev,"source_tree":"tree-"+role,"manifest_sha256":"m",
                  "lock_sha256":"l","tokenizer_sha256":"t","bench_sha256":tc.BENCH_SHA,
                  "workspace_manifest_sha256":"w","toolchain_file_sha256":"r"}
            args=["cargo","build","--locked","--profile","bench","-p","gigastt-core","--features",
                "__internals","--example","tokenizer_crossover","--manifest-path",str(source/"Cargo.toml"),"--target-dir",str(target),"--message-format=json"]
            artifact={"reason":"compiler-artifact","manifest_path":str(source/tc.MANIFEST),
                "target":{"name":"tokenizer_crossover","src_path":str(source/tc.EXAMPLE),
                    "kind":["example"],"crate_types":["cdylib"],"required-features":["__internals"]},
                "filenames":[str(built)],"features":["__internals"],"fresh":True,
                "profile":{"opt_level":"3","debug_assertions":False}}
            (self.output/f"{role}-build.jsonl").write_text(json.dumps(artifact)+"\n"+
                json.dumps({"reason":"build-finished","success":True})+"\n")
            self.provenance[role]={**pins,"source_dir":str(source),"target_dir":str(target),
                "overlay_manifest_sha256":tc.digest(b"manifest"+tc.OVERLAY),"wrapper_sha256":tc.WRAPPER_SHA,
                "command":args,"cargo_artifact":artifact,"built":tc.file_record(built),"library":tc.file_record(lib),
                "dynamic_dependencies":"fixture","dynamic_sha256":self.closure}
            for phase in ("before","after"):(self.output/f"{role}-status-{phase}.nul").write_bytes(tc.EXPECTED_STATUS)
            (self.output/f"{role}-status-restored.nul").write_bytes(b"")
            (self.output/f"{role}-build.log").write_text("fixture")
            (self.output/f"{role}-elf.txt").write_text("fixture")
        dup=tc.copy_directory(tc.expected_target("base",self.base),self.runner)/"duplicate.so"
        dup.write_bytes(b"base");tc.write_json(self.output/"duplicate.json",tc.file_record(dup))
        tc.write_json(self.output/"build-provenance.json",self.provenance)
        def pins(revision):
            role="base" if revision==self.base else "candidate"
            return {k:self.provenance[role][k] for k in ("source_revision","source_tree","manifest_sha256","lock_sha256","tokenizer_sha256","bench_sha256","workspace_manifest_sha256","toolchain_file_sha256")}
        for pch in (patch.object(tc,"source_identity",side_effect=pins),
                    patch.object(tc,"from_revision",return_value=b"manifest"),
                    patch.object(tc,"native_dependencies",return_value=("fixture",self.closure))):
            pch.start();self.addCleanup(pch.stop)
    def validate(self):return tc.validate_provenance(self.output,self.base,self.head,self.runner)
    def test_exact_actual_file_rehash_and_receipt(self):
        paths=self.validate();self.assertEqual(len(paths),3)
        paths[2].write_bytes(b"mutated")
        with self.assertRaises(ValueError):self.validate()
    def test_wrong_command_or_raw_status_rejected(self):
        bad=copy.deepcopy(self.provenance);bad["base"]["command"][0]="wrong"
        tc.write_json(self.output/"build-provenance.json",bad)
        with self.assertRaises(ValueError):self.validate()
        tc.write_json(self.output/"build-provenance.json",self.provenance)
        (self.output/"base-status-after.nul").write_bytes(b"wrong")
        with self.assertRaises(ValueError):self.validate()
    def test_current_cargo_fresh_artifact_allowed_but_wrong_json_rejected(self):
        self.assertTrue(self.provenance["base"]["cargo_artifact"]["fresh"])
        self.validate()
        path=self.output/"base-build.jsonl"
        path.write_text(json.dumps({"reason":"build-finished","success":True})+"\n")
        with self.assertRaises(RuntimeError):self.validate()
    def test_previous_run_copy_cannot_substitute_current_scope(self):
        target=tc.expected_target("base",self.base)
        old=tc.copy_directory(target,{"GITHUB_RUN_ID":"122","GITHUB_RUN_ATTEMPT":"1"})/"base.so"
        old.parent.mkdir(parents=True);old.write_bytes(b"base")
        # Previous scope can exist without blocking an exact current receipt.
        self.validate()
        bad=copy.deepcopy(self.provenance);bad["base"]["library"]=tc.file_record(old)
        tc.write_json(self.output/"build-provenance.json",bad)
        with self.assertRaises(ValueError):self.validate()
    def test_missing_receipt_and_wrong_duplicate(self):
        (self.output/"base-elf.txt").unlink()
        with self.assertRaises(ValueError):self.validate()
        (self.output/"base-elf.txt").write_text("fixture")
        duplicate=tc.copy_directory(tc.expected_target("base",self.base),self.runner)/"duplicate.so"
        duplicate.write_bytes(b"wrong")
        with self.assertRaises(ValueError):self.validate()


class ResourceTests(unittest.TestCase):
    def test_exact_resource_samples_and_errors(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);rows=[{"seconds":1,"free":tc.MIN_FREE+1,"target_bytes":3},
                                  {"seconds":2,"free":tc.MIN_FREE+2,"target_bytes":4}]
            (root/"resource-samples.jsonl").write_text("".join(json.dumps(x)+"\n" for x in rows))
            term={"terminal_error":None,"final":rows[-1],"max_sampled_target_bytes":4,
                  "min_sampled_free":tc.MIN_FREE+1,"max_sampled_gap_seconds":1}
            tc.write_json(root/"terminal-resource.json",term);tc.validate_resources(root)
            tc.write_json(root/"terminal-resource.json",{**term,"max_sampled_target_bytes":5})
            with self.assertRaises(ValueError):tc.validate_resources(root)
            tc.write_json(root/"terminal-resource.json",term)
            (root/"resource-samples.jsonl").write_text(json.dumps({"unexpected":1})+"\n")
            with self.assertRaises(ValueError):tc.validate_resources(root)
    def test_phase_timings_strict_and_resource_bounded(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            actual={"child_session_seconds":50,"parent_raw_recompute_seconds":25}
            tc.write_json(root/"phase-timing.json",actual)
            self.assertEqual(tc.validate_phase_timing(root,100),actual)
            for invalid in ({**actual,"child_session_seconds":True},
                            {**actual,"child_session_seconds":0},
                            {**actual,"child_session_seconds":float("nan")},
                            {**actual,"child_session_seconds":tc.SESSION_TIMEOUT+1},
                            {**actual,"parent_raw_recompute_seconds":51},
                            {**actual,"unexpected":1},{"child_session_seconds":50}):
                tc.write_json(root/"phase-timing.json",invalid)
                with self.assertRaises(ValueError):tc.validate_phase_timing(root,100)
            (root/"phase-timing.json").unlink()
            with self.assertRaises(OSError):tc.validate_phase_timing(root,100)

    def test_partial_du_never_accepted(self):
        with tempfile.TemporaryDirectory() as name:
            root=Path(name);guard=tc.ResourceGuard(root,[root])
            bad=subprocess.CompletedProcess([],1,"1 partial\n","race")
            good=subprocess.CompletedProcess([],0,"456 target\n","")
            with patch.object(tc.subprocess,"run",side_effect=[bad,good]),patch.object(tc.time,"sleep"):
                self.assertEqual(guard.size(root),456)
            with patch.object(tc.subprocess,"run",return_value=bad),patch.object(tc.time,"sleep"):
                with self.assertRaises(RuntimeError):guard.size(root)
    def test_qualified_compiler_required(self):
        with patch.dict(os.environ,{},clear=True):
            with self.assertRaises(RuntimeError):tc.compiler_identity()
        with patch.dict(os.environ,{"RUSTUP_TOOLCHAIN":tc.TOOLCHAIN}),patch.object(tc,"command",side_effect=[tc.TOOLCHAIN+" (override)", "commit-hash: wrong",tc.RUSTC_VERSION]):
            with self.assertRaises(RuntimeError):tc.compiler_identity()


if __name__=="__main__":unittest.main()
