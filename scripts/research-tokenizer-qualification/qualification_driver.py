"""Trusted diagnostic-only driver. No changes to the protected Criterion gate."""
import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import time

import ratio_preflight as plan

LENGTHS = plan.LENGTHS
BATCHES = plan.BATCHES
EDGE_IDS = ((), (36, 35, 37, 1000, 2**64-1),
            (32, 34, 33, 36, 35, 37),
            (0,31,32,33,34,35,36,37,1000))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def oracle_ids(ids):
    tokens = [chr(ch) for ch in range(ord("а"), ord("я") + 1)]
    tokens += ["▁привет", "▁мир", "▁", "<unk>", "<blk>"]
    pieces = [tokens[i] for i in ids if i < len(tokens) and
              tokens[i] not in ("<unk>", "<blk>")]
    return "".join(pieces).replace("▁", " ").strip().encode()


def oracle(length):
    rng = 0xDEADBEEF
    ids = []
    for _ in range(length):
        rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
        ids.append(rng % 37)
    return oracle_ids(ids)


def mapped_file(address):
    for row in Path("/proc/self/maps").read_text().splitlines():
        region, perms, _, _, _, *path = row.split(maxsplit=5)
        start, stop = (int(s, 16) for s in region.split("-"))
        if start <= address < stop and "x" in perms and path:
            return Path(path[0]).resolve(strict=True)
    raise RuntimeError("function address not in an executable file mapping")


class Library:
    def __init__(self, path, expected_hash):
        self.path = path.resolve(strict=True)
        if digest(self.path) != expected_hash:
            raise RuntimeError("library identity changed")
        self.handle = ctypes.CDLL(str(self.path), mode=os.RTLD_NOW | os.RTLD_LOCAL)
        bindings = {
            "vocab": ([], ctypes.c_uint32),
            "output_len": ([ctypes.c_uint32], ctypes.c_int32),
            "output_byte": ([ctypes.c_uint32, ctypes.c_uint32], ctypes.c_int32),
            "run": ([ctypes.c_uint32] * 3, ctypes.c_int32),
            "edge_len": ([ctypes.c_uint32], ctypes.c_int32),
            "edge_byte": ([ctypes.c_uint32] * 2, ctypes.c_int32),
        }
        for name, (args, result) in bindings.items():
            func = getattr(self.handle, f"crossover_{name}")
            func.argtypes, func.restype = args, result
            addr = ctypes.cast(func, ctypes.c_void_p).value
            if not addr or mapped_file(addr) != self.path:
                raise RuntimeError("symbol from wrong dynamic module")
            setattr(self, name, func)
        self.address = ctypes.cast(self.run, ctypes.c_void_p).value

    def verify(self):
        outputs={}
        if self.vocab() != 37:
            raise RuntimeError("unexpected synthetic vocabulary")
        for length in LENGTHS:
            expected=oracle(length)
            if self.output_len(length)!=len(expected):
                raise RuntimeError("wrong decode output length")
            got=bytes(self.output_byte(length,i) for i in range(len(expected)))
            if got!=expected or self.output_byte(length,len(got))!=-1:
                raise RuntimeError("wrong decode output")
            outputs[str(length)]={"bytes":len(got),"sha256":hashlib.sha256(got).hexdigest()}
            for extra in (0,4,12,32):
                if self.run(length,96,extra)!=96+(96//extra if extra else 0):
                    raise RuntimeError("wrong exact decode call count")
        for case,ids in enumerate(EDGE_IDS):
            expected=oracle_ids(ids)
            if self.edge_len(case)!=len(expected):
                raise RuntimeError("wrong edge length")
            got=bytes(self.edge_byte(case,i) for i in range(len(expected)))
            if got!=expected or self.edge_byte(case,len(got))!=-1:
                raise RuntimeError("wrong edge output")
            outputs[f"edge-{case}"]={"bytes":len(got),"sha256":hashlib.sha256(got).hexdigest()}
        if (self.run(0,4,0),self.run(64,0,0),self.run(64,4097,0),
            self.run(64,4,3),self.output_len(0), self.edge_len(len(EDGE_IDS)))!=(-1,)*6:
            raise RuntimeError("invalid-work rejection failed")
        return outputs


def verification_snapshot(libs):
    rows=[]
    for role,lib in zip(("base","duplicate","candidate","changed_core"),libs,strict=True):
        stat=lib.path.stat()
        rows.append({"role":role,"path":str(lib.path),"sha256":digest(lib.path),
            "address":lib.address,"device":stat.st_dev,"inode":stat.st_ino,
            "outputs":lib.verify()})
    return rows


def write_verification(path,receipt):
    temp=path.with_suffix(".tmp")
    with temp.open("x") as out:
        out.write(json.dumps(receipt,indent=2)+"\n")
    temp.replace(path)


def sample(lib,length,extra,expected,internal):
    batches=BATCHES[length]
    wall_start=time.perf_counter_ns()
    thread_start=time.thread_time_ns()
    actual=lib.run(length,batches,extra)
    thread_end=time.thread_time_ns()
    wall_end=time.perf_counter_ns()
    if actual!=expected:
        raise RuntimeError("unexpected number of actual decode calls")
    return {"wall_ns":wall_end-wall_start,"thread_ns":thread_end-thread_start,
            "decode_calls":actual,"internal_work_calls":internal}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--vm",type=int,choices=(0,1),required=True)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--duplicate",type=Path,required=True)
    parser.add_argument("--candidate",type=Path,required=True)
    parser.add_argument("--changed-core",type=Path,required=True)
    parser.add_argument("--base-sha",required=True)
    parser.add_argument("--candidate-sha",required=True)
    parser.add_argument("--changed-core-sha",required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--verification-output",type=Path,required=True)
    parser.add_argument("--verify-only",action="store_true")
    opt=parser.parse_args()
    if opt.candidate_sha!=opt.base_sha or opt.changed_core_sha==opt.base_sha:
        raise RuntimeError("required identical revision and distinct changed core identities")
    libs=[Library(path,sha) for path,sha in (
        (opt.base,opt.base_sha),(opt.duplicate,opt.base_sha),
        (opt.candidate,opt.candidate_sha),(opt.changed_core,opt.changed_core_sha))]
    if len({x.address for x in libs})!=4 or len({
        (x.path.stat().st_dev,x.path.stat().st_ino) for x in libs})!=4:
        raise RuntimeError("four independently mapped module instances required")
    if opt.verification_output.exists():
        raise RuntimeError("verification receipt collision")
    receipt={"vm_slot":opt.vm,"mode":"verify-only" if opt.verify_only else "timed",
             "before":verification_snapshot(libs),"after":None}
    write_verification(opt.verification_output,receipt)
    if opt.verify_only:return
    allowed=os.sched_getaffinity(0)
    if not allowed:raise RuntimeError("no allowed CPU")
    cpu=min(allowed);os.sched_setaffinity(0,{cpu})
    if os.sched_getaffinity(0)!={cpu}:raise RuntimeError("CPU affinity pin failed")
    base,duplicate,candidate,changed=libs
    variants={"same_pointer":base,"duplicate":duplicate,"revision":candidate,
              "near":base,"subthreshold":base,"strong":base,"changed_core":changed}
    rows=[]
    with opt.output.open("x") as output:
        output.write(json.dumps({"vm_slot":opt.vm,"cpu":cpu,"allowed_cpus":sorted(allowed),
              "library_addresses":[x.address for x in libs],"base_sha":opt.base_sha,
              "candidate_sha":opt.candidate_sha,"changed_core_sha":opt.changed_core_sha})+"\n")
        output.flush()
        for lib in libs:
            for length in LENGTHS:
                for _ in range(2):
                    if lib.run(length,BATCHES[length],0)!=BATCHES[length]:
                        raise RuntimeError("warmup call mismatch")
        for block,contrast,direction,length,labels in plan.planned_blocks(opt.vm):
            samples=[]
            for label in labels:
                perturbed=plan.arm_is_perturbed(label,direction)
                lib=variants[contrast] if perturbed else base
                extra=plan.EXTRA_EVERY[contrast] if perturbed else 0
                expected,internal=plan.expected_counts(contrast,direction,length,label)
                samples.append(sample(lib,length,extra,expected,internal))
            row={"block":block,"contrast":contrast,"direction":direction,
                 "length":length,"labels":labels,"samples":samples}
            rows.append(row)
            output.write(json.dumps(row)+"\n");output.flush()
        if os.sched_getaffinity(0)!={cpu}:raise RuntimeError("affinity changed")
        receipt["after"]=verification_snapshot(libs)
        write_verification(opt.verification_output,receipt)
        output.write(json.dumps(plan.assess(opt.vm,rows))+"\n")


if __name__=="__main__":
    main()
