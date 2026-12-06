#!/usr/bin/env python3
"""Prospective Syom AAC HTTP qualification, private diagnostic only."""
import argparse
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import time

from historical_io import digest, normalized, percentile, request, rss
from load_engine import Server, burst, faults
from qualification_contract import (
    CASE_IDS, CANARY_THRESHOLDS, NAMES, SCHEDULE, THRESHOLDS, finite_number,
    load_gates, m4a_geometry, quality_gate, verify_binding,
)


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n")


def invoke(out,label,args):
    argv=[str(x) for x in args]
    proc=subprocess.run(argv,capture_output=True,timeout=90)
    (out/f"{label}.stderr").write_bytes(proc.stderr)
    write_json(out/f"{label}.command.json",{"argv":argv,"exit_code":proc.returncode})
    proc.check_returncode()
    return proc.stdout


def pcm_frames(raw):
    if not raw or len(raw)%4 or len(raw)>16_000*4*12: raise ValueError("invalid f32 PCM byte geometry")
    if not all(math.isfinite(v[0]) for v in struct.iter_unpack("<f",raw)):
        raise ValueError("non-finite oracle PCM")
    return len(raw)//4


def make_oracles(args,cases,out):
    """Independent FFmpeg decoding plus exact source/movie/media-clock proof.

    ADTS has no edit list. Do not use ffprobe's estimated bitrate-based
    duration; derive presentation from decoded full PCM instead.
    """
    out.mkdir()
    oracles={}
    for case in cases:
        cid=case["id"]; path=Path(case["path"])
        if case["kind"]=="wav":
            oracles[cid]={"wav_path":path,"frames":case["frames"],"coded_frames":case["frames"],
                          "sha256":digest(path),"source_sha256":digest(path),"kind":"source_wav"}
            continue
        probe=invoke(out,cid+"-probe",[args.ffprobe,"-v","error","-select_streams","a:0","-show_entries","stream=codec_name,profile,sample_rate,channels,duration_ts,time_base:format=duration","-of","json",path])
        info=json.loads(probe); write_json(out/f"{cid}.probe.json",info)
        stream=info["streams"][0]
        if stream["codec_name"]!="aac":raise ValueError("oracle input is not AAC")
        command=[args.ffmpeg,"-nostdin","-v","error","-i",path,"-map","0:a:0"]
        output=["-ar","16000","-ac","1","-f","f32le","pipe:1"]
        full=invoke(out,cid+"-full",command+output); full_frames=pcm_frames(full)
        if case["kind"]=="m4a":
            if (stream["profile"],stream["sample_rate"],stream["channels"])!=("LC","16000",1):
                raise ValueError("unexpected LC transport geometry")
            geometry=m4a_geometry(path,case["frames"])
            frames=geometry["presentation_frames"]
            if Fraction(stream["duration_ts"])*Fraction(stream["time_base"])*16000!=geometry["rounded_movie_frames"]:
                raise ValueError("independent ffprobe clock does not match movie presentation")
            trimmed=invoke(out,cid+"-trimmed",command+["-af",f"atrim=end_sample={frames}"]+output)
            if pcm_frames(trimmed)!=frames or full[:len(trimmed)]!=trimmed:
                raise ValueError("FFmpeg presentation is not an exact full-decode prefix")
            if full_frames<frames:raise ValueError("FFmpeg omitted presentation samples")
            pcm=trimmed
        else:
            profile="HE-AAC" if cid.endswith("-he1") else "HE-AACv2"
            if (stream["profile"],stream["sample_rate"],stream["channels"])!=(profile,"48000",2):
                raise ValueError("unexpected HE transport geometry")
            frames=full_frames
            native=case["baseline_native_he_geometry"]
            # The sealed HE stream has a pinned 24 kHz LC core and a 48 kHz
            # SBR presentation stream, with two presentation samples per core
            # sample. Independently bound core packet geometry must agree with
            # the full FFmpeg presentation count within one 16k sample.
            presentation=Fraction(native["native_samples"]*2*16000,48000)
            if abs(presentation-frames)>1:
                raise ValueError("FFmpeg HE presentation omitted or added source samples")
            geometry={"presentation_frames":frames,"coded_frames":frames,
                      "baseline_native_he_geometry":native,
                      "unrounded_presentation_frames":str(presentation)}
            pcm=full
        raw=out/f"{cid}.f32";raw.write_bytes(pcm)
        wav=out/f"{cid}.presentation.wav"
        invoke(out,cid+"-wav",[args.ffmpeg,"-nostdin","-v","error","-n","-f","f32le","-ar","16000","-ac","1","-i",raw,"-c:a","pcm_f32le",wav])
        # Ensure the canonical WAV contains exactly the independent PCM bytes.
        check=invoke(out,cid+"-wav-verify",[args.ffmpeg,"-nostdin","-v","error","-i",wav,"-map","0:a:0",*output])
        if check!=pcm:raise ValueError("canonical reference WAV changed bytes")
        oracles[cid]={"wav_path":wav,"frames":frames,"coded_frames":geometry["coded_frames"],
                      "sha256":digest(wav),"source_sha256":case["sha256"],"kind":"ffmpeg_presentation",
                      "full_frames":full_frames,"full_pcm_sha256":hashlib.sha256(full).hexdigest(),
                      "presentation_pcm_sha256":hashlib.sha256(pcm).hexdigest(),
                      "geometry":geometry}
    write_json(out/"oracle-geometry.json",{cid:{**r,"wav_path":str(r["wav_path"])} for cid,r in oracles.items()})
    return oracles


def parse_cpu_list(value):
    found=[]
    for item in value.split(","):
        ends=item.split("-")
        if len(ends)==1:found.append(int(item))
        elif len(ends)==2:found.extend(range(int(ends[0]),int(ends[1])+1))
        else:raise ValueError("invalid CPU list")
    if len(set(found))!=len(found) or not found or min(found)<0:raise ValueError("invalid CPU set")
    return sorted(found)


def cpu_snapshot(cpus):
    counters={}
    for row in Path("/proc/stat").read_text().splitlines():
        parts=row.split()
        name=parts[0] if parts else ""
        if name.startswith("cpu") and name[3:].isdigit() and int(name[3:]) in cpus:
            counters[int(name[3:])]=list(map(int,parts[1:9]))
    if set(counters)!=set(cpus):raise ValueError("missing CPU counters")
    psi=Path("/proc/pressure/cpu").read_text()
    avg10=float(psi.splitlines()[0].split("avg10=")[1].split()[0])
    return {"cpu":counters,"psi_avg10":avg10,"psi":psi,"monotonic":time.monotonic(),
            "loadavg":Path("/proc/loadavg").read_text().strip()}


def preflight(cpus,observe,out,label):
    """Original <=3, 10s quiet checks; no timing arm on failure."""
    samples=[]
    for _ in range(3):
        a=cpu_snapshot(observe);time.sleep(10);b=cpu_snapshot(observe)
        busy={}
        for cpu in observe:
            delta=[y-x for x,y in zip(a["cpu"][cpu],b["cpu"][cpu])]
            total=sum(delta)
            if total<=0 or any(x<0 for x in delta):raise ValueError("invalid CPU deltas")
            # Linux idle + iowait; steal deliberately counts as busy/unavailable.
            busy[cpu]=(total-delta[3]-delta[4])*100/total
        sample={"before":a,"after":b,"busy_percent":busy,
                "pass":max(busy.values())<10 and b["psi_avg10"]<1}
        samples.append(sample);write_json(out/f"{label}-preflight.json",samples)
        if sample["pass"]:return
    raise RuntimeError(f"{label}: original quiet-host gate not met; no timing arm executed")


def hosted_affinity(args,out):
    if os.environ.get("GITHUB_ACTIONS")!="true":
        raise RuntimeError("hosted mode requires a standard GitHub Actions Linux job")
    cpus=parse_cpu_list(args.cpus) if args.cpus else []
    available=set(os.sched_getaffinity(0))
    if len(cpus)!=4 or not set(cpus)<=available:
        raise ValueError("predeclare exactly four available logical CPUs")
    topology={}
    for cpu in cpus:
        base=Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        topology[cpu]={"siblings":parse_cpu_list((base/"thread_siblings_list").read_text().strip()),
                       "core_id":(base/"core_id").read_text().strip(),
                       "package":(base/"physical_package_id").read_text().strip()}
    observe=sorted({s for item in topology.values() for s in item["siblings"]})
    write_json(out/"cpu-topology.json",{"requested":cpus,"initial_affinity":sorted(available),
        "observed":observe,"topology":topology,"physical_host_isolation_claimed":False})
    os.sched_setaffinity(0,set(cpus))
    if sorted(os.sched_getaffinity(0))!=cpus:raise ValueError("failed to set selected CPU affinity")
    return cpus,observe


def affinity_witness(server,cpus):
    actual=sorted(os.sched_getaffinity(server.proc.pid))
    if cpus is not None and actual!=cpus:raise ValueError("server affinity not identical to selected CPU set")
    server.record["affinity"]=actual


def text_call(server,payload):
    status,body,ms=request(f"http://127.0.0.1:{server.port}/v1/transcribe",payload)
    return {"status":status,"text":body.get("text",""),"duration":body.get("duration"),"wall_ms":ms}


def redact(response):
    text=normalized(response.get("text",""))
    return {**{k:v for k,v in response.items() if k!="text"},"text_sha256":hashlib.sha256(text.encode()).hexdigest(),"word_count":len(text.split())}


def expected_response(response):
    value=redact(response)
    return {k:value[k] for k in ("text_sha256","duration","word_count")}


def require_ready(server):
    value=server.ready()
    if value.get("model")!="gigaam-v3-rnnt":
        raise ValueError("server did not report the pinned legacy RNNT family")
    return value


def reference_asr(args,cases,oracles,out,cpus):
    """Canonical WAVs recognized by BASELINE, never candidate AAC decoder."""
    holder=args.out;args.out=out
    server=None
    observations={}
    try:
        server=Server("baseline",args.baseline,args,"canary")
        affinity_witness(server,cpus);require_ready(server)
        for case in cases:
            cid=case["id"];item=oracles[cid]
            response=text_call(server,Path(item["wav_path"]).read_bytes())
            observations[cid]={**response,"frames":item["frames"],"coded_frames":item["coded_frames"]}
            if response["status"]!=200:raise RuntimeError(f"independent reference {cid} failed")
    finally:
        if server is not None:
            server.close()
            write_json(out/"server.json",server.record)
            write_json(out/"observations.json",{cid:redact(r) for cid,r in observations.items()})
        args.out=holder
    if not server.record["clean_shutdown"]:raise RuntimeError("reference server did not shut down cleanly")
    return observations


def canary(args,cases,oracles,out,cpus):
    """Original serial pair geometry; quality admissibility derived separately."""
    holder=args.out;args.out=out
    servers={};rows=[];negative=[];expected={n:{} for n in NAMES}
    result={"thresholds":CANARY_THRESHOLDS,"cases":rows,"negative":negative,"instances":{},"gates":{}}
    try:
        for name in NAMES:
            server=Server(name,getattr(args,name),args,"canary")
            servers[name]=server;result["instances"][name]=server.record
            affinity_witness(server,cpus);server.record["health_before"]=require_ready(server)
            warmup=text_call(server,Path(cases[0]["path"]).read_bytes())
            server.record["warmup"]=redact(warmup)
            if warmup["status"]!=200:raise RuntimeError(f"{name} canary warmup failed")
        for index,case in enumerate(cases):
            payload=Path(case["path"]).read_bytes();responses={}
            for name in (NAMES if index%2==0 else tuple(reversed(NAMES))):
                response=text_call(servers[name],payload)
                responses[name]=response;expected[name][case["id"]]=expected_response(response)
            oracle=oracles[case["id"]]
            quality=quality_gate(case,responses["baseline"],responses["candidate"],oracle)
            rows.append({"id":case["id"],"kind":case["kind"],"sha256":case["sha256"],"responses":{name:redact(r) for name,r in responses.items()},"oracle":redact(oracle),"quality":quality})
        m4a=next(c for c in cases if c["kind"]=="m4a")
        data=Path(m4a["path"]).read_bytes()
        for label,payload in (("garbage",b"not an audio recording"),("truncated-m4a",data[:-32])):
            statuses={}
            for name in NAMES:
                response=text_call(servers[name],payload)
                statuses[name]=redact(response)
            a,b=(statuses[name]["status"] for name in NAMES)
            negative.append({"id":label,"responses":statuses,"pass":a==b and 400<=a<500})
        for name,server in servers.items():
            server.metrics("final");server.record["health_after"]=require_ready(server)
            server.record["final_memory"]=rss(server.proc.pid)
            values=[r["responses"][name]["wall_ms"] for r in rows]
            if not all(finite_number(x) and x>0 for x in values):raise ValueError("invalid canary latency")
            server.record["timing_ms"]={k:percentile(values,q) for k,q in (("median",.5),("p95",.95),("p99",.99))}
        base,cand=(servers[n].record for n in NAMES)
        peak=lambda i:int(i["final_memory"]["VmHWM"].split()[0])
        gates={"quality":len(rows)==len(CASE_IDS) and all(r["quality"]["pass"] for r in rows),
               "negative":len(negative)==2 and all(r["pass"] for r in negative),
               "health_after":True,
               "p95":cand["timing_ms"]["p95"]<=base["timing_ms"]["p95"]*1.5,
               "p99":cand["timing_ms"]["p99"]<=base["timing_ms"]["p99"]*1.5,
               "peak_rss":peak(cand)<=peak(base)*1.25+32*1024}
        result["gates"]=gates
    finally:
        for server in servers.values():server.close()
        result["gates"]["clean_shutdown"]=len(servers)==2 and all(s.record["clean_shutdown"] for s in servers.values())
        result["expected"]=expected;write_json(out/"result.json",result)
        args.out=holder
    return result


def run_load(args,cases,long_path,expected,out,cpus,observe):
    """Unchanged original 7 alternating bursts, then queue and watchdog faults."""
    holder=args.out;args.out=out;args.upload_admission=True
    servers={};owned=[];instances={};gates={}
    result={"thresholds":THRESHOLDS,"schedule":SCHEDULE,"instances":instances,"gates":gates,"pass":False}
    short=Path(next(c["path"] for c in cases if c["kind"]=="m4a")).read_bytes()
    short_id=next(c["id"] for c in cases if c["kind"]=="m4a")
    long=Path(long_path).read_bytes()
    try:
        from load_engine import post,matches,memory_kib
        for name in NAMES:
            server=Server(name,getattr(args,name),args,"load")
            owned.append(server);servers[name]=server;instances[f"load-{name}"]=server.record
            affinity_witness(server,cpus);server.record["health_before"]=require_ready(server)
            warmup=[post(server.port,short) for _ in range(4)]
            server.record["warmup"]=warmup;server.record["bursts"]=[]
            if not all(matches(r,expected[name][short_id]) for r in warmup):raise RuntimeError(f"{name} warmup differs from qualified reference")
        for wave,concurrency in enumerate(SCHEDULE):
            order=NAMES if wave%2==0 else tuple(reversed(NAMES))
            for name in order:
                before=cpu_snapshot(observe)
                row=burst(servers[name],cases,expected[name],concurrency)
                row["telemetry_before"]=before;row["telemetry_after"]=cpu_snapshot(observe)
                servers[name].record["bursts"].append(row)
        for server in servers.values():
            server.metrics("final")
            server.record["peak_rss_kib"]=max(memory_kib(m) for m in server.record["memory_samples"])
            server.close()
        for profile in ("queue-cancel","watchdog"):
            for name in NAMES:
                server=Server(name,getattr(args,name),args,profile)
                owned.append(server);instances[f"{profile}-{name}"]=server.record
                affinity_witness(server,cpus);server.record["health_before"]=require_ready(server)
                warmup=post(server.port,short)
                if not matches(warmup,expected[name][short_id]):raise RuntimeError(f"{profile}-{name} warmup failed")
                server.record["faults"]=faults(server,short,long,expected[name][short_id],profile=="watchdog")
                server.close()
        result["gates"]=load_gates(instances,expected)
        result["pass"]=all(result["gates"].values())
    finally:
        for server in owned:server.close()
        result["pass"] &= len(owned)==6 and all(s.record["clean_shutdown"] for s in owned)
        write_json(out/"result.json",result);args.out=holder
    return result


def arguments():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("baseline","candidate","baseline-source","candidate-source","registry-source","model-dir","ort","fixture-dir","ffmpeg","ffprobe","build-attestation","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("baseline-sha256","candidate-sha256","build-attestation-sha256"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--mode",choices=("correctness","hosted"),required=True)
    parser.add_argument("--cpus",help="Exactly four predeclared logical CPUs in hosted mode")
    args=parser.parse_args()
    for field in ("baseline","candidate","baseline_source","candidate_source","registry_source","model_dir","ort","fixture_dir","ffmpeg","ffprobe","build_attestation","out"):
        setattr(args,field,getattr(args,field).resolve())
    args.upload_admission=False
    return args


def main():
    args=arguments()
    if args.out.exists():raise SystemExit("output directory already exists; refuse rerun or overwrite")
    args.out.mkdir()
    result={"mode":args.mode,"qualified":False,"correctness":False,"stage":"binding"}
    try:
        identity,cases,long_path=verify_binding(args)
        result["identity"]=identity;write_json(args.out/"binding.json",identity)
        result["stage"]="oracle-geometry"
        oracles=make_oracles(args,cases,args.out/"geometry")
        cpus=observe=None
        if args.mode=="hosted":cpus,observe=hosted_affinity(args,args.out)
        result["stage"]="oracle-asr"
        reference=reference_asr(args,cases,oracles,args.out/"independent-reference",cpus)
        if args.mode=="hosted":
            result["stage"]="canary-preflight";preflight(cpus,observe,args.out,"canary")
        result["stage"]="canary"
        recorded=canary(args,cases,reference,args.out/"canary",cpus)
        gates=recorded["gates"]
        result["correctness"]=all(gates[k] for k in ("quality","negative","health_after","clean_shutdown"))
        result["canary_resource_gates"]={k:gates[k] for k in ("p95","p99","peak_rss")}
        if not result["correctness"]:raise RuntimeError("prospective correctness prerequisite failed")
        result["stage"]="reference-rebind"
        if verify_binding(args)[0]!=identity:raise RuntimeError("input/build binding changed")
        reference_pin= {"identity":identity,"expected":recorded["expected"],"canary_sha256":digest(args.out/"canary/result.json"),
                        "scope":"hosted" if args.mode=="hosted" else "correctness-only"}
        write_json(args.out/"reference.json",reference_pin)
        if args.mode=="correctness":
            result["stage"]="complete-correctness-only";result["load"]="not-run"
            result["numeric_canary_qualification"]="not-qualified-on-local-host"
        else:
            if not all(result["canary_resource_gates"].values()):raise RuntimeError("hosted canary resource gate failed")
            result["stage"]="load-preflight";preflight(cpus,observe,args.out,"load")
            result["stage"]="load"
            if verify_binding(args)[0]!=identity:raise RuntimeError("input/build binding changed before load")
            # Reference is formed in THIS invocation; no prior result can be
            # imported to bypass hosted correctness and resource prerequisites.
            data=run_load(args,cases,long_path,reference_pin["expected"],args.out/"load",cpus,observe)
            result["load_gates"]=data["gates"]
            result["qualified"]=data["pass"]
            if not result["qualified"]:raise RuntimeError("one or more fixed hosted load/fault gates failed")
            result["stage"]="complete"
        if verify_binding(args)[0]!=identity:raise RuntimeError("input/build binding changed after campaign")
    except Exception as error:
        result["failure"]=f"{type(error).__name__}: {error}"
        result["qualified"]=False
    finally:
        write_json(args.out/"summary.json",result)
    return int(bool(result.get("failure")) or (args.mode=="hosted" and not result["qualified"]))


if __name__=="__main__":raise SystemExit(main())
