#!/usr/bin/env python3
"""Hosted same-binary order/queue control. Never qualifies the product."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import statistics
import sys
import time
from types import SimpleNamespace

import attest
import load_engine as le
import qualification_contract as qc
import qualify as q
import summarize

PRIOR_BINARY_SHA = "259bc40de25e0c92b202a232c58c87066b46fb982215c531938a40e9cbaa6c6c"
# Exact digest independently published in the previous hosted build attestation.
# Roles are aliases for the same baseline executable, not a candidate.
ROLE = {"baseline": "A1", "candidate": "A2"}
CODES = {"timeout", "upload_busy", "inference_timeout", "internal_error", "invalid_audio",
         "bad_request", "audio_too_large", "cancelled", "rate_limited", "model_not_ready",
         "service_unavailable", "pool_closed", "not_found"}
CLIENT_ERRORS = {"TimeoutError", "ConnectionRefusedError", "ConnectionResetError",
                 "BrokenPipeError", "HTTPException", "RemoteDisconnected", "JSONDecodeError"}


def exact_baseline_build(root):
    receipt, archive = attest.attest(root, "baseline")
    if receipt["binary_sha256"] != PRIOR_BINARY_SHA:
        raise ValueError("baseline binary is not byte-identical to previous hosted A arm")
    if receipt["rustc"] != qc.RUSTC or receipt["ort_archive_sha256"] != qc.ORT_SHA:
        raise ValueError("baseline compiler or runtime differs")
    return receipt, archive


def bind(args, root):
    receipt, archive = exact_baseline_build(root)
    if receipt != json.loads((root/"evidence/build-attestation.json").read_text()):
        raise ValueError("build identity changed")
    if archive.resolve() != args.ort.resolve():
        raise ValueError("ORT archive identity changed")
    if (args.model_dir/"manifest.toml").exists() or (args.model_dir/"v3_rnnt_encoder.onnx").exists():
        raise ValueError("custom model not admissible")
    model = {name: qc.verified(args.model_dir/name, sha) for name, sha in qc.MODEL_FILES.items()}
    cases, long_path = qc.verify_inputs(args.fixture_dir)
    he = qc.bind_baseline_he_geometry(args, cases)
    identity = {"build":receipt, "source":qc.verify_checkout(args.baseline_source, "baseline"),
                "models":model, "fixture_manifest_sha256":qc.FIXTURE_SHA,
                "human_manifest_sha256":qc.HUMAN_SHA, "long_input_sha256":qc.LONG_SHA,
                "baseline_he_geometry":he,
                "ffmpeg_sha256":qc.verified(args.ffmpeg,qc.FFMPEG_SHA),
                "ffprobe_sha256":qc.verified(args.ffprobe,qc.FFPROBE_SHA)}
    return identity,cases,long_path


def same_baseline_pair(case, a, b, oracle):
    """Diagnostic-only A/A reference equality and original baseline duration bound."""
    text = q.normalized(a.get("text",""))
    if not (a.get("status")==b.get("status")==200 and text and
            text==q.normalized(b.get("text","")) and qc.close(a.get("duration"),b.get("duration"))):
        return False
    if case["kind"]=="adts":
        permitted={case["baseline_native_he_geometry"]["output_samples"]/16000}
    else:
        permitted={oracle["frames"]/16000}
        if case["kind"]=="m4a":
            permitted.add(oracle["coded_frames"]/16000)
    return all(any(qc.close(r.get("duration"), target) for target in permitted) for r in (a,b))


def diagnostic_canary(args,cases,reference,out,cpus):
    """Same serial request/warmup/negative profile, but no Syom candidate oracle claim."""
    holder=args.out
    args.out=out
    servers={}
    expected={n:{} for n in qc.NAMES}
    results=[]
    negatives=[]
    try:
        for name in qc.NAMES:
            s=le.Server(name,args.baseline,args,"canary")
            servers[name]=s
            q.affinity_witness(s,cpus)
            q.require_ready(s)
            warm=q.text_call(s,Path(cases[0]["path"]).read_bytes())
            if warm.get("status")!=200:
                raise RuntimeError("canary warmup failed")
        for index,case in enumerate(cases):
            payload=Path(case["path"]).read_bytes()
            order=qc.NAMES if index%2==0 else tuple(reversed(qc.NAMES))
            responses={name:q.text_call(servers[name],payload) for name in order}
            for name,r in responses.items():
                expected[name][case["id"]]=q.expected_response(r)
            a,b=(responses[n] for n in qc.NAMES)
            results.append({"id":case["id"],"pass":same_baseline_pair(case,a,b,reference[case["id"]]),
                            "timing":{ROLE[n]:responses[n]["wall_ms"] for n in qc.NAMES}})
        data=Path(next(c for c in cases if c["kind"]=="m4a")["path"]).read_bytes()
        for label,payload in (("garbage",b"not an audio recording"),("truncated-m4a",data[:-32])):
            statuses={ROLE[n]:q.text_call(servers[n],payload)["status"] for n in qc.NAMES}
            a,b=statuses.values()
            negatives.append({"id":label,"statuses":statuses,"pass":a==b and 400<=a<500})
        peaks={}
        for name,s in servers.items():
            s.metrics("final")
            q.require_ready(s)
            peaks[ROLE[name]]=int(q.rss(s.proc.pid)["VmHWM"].split()[0])
        timing={}
        for name in ROLE.values():
            values=[r["timing"][name] for r in results]
            if not all(qc.finite_number(x) and x>0 for x in values):
                raise ValueError("invalid serial latency")
            timing[name]={k:q.percentile(values,p) for k,p in (("p95",.95),("p99",.99))}
        gates={"A_A_response_equality":len(results)==len(qc.CASE_IDS) and all(r["pass"] for r in results),
               "negative":len(negatives)==2 and all(r["pass"] for r in negatives),
               "health_after":True,
               "p95":timing["A2"]["p95"]<=timing["A1"]["p95"]*qc.CANARY_THRESHOLDS["max_latency_ratio"],
               "p99":timing["A2"]["p99"]<=timing["A1"]["p99"]*qc.CANARY_THRESHOLDS["max_latency_ratio"],
               "peak_rss":peaks["A2"]<=peaks["A1"]*qc.CANARY_THRESHOLDS["max_rss_ratio"]+qc.CANARY_THRESHOLDS["rss_slack_mib"]*1024}
    finally:
        for s in servers.values():
            s.close()
        args.out=holder
    gates["clean_shutdown"]=len(servers)==2 and all(s.record["clean_shutdown"] for s in servers.values())
    return expected,{"gates":gates,"observed_count":len(results),"failed_ids":[r["id"] for r in results if not r["pass"]],
                     "negative":negatives,"timing_ms":timing,"peak_rss_kib":peaks}


def safe_response(row):
    """Allowlisted status/code only, not arbitrary body, paths, or error messages."""
    status=row.get("status")
    code=row.get("code")
    error=row.get("error")
    return {"status":status if type(status) is int and 100<=status<=599 else None,
            "code":None if code is None else code if isinstance(code,str) and code in CODES else "unknown",
            "client_error":None if error is None else error if isinstance(error,str) and error in CLIENT_ERRORS else "unknown",
            "retry_after_present":row.get("retry_after") is not None,
            "wall_ms":row.get("wall_ms") if qc.finite_number(row.get("wall_ms")) else None}


@contextmanager
def observe_fault(server,clock):
    """Instrument only existing fault calls, without an added occupancy probe."""
    original_post,original_request,original_wait=le.post,le.request,server.wait
    record={"job_submit":None,"first_busy_observation":None,"queue_requests":[],
            "first_done_observation":None,"first_available_after_done":None}
    polling=False

    def request(url,data=None,timeout=120):
        nonlocal polling
        is_submit=url.endswith("/v1/jobs") and data is not None
        is_poll="/v1/jobs/" in url and not url.endswith("/result") and data is None
        began=clock()
        status,body,ms=original_request(url,data,timeout)
        ended=clock()
        if is_submit:
            record["job_submit"]={"start_s":began,"end_s":ended,"status":status,
                                  "job_id_present":isinstance(body.get("job_id"),str)}
        if is_poll:
            polling=True
            if body.get("status")=="done" and record["first_done_observation"] is None:
                record["first_done_observation"]={"start_s":began,"end_s":ended,"status":status}
        return status,body,ms

    def wait(predicate,seconds=30):
        began=clock()
        result=original_wait(predicate,seconds)
        ended=clock()
        if record["job_submit"] is not None:
            if result.get("pool_available")==0 and record["first_busy_observation"] is None:
                record["first_busy_observation"]={"start_s":began,"end_s":ended,"pool_available":0}
            if (record["first_done_observation"] is not None and result.get("pool_available")==server.pool
                    and record["first_available_after_done"] is None):
                record["first_available_after_done"]={"start_s":began,"end_s":ended,"pool_available":server.pool}
        return result

    def post(port,payload,timeout=90):
        tracked=record["first_busy_observation"] is not None and not polling
        began=clock()
        response=original_post(port,payload,timeout)
        if tracked:
            record["queue_requests"].append({"index":len(record["queue_requests"])+1,
                                              "start_s":began,"end_s":clock(),**safe_response(response)})
        return response

    le.request,le.post,server.wait=request,post,wait
    try:
        yield record
    finally:
        le.request,le.post,server.wait=original_request,original_post,original_wait
        # Actual slot acquire/release times are interval-censored, not precise
        # observations. No extra requests were sent to narrow this bracket.
        busy=record["first_busy_observation"]
        available=record["first_available_after_done"]
        record["release_bracket_s"]=[busy["start_s"],available["end_s"]] if busy and available else None
        record["precise_slot_release_observed"]=False


def process_cpu(pid):
    """Read Linux cumulative counters, never publish process names or paths."""
    try:
        tail=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        status=Path(f"/proc/{pid}/status").read_text().splitlines()
        counters={k:int(v.strip()) for line in status if ":" in line for k,v in [line.split(":",1)]
                  if k in ("voluntary_ctxt_switches","nonvoluntary_ctxt_switches")}
        return {"user_ticks":int(tail[11]),"system_ticks":int(tail[12]),**counters}
    except (OSError,ValueError,IndexError):
        return None


def cgroup_cpu():
    try:
        rel=next(x.split(":",2)[2] for x in Path("/proc/self/cgroup").read_text().splitlines() if x.startswith("0::"))
        path=Path("/sys/fs/cgroup")/rel.lstrip("/")/"cpu.stat"
        allowed={"usage_usec","user_usec","system_usec","nr_periods","nr_throttled","throttled_usec"}
        return {k:int(v) for line in path.read_text().splitlines() for k,v in [line.split()] if k in allowed}
    except (OSError,ValueError,StopIteration):
        return None


def counter_delta(a,b):
    if a is None or b is None or set(a)!=set(b):
        return None
    d={k:b[k]-a[k] for k in a}
    return d if all(v>=0 for v in d.values()) else None


def cpu_context(before,after):
    result={}
    for cpu,a in before["cpu"].items():
        d=[y-x for x,y in zip(a,after["cpu"][cpu])]
        total=sum(d)
        if total<=0 or any(v<0 for v in d):
            raise ValueError("invalid CPU counters")
        result[str(cpu)]={"busy_percent":(total-d[3]-d[4])*100/total,
                          "steal_percent":d[7]*100/total}
    return {"logical_cpus":result,"psi_avg10_before":before["psi_avg10"],"psi_avg10_after":after["psi_avg10"]}


def stage_summary(data):
    """Only numbers from already enabled info-level stage logs; no log text."""
    text=re.sub(rb"\x1b\[[0-9;]*m",b"",data)
    result={}
    for stage in (b"encoder_inference",b"greedy_decode"):
        values=[]
        for line in text.splitlines():
            if stage in line:
                matches=re.findall(rb"elapsed_ms[=: ]+([0-9]+)",line)
                if len(matches)==1:
                    values.append(int(matches[0]))
        result[stage.decode()]={"count":len(values),"p95_ms":q.percentile(values,.95) if values else None,
                               "p99_ms":q.percentile(values,.99) if values else None}
    return result


def diagnostic_load(args,cases,long_path,expected,out,cpus,observe):
    """Original burst/fault bodies and gates, with passive per-wave observations."""
    holder=args.out
    args.out=out
    args.upload_admission=True
    owned=[]
    servers={}
    instances={}
    observations=[]
    log_windows=[]
    faults={}
    gates={}
    origin=time.monotonic()
    clock=lambda:time.monotonic()-origin
    last={}
    short_case=next(c for c in cases if c["kind"]=="m4a")
    short=Path(short_case["path"]).read_bytes()
    short_id=short_case["id"]
    long=Path(long_path).read_bytes()
    try:
        for name in qc.NAMES:
            s=le.Server(name,args.baseline,args,"load")
            owned.append(s)
            servers[name]=s
            instances["load-"+name]=s.record
            q.affinity_witness(s,cpus)
            s.record["health_before"]=q.require_ready(s)
            warm=[le.post(s.port,short) for _ in range(4)]
            last[name]=clock()
            s.record["warmup"]=warm
            s.record["bursts"]=[]
            if not all(le.matches(r,expected[name][short_id]) for r in warm):
                raise RuntimeError("warmup differs from A/A response reference")
        for wave,concurrency in enumerate(qc.SCHEDULE,1):
            order=qc.NAMES if wave%2 else tuple(reversed(qc.NAMES))
            for position,name in enumerate(order,1):
                s=servers[name]
                before=q.cpu_snapshot(observe)
                proc_before={ROLE[n]:process_cpu(servers[n].proc.pid) for n in qc.NAMES}
                cg_before=cgroup_cpu()
                log_path=s.out/"server.log"
                log_before=log_path.stat().st_size
                started=clock()
                idle=started-last[name]
                row=le.burst(s,cases,expected[name],concurrency)
                ended=clock()
                log_after=log_path.stat().st_size
                log_windows.append((log_path,log_before,log_after))
                last[name]=ended
                s.record["bursts"].append(row)
                after=q.cpu_snapshot(observe)
                proc_after={ROLE[n]:process_cpu(servers[n].proc.pid) for n in qc.NAMES}
                cg_after=cgroup_cpu()
                observations.append({"wave":wave,"position":position,"role":ROLE[name],
                    "concurrency":concurrency,"start_s":started,"end_s":ended,"idle_since_prior_arm_s":idle,
                    **cpu_context(before,after),"process_cpu_delta":{n:counter_delta(proc_before[n],proc_after[n]) for n in ROLE.values()},
                    "cgroup_cpu_delta":counter_delta(cg_before,cg_after)})
        for s in servers.values():
            s.metrics("final")
            s.record["peak_rss_kib"]=max(le.memory_kib(m) for m in s.record["memory_samples"])
            s.close()
        # Parse after all timed bursts; do not add any I/O inside measured requests.
        for row,(log_path,begin,end) in zip(observations,log_windows):
            with log_path.open("rb") as stream:
                stream.seek(begin)
                row["existing_info_stage_logs"]=stage_summary(stream.read(end-begin))
        for profile in ("queue-cancel","watchdog"):
            for name in qc.NAMES:
                s=le.Server(name,args.baseline,args,profile)
                owned.append(s)
                instances[f"{profile}-{name}"]=s.record
                q.affinity_witness(s,cpus)
                s.record["health_before"]=q.require_ready(s)
                warm=le.post(s.port,short)
                if not le.matches(warm,expected[name][short_id]):
                    raise RuntimeError("fault warmup differs")
                if profile=="queue-cancel":
                    with observe_fault(s,clock) as observed:
                        result=le.faults(s,short,long,expected[name][short_id],False)
                    if len(observed["queue_requests"])!=len(result["queue_timeouts"]):
                        raise ValueError("queue call observer differs")
                    faults[ROLE[name]]=observed
                else:
                    result=le.faults(s,short,long,expected[name][short_id],True)
                s.record["faults"]=result
                s.close()
        gates=qc.load_gates(instances,expected)
    finally:
        for s in owned:
            s.close()
        args.out=holder
    raw={"gates":gates,"instances":instances,
         "pass":len(owned)==6 and all(s.record["clean_shutdown"] for s in owned) and all(gates.values())}
    aggregate=summarize.load_summary(raw,expected)
    # The existing summarizer exposes only allowlisted numerical aggregates.
    # Retain its original gate names and explicit alias mapping for auditability.
    return aggregate,observations,faults


def reproduction(aggregate):
    ratios=aggregate["wave_ratios"]
    second_first={}
    for key in ("p95_ms","p99_ms","client_p95_ms","client_p99_ms"):
        values=[r[key] if i%2==0 else 1/r[key] for i,r in enumerate(ratios)]
        second_first[key]={"ratios":values,"median":statistics.median(values),
                          "second_slower_count":sum(r>1 for r in values)}
    return {"second_first":second_first,
            "reproduced_all_seven_both_service_percentiles":all(second_first[k]["second_slower_count"]==7 for k in ("p95_ms","p99_ms")),
            "any_service_ratio_at_least_original_limit":any(r>=qc.THRESHOLDS["latency_ratio"]
                for k in ("p95_ms","p99_ms") for r in second_first[k]["ratios"])}


def main(root,registry):
    if os.environ.get("GITHUB_ACTIONS")!="true" or os.environ.get("GITHUB_RUN_ATTEMPT")!="1":
        raise RuntimeError("first hosted attempt only")
    root=root.resolve()
    out=root/"control-raw"
    out.mkdir()
    baseline=root/"baseline-target/release/gigastt"
    args=SimpleNamespace(out=out,baseline=baseline,candidate=baseline,baseline_source=root/"baseline",
        registry_source=registry.resolve(),fixture_dir=root/"fixtures",model_dir=root/"models",
        ffmpeg=root/"tools/ffmpeg",ffprobe=root/"tools/ffprobe",ort=Path((root/"ort-path").read_text().strip()),
        upload_admission=False,cpus="0-3")
    result={"scope":"same-byte A/A diagnostic only; never candidate acceptance","qualified":False,
            "roles":ROLE,"control_completed":False,"stage":"binding",
            "schedule":list(qc.SCHEDULE),"thresholds":qc.THRESHOLDS,
            "runner":{"image_os":os.getenv("ImageOS"),"image_version":os.getenv("ImageVersion"),
                      "run_id":os.getenv("GITHUB_RUN_ID"),"run_attempt":os.getenv("GITHUB_RUN_ATTEMPT"),
                      "workflow_commit":os.getenv("GITHUB_SHA")}}
    try:
        identity,cases,long_path=bind(args,root)
        # HE witness includes only pinned hashes/geometry; do not export paths.
        result["build"]=identity["build"]
        result["stage"]="oracle"
        oracles=q.make_oracles(args,cases,out/"geometry")
        cpus,observe=q.hosted_affinity(args,out)
        reference=q.reference_asr(args,cases,oracles,out/"independent-reference",cpus)
        result["stage"]="canary-preflight"
        q.preflight(cpus,observe,out,"canary")
        result["stage"]="canary"
        expected,result["canary"]=diagnostic_canary(args,cases,reference,out/"canary",cpus)
        if not all(result["canary"]["gates"].values()):
            raise RuntimeError("A/A serial reference or original canary resource gate failed")
        result["stage"]="load-preflight"
        if bind(args,root)[0]!=identity:
            raise RuntimeError("binding changed")
        q.preflight(cpus,observe,out,"load")
        result["stage"]="load"
        result["load"],result["absolute_wave_order"],result["queue_observations"]=diagnostic_load(
            args,cases,long_path,expected,out/"load",cpus,observe)
        if bind(args,root)[0]!=identity:
            raise RuntimeError("binding changed after control")
        result["reproduction"]=reproduction(result["load"])
        result["control_completed"]=True
        result["stage"]="complete"
    except Exception as error:
        result["failure_kind"]=type(error).__name__
        # Full exception stays in private log; no raw log uploaded.
        raise
    finally:
        for label in ("canary","load"):
            path=out/f"{label}-preflight.json"
            if path.is_file():
                result[label+"_preflight"]=summarize.preflight_summary(json.loads(path.read_text()))
        with (root/"evidence/order-control.json").open("x") as stream:
            json.dump(result,stream,indent=2,allow_nan=False)
            stream.write("\n")
    # Green only if the original load thresholds happened to pass. In either
    # case control_completed records execution, never candidate qualification.
    return 0 if result["control_completed"] and result["load"]["pass"] else 1


if __name__=="__main__":
    raise SystemExit(main(Path(sys.argv[1]),Path(sys.argv[2])))
