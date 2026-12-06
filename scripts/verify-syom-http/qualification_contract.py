"""Prospective AAC fixture/build and result contracts (no network or inference)."""
from fractions import Fraction
import json
import math
import re
import subprocess
from pathlib import Path
import wave

from historical_io import digest, normalized, percentile
from original_mp4_clocks import parse_clocks
from baseline_he_witness import report as baseline_he_report, FIXTURE_HASHES as HE_HASHES

BASE_COMMIT="648122b47ffc5cb29c142c621b8619bd66174357"
CANDIDATE_COMMIT="60358a2fdbc6b8ae9958af18bf227f0ed4b1b6f4"
SOURCE_IDENTITIES={
    "baseline":{"source_commit":BASE_COMMIT,"source_tree":"0a98d6e5dd5451e53258bb4ea030bb9bf4768034",
                "cargo_lock_sha256":"082686628545335df42d8d6d3c2fb689ca4026a5915b6db75bf7058d7bafd61b"},
    "candidate":{"source_commit":CANDIDATE_COMMIT,"source_tree":"a4af8d87dc4fbccfb7e56435f2dff597002786cb",
                 "cargo_lock_sha256":"47433482232d1c63beab90298fcab34a3adf8ce06f61668ccb82344bec8a8826"},
}
RUSTC="rustc 1.98.1 (48a229cea 2026-09-01)\nbinary: rustc\ncommit-hash: 48a229ceaefd4985c50990b14116b6d856af0985\ncommit-date: 2026-09-01\nhost: x86_64-unknown-linux-gnu\nrelease: 1.98.1\nLLVM version: 22.1.8"
SCHEDULE=(1,2,4,8,8,8,8)
NAMES=("baseline","candidate")
MODEL_FILES={
    "v3_rnnt_encoder_int8.onnx":"1d5a6f580b692e38ba35ed98d0f54648808f27b0a147dc11bd8978c15dc1a18f",
    "v3_rnnt_decoder.onnx":"443c3b7bd42b453611618135d6b1e7d9467e5dd97c8a68501da4aa355750c0da",
    "v3_rnnt_joint.onnx":"fd1d02f45c2ad3d6b67cc149811ad794ab4b020ed49a0a9e2790a8619d1cddd8",
    "v3_vocab.txt":"a9143c30844d3c0bee3e9e927e4084774eb1b9eeaafc473b2c4521e4911a7c07",
}
# Current ort-sys 2.0.0-rc.15 CPU-only static ORT 1.31.0 archive. This
# differs from the older 0.10.1 campaign and is not historical replay.
ORT_SHA="184360cecb39400bc59f98269ed179f4925bf75dd11be084604f4070edbf1493"
FFMPEG_SHA="e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
FFPROBE_SHA="4f231a1960d83e403d08f7971e271707bec278a9ae18e21b8b5b03186668450d"
FIXTURE_SHA="4702fc7d57adf609a0fdd5f7b8f964a2ad1dc638bfacc712f5bca654a5eff395"
HUMAN_SHA="c10bf6a8c6b5617cb74519857d0cd48ec2e23850daed751f9164a8413afb9015"
LONG_SHA="63255246e9c0aa29a57eb30ae6fd23f7013f7a0c51c8e64403813406db778f96"
CASE_IDS=tuple(f"golos_{i:02d}-{suffix}" for i in range(15) for suffix in ("wav","aac"))+("golos_00-he1","golos_00-he2")
TOLERANCE=Fraction(1,16000)
THRESHOLDS={"latency_ratio":1.5,"peak_rss_ratio":1.25,"rss_slack_mib":32,"steady_growth_mib":64,"cancel_recovery_secs":30}
CANARY_THRESHOLDS={"max_latency_ratio":1.5,"max_rss_ratio":1.25,"rss_slack_mib":32}


def finite_number(value):
    return type(value) in (int,float) and math.isfinite(value)


def close(a,b):
    return finite_number(a) and finite_number(b) and abs(Fraction(str(a))-Fraction(str(b)))<=TOLERANCE


def verified(path,expected):
    path=Path(path)
    if not isinstance(expected,str) or not re.fullmatch(r"[0-9a-f]{64}",expected):
        raise ValueError("invalid SHA-256 pin")
    if not path.is_file() or digest(path)!=expected:
        raise ValueError(f"missing or changed pinned file: {path}")
    return expected


def verify_inputs(root):
    root=Path(root).resolve()
    manifest=root/"http-manifest.json"
    verified(manifest,FIXTURE_SHA)
    rows=json.loads(manifest.read_text())
    if type(rows) is not list or tuple(r["id"] for r in rows)!=CASE_IDS:
        raise ValueError("all 32 sealed cases must appear once, in frozen order")
    human=root/"inputs/human-manifest.json"
    verified(human,HUMAN_SHA)
    refs=json.loads(human.read_text())
    by_name={r["filename"]:r["reference"] for r in refs}
    if len(refs)!=15 or len(by_name)!=15: raise ValueError("invalid human reference set")
    cases=[]
    for row in rows:
        stem,suffix=row["id"].rsplit("-",1)
        extension,kind={"wav":(".wav","wav"),"aac":(".m4a","m4a"),
                        "he1":("-he1.adts","adts"),"he2":("-he2.adts","adts")}[suffix]
        relative=f"inputs/{stem}{extension}"
        if row["path"]!=relative or row["kind"]!=kind: raise ValueError("unexpected sealed case path/kind")
        path=root/relative
        if path.resolve()!=path: raise ValueError("fixture path is a symlink")
        verified(path,row["sha256"])
        source=root/f"inputs/{stem}.wav"
        with wave.open(str(source)) as stream:
            if (stream.getnchannels(),stream.getsampwidth(),stream.getframerate())!=(1,2,16000):
                raise ValueError("unexpected source WAV geometry")
            frames=stream.getnframes()
        text=normalized(by_name[source.name])
        if not text: raise ValueError("empty human reference")
        cases.append({**row,"path":str(path),"source":str(source),"frames":frames,"human":text})
    long_path=root/"inputs/load-180s.m4a"
    verified(long_path,LONG_SHA)
    return cases,long_path


def verify_checkout(path,name):
    """Verify actual tracked build inputs in exact clean source checkouts."""
    path=Path(path).resolve()
    expected=SOURCE_IDENTITIES[name]
    def git(*args):
        return subprocess.check_output(["git","-C",str(path),*args],text=True).strip()
    if git("rev-parse","HEAD")!=expected["source_commit"]:
        raise ValueError(f"{name}: checkout has unexpected commit")
    if git("rev-parse","HEAD^{tree}")!=expected["source_tree"]:
        raise ValueError(f"{name}: checkout has unexpected tree")
    if git("status","--porcelain","--untracked-files=no"):
        raise ValueError(f"{name}: tracked checkout changes")
    verified(path/"Cargo.lock",expected["cargo_lock_sha256"])
    return dict(expected)


def bind_baseline_he_geometry(args,cases):
    """Source-pinned native baseline PCM geometry, independent of any HTTP output.

    Only the two sealed HE controls qualify; no new arbitrary ADTS case can
    borrow this comparator. The report reads real pinned decoder/resampler
    sources and exact ADTS bytes, never historical response durations.
    """
    report=baseline_he_report(args.baseline_source,args.registry_source,args.fixture_dir/"inputs")
    if report["source_commit"]!=BASE_COMMIT or set(report["fixtures"])!=set(HE_HASHES):
        raise ValueError("invalid baseline-native HE witness")
    actual_he=set()
    for case in cases:
        if case["kind"]!="adts":
            continue
        name=Path(case["path"]).name
        if name not in HE_HASHES or case["sha256"]!=HE_HASHES[name]:
            raise ValueError("unsealed HE baseline comparator")
        geometry=report["fixtures"][name]
        if geometry["sha256"]!=case["sha256"]:
            raise ValueError("HE baseline geometry identity mismatch")
        case["baseline_native_he_geometry"]=geometry
        actual_he.add(name)
    if actual_he!=set(HE_HASHES):
        raise ValueError("missing sealed HE baseline controls")
    return report


def verify_binding(args):
    cases,long_path=verify_inputs(args.fixture_dir)
    checkouts={"baseline":args.baseline_source,"candidate":args.candidate_source}
    if Path(checkouts["baseline"]).resolve()==Path(checkouts["candidate"]).resolve():
        raise ValueError("both build source checkouts must be distinct")
    source_ident= {name:verify_checkout(path,name) for name,path in checkouts.items()}
    he_geometry=bind_baseline_he_geometry(args,cases)
    paths={"baseline":args.baseline,"candidate":args.candidate}
    hashes={"baseline":verified(args.baseline,args.baseline_sha256),"candidate":verified(args.candidate,args.candidate_sha256)}
    if paths["baseline"].resolve()==paths["candidate"].resolve() or hashes["baseline"]==hashes["candidate"]:
        raise ValueError("qualification requires distinct baseline and candidate binaries")
    for name,path in paths.items():
        if not path.stat().st_mode&0o111: raise ValueError(f"{name} is not executable")
    if (args.model_dir/"manifest.toml").exists() or (args.model_dir/"v3_rnnt_encoder.onnx").exists():
        raise ValueError("model directory must be pinned built-in INT8 RNNT, not custom or FP32")
    model={name:verified(args.model_dir/name,sha) for name,sha in MODEL_FILES.items()}
    identity={"fixture_manifest_sha256":FIXTURE_SHA,"human_manifest_sha256":HUMAN_SHA,
              "long_input_sha256":LONG_SHA,"model_files":model,
              "static_ort_archive_sha256":verified(args.ort,ORT_SHA),"binary_sha256":hashes,
              "ffmpeg_sha256":verified(args.ffmpeg,FFMPEG_SHA),"ffprobe_sha256":verified(args.ffprobe,FFPROBE_SHA),
              "build_attestation_sha256":verified(args.build_attestation,args.build_attestation_sha256),
              "source_checkouts":source_ident,"baseline_he_geometry":he_geometry}
    # The build attestation is a coordinator-supplied record of actual link
    # inputs for BOTH release executables, not proof inferred from a file path.
    att=json.loads(args.build_attestation.read_text())
    if type(att) is not dict or set(att)!=set(NAMES):
        raise ValueError("build attestation must contain exactly baseline and candidate")
    for name in NAMES:
        arm=att[name]
        if arm.get("binary_sha256")!=hashes[name] or arm.get("ort_archive_sha256")!=ORT_SHA:
            raise ValueError(f"{name}: build attestation does not bind binary and ORT")
        for field,expected in SOURCE_IDENTITIES[name].items():
            if arm.get(field)!=expected:
                raise ValueError(f"{name}: unexpected immutable {field}")
    for name in NAMES:
        arm=att[name]
        features=["default"] if name=="baseline" else ["default","extended-aac"]
        if arm.get("profile")!="release" or arm.get("target")!="x86_64-unknown-linux-gnu" or arm.get("features")!=features:
            raise ValueError(f"{name}: unexpected build profile/target/features")
    if any(arm.get("rustc")!=RUSTC for arm in att.values()):
        raise ValueError("unexpected Rust compiler identity")
    return identity,cases,long_path


def m4a_geometry(path,source_frames):
    """Independent flat-MP4 presentation proof for our 16-kHz AAC fixture shape.

    FFmpeg can round movie duration up to 1ms, while the native media clock
    and stts carry exact source sample count. Reject other clock layouts.
    """
    c=parse_clocks(Path(path).read_bytes())
    ticks=(source_frames*1000+15999)//16000
    valid=(c["movie_timescale"]==1000 and c["media_timescale"]==16000
        and c["movie_duration"]==c["track_duration"]==c["edit_duration"]==ticks
        and c["track_id"]==1 and c["media_time"]==1024
        and c["media_rate_integer"]==1 and c["media_rate_fraction"]==0
        and c["media_duration"]==c["stts_duration"]==source_frames+1024
        and len(c["stts_entries"])>0
        and all(n>0 and 0<step<=1024 for n,step in c["stts_entries"])
        and all(step==1024 for _,step in c["stts_entries"][:-1]))
    if not valid: raise ValueError("unexplained sealed M4A clock geometry")
    frames=sum(n for n,_ in c["stts_entries"])*1024
    return {"clock":c,"presentation_frames":source_frames,"coded_frames":frames,
            "rounded_movie_frames":ticks*16,"movie_clock_slack_frames":ticks*16-source_frames}


def alignment(reference,hypothesis):
    """Minimum edit cost + deterministically matched human-token indices."""
    ref=normalized(reference).split(); hyp=normalized(hypothesis).split()
    n,m=len(ref),len(hyp)
    d=[[0]*(m+1) for _ in range(n+1)]
    for i in range(n+1):d[i][0]=i
    for j in range(m+1):d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):
            d[i][j]=min(d[i-1][j-1]+(ref[i-1]!=hyp[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    i,j=n,m; matched=[]
    while i or j:
        if i and j and ref[i-1]==hyp[j-1] and d[i][j]==d[i-1][j-1]:
            matched.append(i-1);i-=1;j-=1
        elif i and j and d[i][j]==d[i-1][j-1]+1:
            i-=1;j-=1
        elif i and d[i][j]==d[i-1][j]+1:i-=1
        elif j and d[i][j]==d[i][j-1]+1:j-=1
        else:raise AssertionError("invalid edit path")
    return {"errors":d[n][m],"words":n,"matched":sorted(matched)}


def quality_gate(case,a,b,oracle):
    """Preserve identical WAV and HE controls; permit only independently
    supported M4A improvements without losing any previously correct word."""
    errors=[]
    human=case["human"]
    for name,response in ((NAMES[0],a),(NAMES[1],b),("oracle",oracle)):
        if response.get("status")!=200 or not normalized(response.get("text","")):
            errors.append(name+" failed positive response")
    if errors:return {"pass":False,"errors":errors}
    at,bt,ot=(normalized(r["text"]) for r in (a,b,oracle))
    ea,eb,eo=(alignment(human,t) for t in (at,bt,ot))
    lost=sorted(set(ea["matched"])-set(eb["matched"]))
    if bt!=ot:errors.append("candidate differs from independent FFmpeg ASR")
    if eb["errors"]>ea["errors"] or lost:errors.append("candidate degrades human-reference word retention")
    if bt!=at and (case["kind"]!="m4a" or eb["errors"]>=ea["errors"]):
        errors.append("non-identical transcript is not an independently supported strict M4A correction")
    target=oracle["frames"]/16000
    if not close(b.get("duration"),target) or not close(oracle.get("duration"),target):
        errors.append("candidate or oracle duration differs from independently established presentation")
    if case["kind"]=="adts":
        # This comparator was derived before running the grouped candidate,
        # from exact sealed ADTS headers and pinned baseline-native geometry.
        # Do not allow an OR with candidate/FFmpeg presentation duration.
        name=Path(case["path"]).name
        geometry=case.get("baseline_native_he_geometry",{})
        native_frames=geometry.get("output_samples")
        if (name not in HE_HASHES or case.get("sha256")!=HE_HASHES[name]
                or geometry.get("sha256")!=HE_HASHES[name]
                or type(native_frames) is not int or native_frames<=0):
            raise ValueError("missing independently bound HE baseline geometry")
        if not close(a.get("duration"),native_frames/16000):
            errors.append("baseline HE duration differs from source-derived native PCM extent")
    else:
        permitted_baseline={target}
        if case["kind"]=="m4a":
            permitted_baseline.add(oracle["coded_frames"]/16000)
        if not any(close(a.get("duration"),x) for x in permitted_baseline):
            errors.append("baseline duration is not presentation or known complete coded-frame extent")
    return {"pass":not errors,"errors":errors,"human_reference_words":ea["words"],
            "baseline_errors":ea["errors"],"candidate_errors":eb["errors"],"oracle_errors":eo["errors"],
            "lost_human_token_indices":lost,"text_equal":at==bt,
            "duration_equal":close(a.get("duration"),b.get("duration"))}


def load_gates(instances,expected):
    """Original 12 gates, exact schedule and 224 cases each; no tolerance knobs."""
    gates={}
    if set(expected)!=set(NAMES) or any(set(expected[n])!=set(CASE_IDS) for n in NAMES):
        raise ValueError("invalid qualified response reference set")
    for name in NAMES:
        inst=instances["load-"+name]; bursts=inst["bursts"]
        row_results=[]
        if tuple(b["concurrency"] for b in bursts)!=SCHEDULE: raise ValueError("incorrect burst schedule")
        for b in bursts:
            if tuple(r["id"] for r in b["rows"])!=CASE_IDS:raise ValueError("missing, repeated, or reordered burst case")
            observed=[]
            for row in b["rows"]:
                response=row["response"];ref=expected[name][row["id"]]
                matches=(response["status"]==200 and response.get("word_count",0)>0
                         and response.get("text_sha256")==ref["text_sha256"]
                         and close(response.get("duration"),ref["duration"]))
                if not row["attempts"] or row["attempts"][-1]!=response:
                    raise ValueError("missing final request attempt")
                if row["pass"]!=matches:raise ValueError("recorded response gate differs from observed")
                observed.append(matches)
            if b["pass"]!=all(observed):raise ValueError("recorded burst gate differs from observed")
            row_results.extend(observed)
            raw=[r["response"]["wall_ms"] for r in b["rows"]]
            client=[r["client_wall_ms"] for r in b["rows"]]
            if not all(finite_number(x) and x>0 for x in raw+client): raise ValueError("invalid latency")
            for q,k in ((.95,"p95_ms"),(.99,"p99_ms")):
                if b[k]!=percentile(raw,q) or b["client_"+k]!=percentile(client,q):
                    raise ValueError("non-reproducible percentile")
            if b["upload_busy_retries"]!=sum(len(r["attempts"])-1 for r in b["rows"]):
                raise ValueError("incorrect retry counter")
        steady=[int(b["memory_after"]["VmRSS"].split()[0]) for b in bursts[3:]]
        gates[name+"_responses"]=len(row_results)==224 and all(row_results)
        gates[name+"_steady_memory"]=max(steady)-steady[0]<=64*1024
    base,cand=(instances["load-"+n] for n in NAMES)
    pairs=list(zip(base["bursts"],cand["bursts"]))
    gates["latency"]=all(b[k]<=a[k]*1.5 for a,b in pairs for k in ("p95_ms","p99_ms"))
    gates["client_latency_with_retries"]=all(b[k]<=a[k]*1.5 for a,b in pairs for k in ("client_p95_ms","client_p99_ms"))
    gates["upload_admission_exercised"]=all(sum(b["upload_busy_retries"] for b in i["bursts"])>0 for i in (base,cand))
    gates["peak_rss"]=cand["peak_rss_kib"]<=base["peak_rss_kib"]*1.25+32*1024
    for profile in ("queue-cancel","watchdog"):
        for name in NAMES:gates[profile+"-"+name]=instances[profile+"-"+name]["faults"]["pass"] is True
    assert len(gates)==12
    return gates
