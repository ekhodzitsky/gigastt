"""Prospective model-free arithmetic mean ratio qualification prototype.

No benchmarks, actual model calls, protected gate changes or hosted dispatch.
"""
import hashlib
import math
import random
import statistics

LENGTHS=(64,1024)
BATCHES={64:4032,1024:288}
BLOCKS=144
DRAWS=20_000
LOWER_INDEX=499
UPPER_INDEX=19_500
CONTRASTS=("same_pointer","duplicate","revision","near","subthreshold","strong","changed_core")
DIRECTIONS=("forward","reverse")
METRICS=("wall_ns","thread_ns")
EXTRA_EVERY={"same_pointer":0,"duplicate":0,"revision":0,"near":12,
             "subthreshold":32,"strong":4,"changed_core":0}


def planned_blocks(vm):
    if vm not in (0,1):
        raise ValueError("invalid VM")
    for block in range(BLOCKS):
        order=CONTRASTS[block%len(CONTRASTS):]+CONTRASTS[:block%len(CONTRASTS)]
        if vm:order=order[::-1]
        dirs=DIRECTIONS if (block+vm)%2==0 else DIRECTIONS[::-1]
        lengths=LENGTHS if (block+vm)%2==0 else LENGTHS[::-1]
        for contrast in order:
            for direction in dirs:
                for length in lengths:
                    # Each independent direction and length has 72 ABBA
                    # and 72 BAAB blocks; labels identify ordered arms.
                    labels="ABBA" if (block+vm)%2==0 else "BAAB"
                    yield block,contrast,direction,length,labels


def arm_is_perturbed(label, direction):
    if direction not in DIRECTIONS or label not in ("A","B"):
        raise ValueError("invalid arm")
    return (label=="B") if direction=="forward" else (label=="A")


def expected_counts(contrast,direction,length,label):
    baseline=BATCHES[length]
    extra=EXTRA_EVERY[contrast] if arm_is_perturbed(label,direction) else 0
    calls=baseline+(baseline//extra if extra else 0)
    # The deliberately changed-core positive invokes its source's decode_once
    # twice per API decode. This is a computed exact source-control count.
    internal=2*calls if contrast=="changed_core" and arm_is_perturbed(label,direction) else calls
    return calls,internal


def ratio_interval(block_pairs, seed):
    # Each tuple is totals of the two A and two B durations in one
    # randomized, balanced block. Fixed base-iteration counts make the ratio
    # of summed elapsed times the arithmetic mean per-original-iteration ratio.
    if len(block_pairs)!=BLOCKS or any(type(a)!=int or type(b)!=int or
            a<=0 or b<=0 for a,b in block_pairs):
        raise ValueError("invalid/incomplete positive integer sample blocks")
    mean_ratio=sum(b for a,b in block_pairs)/sum(a for a,b in block_pairs)-1
    rng=random.Random(seed)
    distribution=[]
    for _ in range(DRAWS):
        a_total=b_total=0
        for _ in range(BLOCKS):
            a,b=block_pairs[rng.randrange(BLOCKS)]
            a_total+=a;b_total+=b
        distribution.append(b_total/a_total-1)
    distribution.sort()
    return (distribution[LOWER_INDEX],mean_ratio,distribution[UPPER_INDEX])


def canonical_interval(raw,direction):
    if len(raw)!=3 or any(not math.isfinite(x) or x<=-1 for x in raw):
        raise ValueError("invalid ratio interval")
    lo,mean,hi=raw
    if lo>hi:
        raise ValueError("invalid interval endpoints")
    if direction=="forward":return raw
    if direction=="reverse":return (1/(1+hi)-1,1/(1+mean)-1,1/(1+lo)-1)
    raise ValueError("invalid direction")


def decision(contrast,interval):
    lo,_,hi=canonical_interval(interval,"forward")
    if contrast in ("same_pointer","duplicate","revision"):
        return -0.05<=lo<=hi<=0.05
    if contrast in ("near","strong","changed_core"):
        return lo>0.05
    if contrast=="subthreshold":
        return 0<lo<=hi<=0.05
    raise ValueError("invalid contrast")


def cell_seed(vm,contrast,direction,length,metric):
    text=f"hosted-tokenizer-ratio-v1/{vm}/{contrast}/{direction}/{length}/{metric}"
    return int.from_bytes(hashlib.sha256(text.encode("ascii")).digest()[:8],"big")


def describe_cycles(pairs, direction):
    """Descriptive serial behavior only; never changes sample inclusion or decision."""
    ratios=[(b/a-1 if direction=="forward" else a/b-1) for a,b in pairs]
    mean=statistics.mean(ratios)
    centered=[x-mean for x in ratios]
    variance=sum(x*x for x in centered)
    if variance==0:
        lag_one=None
    else:
        lag_one=sum(a*b for a,b in zip(centered,centered[1:]))/variance
    # Non-overlapping successive quarters of the full fixed schedule.
    # Aggregate each quarter by the actual estimator, not mean of ratios.
    quarters=[]
    width=BLOCKS//4
    for i in range(4):
        section=pairs[i*width:(i+1)*width]
        a=sum(a for a,b in section)
        b=sum(b for a,b in section)
        quarters.append(b/a-1 if direction=="forward" else a/b-1)
    return {"lag_one_autocorrelation":lag_one,"quarter_ratios":quarters,
            "cycle_ratio_sample_sd":statistics.stdev(ratios)}


def assess(vm,rows):
    plan=list(planned_blocks(vm))
    if type(rows) is not list or len(rows)!=len(plan):
        raise ValueError("missing or extra block rows")
    grouped={}
    for wanted,row in zip(plan,rows,strict=True):
        if type(row) is not dict or set(row)!={"block","contrast","direction","length","labels","samples"}:
            raise ValueError("wrong block schema")
        got=(row["block"],row["contrast"],row["direction"],row["length"],row["labels"])
        if got!=wanted or type(row["block"]) is not int or type(row["length"]) is not int:
            raise ValueError("wrong block direction/order/identity")
        if type(row["samples"]) is not list or len(row["samples"])!=4:
            raise ValueError("missing or extra sample rows")
        _,kind,direction,length,labels=wanted
        sums={metric:{"A":0,"B":0} for metric in METRICS}
        for label,sample in zip(labels,row["samples"],strict=True):
            if type(sample) is not dict or set(sample)!={"wall_ns","thread_ns","decode_calls","internal_work_calls"}:
                raise ValueError("wrong sample schema")
            if any(type(v) is not int or v<=0 for v in sample.values()):
                raise ValueError("nonpositive or noninteger sample value")
            if (sample["decode_calls"],sample["internal_work_calls"])!=expected_counts(kind,direction,length,label):
                raise ValueError("wrong exact work counts")
            for metric in METRICS:
                sums[metric][label]+=sample[metric]
        for metric in METRICS:
            grouped.setdefault((kind,direction,length,metric),[]).append(
                (sums[metric]["A"],sums[metric]["B"]))
    results={};diagnostics={};invalid=[]
    for kind in CONTRASTS:
        for direction in DIRECTIONS:
            for length in LENGTHS:
                for metric in METRICS:
                    key=(kind,direction,length,metric)
                    raw=ratio_interval(grouped[key],cell_seed(vm,*key))
                    canonical=canonical_interval(raw,direction)
                    accepted=decision(kind,canonical)
                    name="/".join(map(str,key))
                    results[name]={"raw_ratio":raw,"canonical_ratio":canonical,"accepted":accepted}
                    diagnostics[name]=describe_cycles(grouped[key],direction)
                    if not accepted:invalid.append(name)
    if len(results)!=56:
        raise ValueError("incomplete comparison matrix")
    return {"vm_slot":vm,"method":"paired arithmetic ratio of means",
            "results":results,"serial_diagnostics":diagnostics,"invalid_controls":invalid,
            "control_pass":not invalid,"qualification":"hosted-method-only"}


def schedule_budget():
    samples=api_calls=internal_calls=0
    for vm in (0,1):
        for _,kind,direction,length,labels in planned_blocks(vm):
            for label in labels:
                api,internal=expected_counts(kind,direction,length,label)
                samples+=1;api_calls+=api;internal_calls+=internal
    return samples,api_calls,internal_calls
