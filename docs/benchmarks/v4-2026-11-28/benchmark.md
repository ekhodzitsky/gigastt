# GigaAM v4 CPU benchmark — fixed evaluation matrix

**Report status:** COMPLETE_FROZEN_MATRIX_REPORT. This is a completion/accounting status, not a claim that every request, safety check or quality target passed.

Actual valid attempts: **8435/8435**, successful 8059, failed 376; missing 0, invalid 0, unexpected 0, executor ledger issues 0. Technical issues in 0 actual rows.

## Benchmark scope and a legacy streaming limitation

The complete frozen matrix contains 8,435 actual requests: 8,059 successful
and 376 failed. Completion means that all planned attempts and evidence were
accounted for, not that the benchmark passed every request or established a
universal quality improvement. All ordinary file requests succeeded. All
376 legacy paced WebSocket attempts delivered at least one Final including a
terminal Stop Final, but the benchmark awaited a server close with code 1000
and observed abnormal close 1006 instead. The existing legacy client closes its
own socket after Stop completion; the native v4 client/server lifecycle is
different. Consequently the frozen primary results retain all 376 legacy
transport failures and, for eligible quality memberships, count their
hypotheses as empty (deletions). Those failure-inclusive legacy WER/CER values
are **not a measurement of the lexical recognition quality of delivered Final
text**, nor a valid numerical comparison with successful native-v4 recognition.
Do not rank the native and legacy WS engines by those failure-as-empty scores.

A separately labeled **post-output descriptive Final-only diagnostic** examined
all 376 saved legacy tapes without inference, retries or changes to the primary
score. It checked exact Ready/configure, complete PCM and Stop bytes, literal
terminal Final, no error messages, sole recorded close failure, pool recovery
and the original tape acceptance predicates except for close code. 353 tapes
qualified (335 of 352 quality attempts, 18 of 24 timing attempts); 23 were
excluded because the original within-message word-start ordering predicate
also failed. This additional check does not reclassify any request, qualify
the legacy lifecycle, replace frozen primary WER/CER or imply that the
excluded tapes have no recognized speech. The diagnostic scores only actual
concatenated literal Final segments using the same Unicode scorer. It shows
98/108 scoreable primary and 249/256 historical quality memberships; some
strata lack complete common support. Timing repeats remain separate.
No alternative legacy WER is substituted in the primary table and no
quality or latency superiority claim is based on this post-output selection.

The 19-language primary results comprise 18 FLEURS official-test language
subsets and separate TatSC audiobook-only Tatar. Bashkir and Turkmen were not
evaluated. Historical material remains separately labeled, not fresh holdout
or evidence of closing the earlier phrase-omission (#376) and false-да (#484)
issues. No v4 INT8 model is qualified; the existing legacy INT8 defaults
remain unchanged. The complete benchmark is descriptive, not evidence of
portable throughput or accuracy guarantees.

## Method and coverage

FLEURS official test: 18 languages, 30 full-file recordings per language and a fixed nested nine-recording stream subset. TatSC is a separate 30-recording audiobook test for Tatar (nine nested stream recordings); no pooled FLEURS/TatSC score. Previously exposed historical controls are separate and are not a held-out accuracy sample. Exact aliases reuse actual requests but remain separate memberships. No inference results were used to select clips, strata, or presentation.

FP32 Linux GNU x86-64 CPU, one encoder intra-op thread and one slot, except separately identified two-owner diagnostic. V4 bilingual RNNT/CTC raw/e2e are evaluated only for Russian and English; Multilingual-v2 RNNT raw/e2e auto or explicit language hints across the qualified tags. Legacy INT8 RNNT is Russian-only; legacy multilingual CTC variants are evaluated only for Russian, English, Kazakh, Kyrgyz and Uzbek. Bashkir (ba) and Turkmen (tk) lack qualified test corpora in this bounded evaluation; this is not an assertion that the language hints cannot be used. **No v4 INT8 is qualified or included**: experimental RNNT/CTC quantization and multilingual synthetic admission did not establish a releasable candidate. No default-path change or universal accuracy/speed claim.

Primary micro WER/CER: lowercase + NFC, letters/marks/decimal digits and interior apostrophes, punctuation/symbol separators, collapsed whitespace; no ITN/transliteration/homophone aliases or ё folding. CER includes normalized interword spaces. S/D/I/C = substitution/deletion/insertion/correct, N = S+D+C. Micro error rate = 100×(S+D+I)/N. Failed attempted requests score as empty; missing/invalid attempts are absent and visibly incomplete. FLEURS publisher-normalized reference WER is reported separately in TSV, never selected in place of the primary reference. WER can exceed 100%. Nothing here ranks models across unequal language/corpus/route support.

Native unpaced WS quality is not a real-time latency measurement. Legacy paced buffered streams differ in model, transport and endpointing; no file/native or legacy/native equivalence. The VAD CLI and matched unsegmented CLI comparator are separate strata. Longer-than-30s recordings outside the regular v4 file bound remain excluded by the frozen matrix, not silently clipped.

Source attribution: [Google FLEURS](https://huggingface.co/datasets/google/fleurs/tree/70bb2e84b976b7e960aa89f1c648e09c59f894dd) and [pinned test parquet revision](https://huggingface.co/datasets/google/fleurs/tree/168de341b3db6859a9bac1c50a2ef5e3b47647e0), CC BY 4.0; [ISSAI TatSC](https://huggingface.co/datasets/issai/TatSC/tree/6a6ebff9babecb8ea95824a203a8117db0ba3297), [publisher license and attribution](https://issai.nu.edu.kz/issai-datasets/) (CC BY 4.0), [TatSC paper](https://doi.org/10.1109/ICAIIC60209.2024.10463419). Only the frozen test selections, not full datasets, are scored.

All tables below are predetermined projections, not selections of winning models. Machine-readable [quality](quality-strata.tsv), [all paired comparisons](paired-lexical.tsv), [timing](timing.tsv), [paced critical appearances](paced-critical.tsv), [startup](startup.tsv), [non-reference diagnostics](diagnostic-no-reference.tsv), [technical issues](technical-issues.tsv), and [release benchmark receipt](../../../models/v4-release-benchmark.json). No raw utterance text, waveform, per-case identifiers or local paths are included.

## Fixed Russian/English headline: file REST, all 30 per language

| Corpus | Language | Profile / context | Route | Scored/planned | Failed | WER % | Word S/D/I/C/N | CER % | Char S/D/I/C/N | Mandatory critical matches/total | Critical ambiguous | False-да clips | False-да view events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.10 | 14/2/1/533/549 | 1.28 | 17/21/2/3091/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | 30/30 | 0 | 3.10 | 14/2/1/533/549 | 1.28 | 17/21/2/3091/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 3.83 | 14/1/6/534/549 | 2.46 | 26/8/43/3095/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | 30/30 | 0 | 4.19 | 15/2/6/532/549 | 2.49 | 26/9/43/3094/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 5.10 | 24/3/1/522/549 | 1.85 | 23/32/3/3074/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 5.65 | 23/2/6/524/549 | 2.91 | 30/17/44/3082/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 5.28 | 25/3/1/521/549 | 1.95 | 21/35/5/3073/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 5.65 | 24/1/6/524/549 | 2.97 | 32/16/45/3081/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 13.11 | 63/1/8/485/549 | 5.21 | 78/30/55/3021/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 9.65 | 42/5/6/502/549 | 3.90 | 48/27/47/3054/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.29 | 13/1/0/411/425 | 1.60 | 18/17/11/2842/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 3.53 | 14/1/0/410/425 | 1.67 | 20/17/11/2840/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.12 | 18/1/7/406/425 | 4.14 | 30/0/89/2847/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 6.35 | 19/1/7/405/425 | 4.21 | 32/0/89/2845/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 5.41 | 21/1/1/403/425 | 1.91 | 25/18/12/2834/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 6.59 | 19/1/8/405/425 | 4.24 | 28/1/93/2848/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 4.00 | 16/1/0/408/425 | 1.88 | 23/19/12/2835/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 6.59 | 19/0/9/406/425 | 4.28 | 27/1/95/2849/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 8.24 | 27/0/8/398/425 | 4.55 | 31/3/97/2843/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 6.82 | 21/1/7/403/425 | 4.34 | 32/1/92/2844/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 30/30 | 0 | 6.12 | 22/2/2/401/425 | 2.26 | 27/19/19/2831/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 30/30 | 0 | 7.76 | 22/4/7/399/425 | 4.45 | 28/7/93/2842/2877 | 5/5 | 0 | 0 | 0 |

## Russian/English streaming quality: fixed nine-recording subset

Native unpaced and legacy paced quality rows are shown separately; the 30-clip file headline is not the comparator for these nine.

| Corpus | Language | Profile / context | Route | Scored/planned | Failed | WER % | Word S/D/I/C/N | CER % | Char S/D/I/C/N | Mandatory critical matches/total | Critical ambiguous | False-да clips | False-да view events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 8/1/0/150/159 | 2.05 | 9/10/0/906/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.03 | 7/1/0/151/159 | 1.95 | 9/9/0/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.77 | 5/1/0/153/159 | 1.30 | 5/7/0/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 9/1/0/149/159 | 2.27 | 11/10/0/904/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.03 | 7/1/0/151/159 | 1.95 | 9/9/0/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.77 | 5/1/0/153/159 | 1.30 | 5/7/0/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 7/1/1/151/159 | 2.27 | 8/4/9/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 8/1/1/150/159 | 2.49 | 9/5/9/911/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 7/1/1/151/159 | 2.16 | 7/4/9/914/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/1/1/149/159 | 2.92 | 11/7/9/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/1/1/149/159 | 2.81 | 11/6/9/908/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 7/1/2/151/159 | 2.38 | 7/4/11/914/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.84 | 20/1/1/138/159 | 4.86 | 17/17/11/891/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 15.09 | 21/1/2/137/159 | 4.97 | 17/17/12/891/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 11.32 | 16/1/1/142/159 | 3.57 | 16/15/2/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.84 | 19/1/2/139/159 | 5.41 | 18/12/20/895/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 14.47 | 19/1/3/139/159 | 5.30 | 17/12/20/896/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.43 | 13/1/1/145/159 | 3.89 | 15/10/11/900/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.21 | 16/3/2/140/159 | 5.08 | 23/16/8/886/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.06 | 12/2/2/145/159 | 4.43 | 16/17/8/892/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.43 | 13/1/1/145/159 | 3.78 | 15/16/4/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.06 | 12/1/3/146/159 | 5.08 | 18/13/16/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.18 | 9/1/3/149/159 | 3.78 | 13/5/17/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/0/2/150/159 | 3.46 | 12/7/13/906/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/159/0/0/159 | 100.00 | 0/925/0/0/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/159/0/0/159 | 100.00 | 0/925/0/0/925 | 0/0 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 7/0/0/113/120 | 2.33 | 9/8/2/797/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 3.93 | 12/8/12/794/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.09 | 5/0/12/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.33 | 4/0/0/116/120 | 2.09 | 4/0/13/810/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.21 | 5/0/13/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.09 | 5/0/12/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.33 | 4/0/0/116/120 | 2.09 | 4/0/13/810/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.21 | 5/0/13/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.83 | 9/4/0/107/120 | 4.79 | 14/14/11/786/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.83 | 9/4/0/107/120 | 4.67 | 13/14/11/787/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 8.33 | 8/2/0/110/120 | 3.93 | 12/9/11/793/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 8/3/0/109/120 | 3.19 | 9/5/12/800/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.33 | 6/4/0/110/120 | 2.95 | 8/5/11/801/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 2.33 | 6/1/12/807/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 12.50 | 11/4/0/105/120 | 5.53 | 13/21/11/780/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 10/1/0/109/120 | 4.91 | 14/15/11/785/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 10/2/0/108/120 | 4.79 | 13/15/11/786/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 10/2/0/108/120 | 3.81 | 7/11/13/796/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 2.58 | 6/3/12/805/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 10/1/0/109/120 | 3.44 | 8/8/12/798/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |

## Matched source comparisons: RU/EN file and streaming

The same-profile file vs streaming comparison is restricted to the common nine; both score denominators are retained in the paired TSV. Paired losses count occurrences per comparison, not unique clips across comparisons. All pairs (including other languages, both styles, hints and contexts) remain in the paired TSV.

| Language | Baseline profile | Route | Candidate profile | Route | Observed/planned common | Base failed | Cand failed | Base WER % | Cand WER % | Δ WER pp | Critical mandatory losses | All-word mandatory losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 5.66 | 1.26 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 5.03 | 0.63 | 0 | 4 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 3.77 | -0.63 | 0 | 2 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.77 | 5.66 | 1.89 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.77 | 6.29 | 2.52 | 0 | 6 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.77 | 5.66 | 1.89 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 6.29 | 1.89 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 5.03 | 0.63 | 0 | 4 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.40 | 3.77 | -0.63 | 0 | 2 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.03 | 6.92 | 1.89 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.03 | 6.92 | 1.89 | 0 | 5 |
| en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.03 | 6.29 | 1.26 | 0 | 3 |
| en | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 13.84 | 6.29 | 0 | 12 |
| en | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 15.09 | 7.55 | 0 | 12 |
| en | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 11.32 | 3.77 | 0 | 6 |
| en | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 13.84 | 6.29 | 0 | 12 |
| en | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 14.47 | 6.92 | 0 | 11 |
| en | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.55 | 9.43 | 1.89 | 0 | 5 |
| en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 8.81 | 13.21 | 4.40 | 0 | 8 |
| en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 8.81 | 10.06 | 1.26 | 0 | 5 |
| en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 8.81 | 9.43 | 0.63 | 0 | 4 |
| en | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.92 | 10.06 | 3.14 | 0 | 6 |
| en | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.92 | 8.18 | 1.26 | 0 | 4 |
| en | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.92 | 6.92 | 0.00 | 0 | 3 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 0 | 9 | 18.87 | 100.00 | 81.13 | 0 | 132 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 0 | 9 | 13.84 | 100.00 | 86.16 | 0 | 139 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 5.83 | 1.67 | 0 | 3 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 5.83 | 1.67 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 5.83 | 1.67 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 4.17 | 0.83 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 3.33 | 0.00 | 0 | 1 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 4.17 | 0.83 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 6.67 | 2.50 | 0 | 3 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 5.83 | 1.67 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 4.17 | 5.83 | 1.67 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 4.17 | 0.83 | 0 | 2 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 3.33 | 0.00 | 0 | 1 |
| ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 3.33 | 4.17 | 0.83 | 0 | 2 |
| ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.50 | 10.83 | 3.33 | 0 | 6 |
| ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.50 | 10.83 | 3.33 | 0 | 6 |
| ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 7.50 | 8.33 | 0.83 | 0 | 3 |
| ru | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.00 | 9.17 | 4.17 | 0 | 6 |
| ru | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.00 | 8.33 | 3.33 | 0 | 5 |
| ru | gigaam_v4 / ctc / fp32 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.00 | 6.67 | 1.67 | 0 | 3 |
| ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.67 | 12.50 | 5.83 | 0 | 7 |
| ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.67 | 9.17 | 2.50 | 0 | 4 |
| ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 6.67 | 10.00 | 3.33 | 0 | 5 |
| ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.83 | 10.00 | 4.17 | 0 | 7 |
| ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.83 | 6.67 | 0.83 | 0 | 4 |
| ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 0 | 5.83 | 9.17 | 3.33 | 0 | 5 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 0 | 9 | 5.83 | 100.00 | 94.17 | 2 | 113 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 0 | 9 | 5.00 | 100.00 | 95.00 | 2 | 114 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 9/9 | 0 | 9 | 8.33 | 100.00 | 91.67 | 2 | 110 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 9/9 | 0 | 9 | 6.67 | 100.00 | 93.33 | 2 | 112 |

## Matched legacy and v4 file comparison

Only supported common FLEURS language populations; each legacy profile is compared with every qualified new file profile on identical frozen support. No selection by observed result.

| Language | Baseline profile | Route | Candidate profile | Route | Observed/planned common | Base failed | Cand failed | Base WER % | Cand WER % | Δ WER pp | Critical mandatory losses | All-word mandatory losses |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 13.11 | 3.10 | -10.02 | 0 | 3 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 13.11 | 3.83 | -9.29 | 0 | 0 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | 30/30 | 0 | 0 | 13.11 | 3.10 | -10.02 | 0 | 3 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | 30/30 | 0 | 0 | 13.11 | 4.19 | -8.93 | 0 | 0 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 13.11 | 5.10 | -8.01 | 0 | 8 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 13.11 | 5.65 | -7.47 | 0 | 1 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 13.11 | 5.28 | -7.83 | 0 | 8 |
| en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 13.11 | 5.65 | -7.47 | 0 | 1 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 9.65 | 3.10 | -6.56 | 0 | 4 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 9.65 | 3.83 | -5.83 | 0 | 1 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | 30/30 | 0 | 0 | 9.65 | 3.10 | -6.56 | 0 | 4 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | 30/30 | 0 | 0 | 9.65 | 4.19 | -5.46 | 0 | 1 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 9.65 | 5.10 | -4.55 | 0 | 9 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 9.65 | 5.65 | -4.01 | 0 | 2 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 9.65 | 5.28 | -4.37 | 0 | 9 |
| en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 9.65 | 5.65 | -4.01 | 0 | 2 |
| kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 9.09 | 6.82 | -2.27 | 0 | 9 |
| kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 9.09 | 8.24 | -0.85 | 0 | 3 |
| kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_rest | 30/30 | 0 | 0 | 9.09 | 5.97 | -3.13 | 0 | 7 |
| kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_rest | 30/30 | 0 | 0 | 9.09 | 8.24 | -0.85 | 0 | 3 |
| kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 7.95 | 6.82 | -1.14 | 0 | 9 |
| kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 7.95 | 8.24 | 0.28 | 0 | 3 |
| kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_rest | 30/30 | 0 | 0 | 7.95 | 5.97 | -1.99 | 0 | 7 |
| kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_rest | 30/30 | 0 | 0 | 7.95 | 8.24 | 0.28 | 0 | 3 |
| ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 10.81 | 6.49 | -4.32 | 0 | 5 |
| ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 10.81 | 8.92 | -1.89 | 0 | 2 |
| ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky | file_rest | 30/30 | 0 | 0 | 10.81 | 6.22 | -4.59 | 0 | 4 |
| ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky | file_rest | 30/30 | 0 | 0 | 10.81 | 8.92 | -1.89 | 0 | 2 |
| ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 10.27 | 6.49 | -3.78 | 0 | 4 |
| ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 10.27 | 8.92 | -1.35 | 0 | 1 |
| ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky | file_rest | 30/30 | 0 | 0 | 10.27 | 6.22 | -4.05 | 0 | 3 |
| ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky | file_rest | 30/30 | 0 | 0 | 10.27 | 8.92 | -1.35 | 0 | 1 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 8.24 | 3.29 | -4.94 | 0 | 9 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 8.24 | 6.12 | -2.12 | 0 | 6 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 0 | 8.24 | 3.53 | -4.71 | 0 | 10 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 0 | 8.24 | 6.35 | -1.88 | 0 | 7 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 8.24 | 5.41 | -2.82 | 0 | 14 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 8.24 | 6.59 | -1.65 | 0 | 3 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 8.24 | 4.00 | -4.24 | 0 | 13 |
| ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 8.24 | 6.59 | -1.65 | 0 | 3 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 6.82 | 3.29 | -3.53 | 0 | 9 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 6.82 | 6.12 | -0.71 | 0 | 6 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 0 | 6.82 | 3.53 | -3.29 | 0 | 9 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 0 | 6.82 | 6.35 | -0.47 | 0 | 6 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 6.82 | 5.41 | -1.41 | 0 | 14 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 6.82 | 6.59 | -0.24 | 0 | 3 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 6.82 | 4.00 | -2.82 | 0 | 12 |
| ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 6.82 | 6.59 | -0.24 | 0 | 3 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 6.12 | 3.29 | -2.82 | 0 | 2 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 6.12 | 6.12 | 0.00 | 0 | 7 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 0 | 6.12 | 3.53 | -2.59 | 0 | 2 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 0 | 6.12 | 6.35 | 0.24 | 0 | 7 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 6.12 | 5.41 | -0.71 | 0 | 7 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 6.12 | 6.59 | 0.47 | 0 | 11 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 6.12 | 4.00 | -2.12 | 0 | 3 |
| ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 6.12 | 6.59 | 0.47 | 0 | 10 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 7.76 | 3.29 | -4.47 | 0 | 11 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 7.76 | 6.12 | -1.65 | 0 | 9 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 0 | 7.76 | 3.53 | -4.24 | 0 | 12 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 0 | 7.76 | 6.35 | -1.41 | 0 | 10 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 7.76 | 5.41 | -2.35 | 0 | 15 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 0 | 7.76 | 6.59 | -1.18 | 0 | 5 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 0 | 7.76 | 4.00 | -3.76 | 0 | 12 |
| ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 0 | 7.76 | 6.59 | -1.18 | 0 | 5 |
| uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 17.34 | 8.56 | -8.78 | 0 | 5 |
| uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 17.34 | 10.36 | -6.98 | 0 | 3 |
| uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz | file_rest | 30/30 | 0 | 0 | 17.34 | 9.23 | -8.11 | 0 | 6 |
| uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz | file_rest | 30/30 | 0 | 0 | 17.34 | 11.49 | -5.86 | 0 | 5 |
| uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 0 | 14.41 | 8.56 | -5.86 | 0 | 5 |
| uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 0 | 14.41 | 10.36 | -4.05 | 0 | 2 |
| uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz | file_rest | 30/30 | 0 | 0 | 14.41 | 9.23 | -5.18 | 0 | 7 |
| uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz | file_rest | 30/30 | 0 | 0 | 14.41 | 11.49 | -2.93 | 0 | 5 |

## Complete primary quality matrix

All primary strata, including matched VAD comparator/optional VAD rows when applicable. Critical counts are descriptive exact-reference occurrences (standalone да/не/нет and adjacent lexical repeats); see TSV for every-optimal/ambiguous/missing counts and exact planned vs scored denominators.

| Corpus | Language | Profile / context | Route | Scored/planned | Failed | WER % | Word S/D/I/C/N | CER % | Char S/D/I/C/N | Mandatory critical matches/total | Critical ambiguous | False-да clips | False-да view events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 4.18 | 16/1/0/390/407 | 0.96 | 17/4/7/2907/2928 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 11.01 | 10/2/0/97/109 | 3.75 | 20/5/4/749/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.26 | 7/2/0/100/109 | 2.71 | 14/3/4/757/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.59 | 4/1/0/104/109 | 0.90 | 2/1/4/771/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / az | file_rest | 30/30 | 0 | 4.18 | 16/1/0/390/407 | 0.92 | 16/4/7/2908/2928 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / az / 160 ms | native_unpaced_quality | 9/9 | 0 | 7.34 | 6/2/0/101/109 | 1.16 | 2/2/5/770/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / az / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.34 | 6/2/0/101/109 | 1.29 | 2/4/4/768/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / e2e / az / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.50 | 5/1/0/103/109 | 1.03 | 2/1/5/771/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.88 | 24/1/3/382/407 | 2.22 | 25/7/33/2896/2928 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 11.93 | 11/2/0/96/109 | 3.49 | 16/6/5/752/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.09 | 9/2/0/98/109 | 2.07 | 7/4/5/763/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.42 | 6/1/0/102/109 | 1.16 | 2/3/4/769/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / az | file_rest | 30/30 | 0 | 7.13 | 24/1/4/382/407 | 2.39 | 25/7/38/2896/2928 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / az / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.09 | 9/2/0/98/109 | 1.81 | 3/6/5/765/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / az / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.34 | 6/2/0/101/109 | 1.16 | 2/3/4/769/774 | 0/0 | 0 | 0 | 0 |
| fleurs | az | gigaam_multilingual_v2 / rnnt / fp32 / raw / az / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.50 | 5/1/0/103/109 | 1.03 | 2/2/4/770/774 | 0/0 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.36 | 13/0/1/404/417 | 0.90 | 12/10/3/2741/2763 | 10/10 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 11.82 | 10/2/1/98/110 | 2.59 | 7/11/1/716/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 11.82 | 10/2/1/98/110 | 3.13 | 5/16/2/713/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.32 | 6/9/2/719/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / be | file_rest | 30/30 | 0 | 3.60 | 13/1/1/403/417 | 0.98 | 12/12/3/2739/2763 | 10/10 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / be / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.18 | 4/11/1/719/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / be / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.91 | 10/1/1/99/110 | 2.59 | 7/10/2/717/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / e2e / be / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.45 | 6/9/3/719/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 5.04 | 18/0/3/399/417 | 2.06 | 18/7/32/2738/2763 | 10/10 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 12.73 | 11/2/1/97/110 | 2.59 | 7/10/2/717/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 11.82 | 10/2/1/98/110 | 2.45 | 7/9/2/718/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.18 | 6/7/3/721/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / be | file_rest | 30/30 | 0 | 5.28 | 19/0/3/398/417 | 2.14 | 19/8/32/2736/2763 | 10/10 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / be / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.04 | 5/7/3/722/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / be / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 9/1/1/100/110 | 2.04 | 5/7/3/722/734 | 3/3 | 0 | 0 | 0 |
| fleurs | be | gigaam_multilingual_v2 / rnnt / fp32 / raw / be / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.09 | 9/0/1/101/110 | 1.91 | 6/5/3/723/734 | 3/3 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 1.93 | 7/1/2/510/518 | 0.61 | 6/12/3/3426/3444 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.99 | 3/0/1/131/134 | 0.43 | 1/1/2/924/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.72 | 2/6/1/126/134 | 5.08 | 0/45/2/881/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.72 | 2/6/1/126/134 | 5.08 | 0/45/2/881/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / de | file_rest | 30/30 | 0 | 1.93 | 7/1/2/510/518 | 0.61 | 6/12/3/3426/3444 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / de / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.48 | 4/1/1/129/134 | 0.43 | 1/1/2/924/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / de / 320 ms | native_unpaced_quality | 9/9 | 0 | 2.99 | 3/0/1/131/134 | 0.32 | 1/0/2/925/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / e2e / de / 640 ms | native_unpaced_quality | 9/9 | 0 | 2.24 | 2/0/1/132/134 | 0.22 | 0/0/2/926/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 2.70 | 10/0/4/508/518 | 1.68 | 12/0/46/3432/3444 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.99 | 3/0/1/131/134 | 0.43 | 1/1/2/924/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.72 | 2/6/1/126/134 | 5.08 | 0/45/2/881/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.48 | 3/2/1/129/134 | 2.05 | 1/16/2/909/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / de | file_rest | 30/30 | 0 | 2.70 | 10/0/4/508/518 | 1.68 | 12/0/46/3432/3444 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / de / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.48 | 4/1/1/129/134 | 0.43 | 1/1/2/924/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / de / 320 ms | native_unpaced_quality | 9/9 | 0 | 2.24 | 2/0/1/132/134 | 0.22 | 0/0/2/926/926 | 0/0 | 0 | 0 | 0 |
| fleurs | de | gigaam_multilingual_v2 / rnnt / fp32 / raw / de / 640 ms | native_unpaced_quality | 9/9 | 0 | 2.24 | 2/0/1/132/134 | 0.22 | 0/0/2/926/926 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.10 | 14/2/1/533/549 | 1.28 | 17/21/2/3091/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 8/1/0/150/159 | 2.05 | 9/10/0/906/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.03 | 7/1/0/151/159 | 1.95 | 9/9/0/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.77 | 5/1/0/153/159 | 1.30 | 5/7/0/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | 30/30 | 0 | 3.10 | 14/2/1/533/549 | 1.28 | 17/21/2/3091/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 9/1/0/149/159 | 2.27 | 11/10/0/904/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.03 | 7/1/0/151/159 | 1.95 | 9/9/0/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.77 | 5/1/0/153/159 | 1.30 | 5/7/0/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 3.83 | 14/1/6/534/549 | 2.46 | 26/8/43/3095/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 7/1/1/151/159 | 2.27 | 8/4/9/913/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 8/1/1/150/159 | 2.49 | 9/5/9/911/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.66 | 7/1/1/151/159 | 2.16 | 7/4/9/914/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | 30/30 | 0 | 4.19 | 15/2/6/532/549 | 2.49 | 26/9/43/3094/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/1/1/149/159 | 2.92 | 11/7/9/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/1/1/149/159 | 2.81 | 11/6/9/908/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.29 | 7/1/2/151/159 | 2.38 | 7/4/11/914/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 5.10 | 24/3/1/522/549 | 1.85 | 23/32/3/3074/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.84 | 20/1/1/138/159 | 4.86 | 17/17/11/891/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 15.09 | 21/1/2/137/159 | 4.97 | 17/17/12/891/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 11.32 | 16/1/1/142/159 | 3.57 | 16/15/2/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 5.65 | 23/2/6/524/549 | 2.91 | 30/17/44/3082/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.84 | 19/1/2/139/159 | 5.41 | 18/12/20/895/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 14.47 | 19/1/3/139/159 | 5.30 | 17/12/20/896/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.43 | 13/1/1/145/159 | 3.89 | 15/10/11/900/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 5.28 | 25/3/1/521/549 | 1.95 | 21/35/5/3073/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.21 | 16/3/2/140/159 | 5.08 | 23/16/8/886/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.06 | 12/2/2/145/159 | 4.43 | 16/17/8/892/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.43 | 13/1/1/145/159 | 3.78 | 15/16/4/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 3/3 | 0 | 1.75 | 1/0/0/56/57 | 0.61 | 1/1/0/324/326 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 5.65 | 24/1/6/524/549 | 2.97 | 32/16/45/3081/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.06 | 12/1/3/146/159 | 5.08 | 18/13/16/894/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.18 | 9/1/3/149/159 | 3.78 | 13/5/17/907/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.92 | 9/0/2/150/159 | 3.46 | 12/7/13/906/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 3/3 | 0 | 3.51 | 1/0/1/56/57 | 0.92 | 1/1/1/324/326 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 13.11 | 63/1/8/485/549 | 5.21 | 78/30/55/3021/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/159/0/0/159 | 100.00 | 0/925/0/0/925 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 9.65 | 42/5/6/502/549 | 3.90 | 48/27/47/3054/3129 | 0/0 | 0 | 0 | 0 |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/159/0/0/159 | 100.00 | 0/925/0/0/925 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 4.06 | 15/4/4/547/566 | 1.16 | 7/20/11/3240/3267 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.65 | 1/2/0/179/182 | 0.57 | 0/6/0/1051/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.10 | 0/2/0/180/182 | 0.47 | 0/5/0/1052/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / es | file_rest | 30/30 | 0 | 3.71 | 14/3/4/549/566 | 0.95 | 7/13/11/3247/3267 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / es / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / es / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.65 | 1/2/0/179/182 | 0.57 | 0/6/0/1051/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / e2e / es / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.10 | 0/2/0/180/182 | 0.47 | 0/5/0/1052/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 5.30 | 19/3/8/544/566 | 2.91 | 20/13/62/3234/3267 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.10 | 0/2/0/180/182 | 0.47 | 0/5/0/1052/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / es | file_rest | 30/30 | 0 | 5.48 | 20/3/8/543/566 | 2.94 | 22/13/61/3232/3267 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / es / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / es / 320 ms | native_unpaced_quality | 9/9 | 0 | 2.75 | 3/2/0/177/182 | 0.85 | 2/7/0/1048/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | es | gigaam_multilingual_v2 / rnnt / fp32 / raw / es / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.10 | 0/2/0/180/182 | 0.47 | 0/5/0/1052/1057 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 5.07 | 23/5/2/564/592 | 1.65 | 12/41/5/3464/3517 | 2/2 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.52 | 2/10/0/172/184 | 5.60 | 1/58/1/1013/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.47 | 3/1/1/1068/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.47 | 1/3/1/1068/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / fr | file_rest | 30/30 | 0 | 4.90 | 22/5/2/565/592 | 1.62 | 12/40/5/3465/3517 | 2/2 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / fr / 160 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.47 | 2/2/1/1068/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / fr / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.09 | 2/0/0/182/184 | 0.28 | 1/1/1/1070/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / e2e / fr / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.09 | 2/0/0/182/184 | 0.28 | 1/1/1/1070/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 5.57 | 22/3/8/567/592 | 2.62 | 18/16/58/3483/3517 | 0/2 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 3.80 | 5/2/0/177/184 | 1.96 | 4/16/1/1052/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.56 | 5/0/1/1067/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.56 | 2/3/1/1067/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / fr | file_rest | 30/30 | 0 | 5.91 | 25/3/7/564/592 | 2.70 | 18/17/60/3482/3517 | 0/2 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / fr / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.17 | 4/0/0/180/184 | 0.56 | 3/2/1/1067/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / fr / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.47 | 3/1/1/1068/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | fr | gigaam_multilingual_v2 / rnnt / fp32 / raw / fr / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.63 | 3/0/0/181/184 | 0.56 | 2/1/3/1069/1072 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 4.26 | 14/5/1/450/469 | 0.87 | 10/15/4/3315/3340 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.31 | 3/2/0/111/116 | 0.70 | 1/5/0/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.03 | 5/2/0/109/116 | 0.93 | 2/5/1/850/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.03 | 5/2/0/109/116 | 0.93 | 2/5/1/850/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / hy | file_rest | 30/30 | 0 | 4.26 | 14/5/1/450/469 | 0.87 | 10/15/4/3315/3340 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / hy / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.17 | 4/2/0/110/116 | 0.82 | 1/5/1/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / hy / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.03 | 5/2/0/109/116 | 0.93 | 2/5/1/850/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / e2e / hy / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.03 | 5/2/0/109/116 | 0.93 | 2/5/1/850/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 4.05 | 14/5/0/450/469 | 1.02 | 11/12/11/3317/3340 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.31 | 3/2/0/111/116 | 0.70 | 1/5/0/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.17 | 4/2/0/110/116 | 0.82 | 1/5/1/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.03 | 6/1/0/109/116 | 1.05 | 4/4/1/849/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / hy | file_rest | 30/30 | 0 | 4.05 | 14/5/0/450/469 | 1.02 | 11/12/11/3317/3340 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / hy / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.17 | 4/2/0/110/116 | 0.82 | 1/5/1/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / hy / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.17 | 4/2/0/110/116 | 0.82 | 1/5/1/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | hy | gigaam_multilingual_v2 / rnnt / fp32 / raw / hy / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.17 | 4/2/0/110/116 | 0.82 | 1/5/1/851/857 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.37 | 13/5/0/516/534 | 1.04 | 7/19/7/3150/3176 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.33 | 6/3/1/149/158 | 2.77 | 6/10/9/885/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.59 | 8/3/1/147/158 | 3.00 | 4/11/12/886/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.96 | 8/3/0/147/158 | 2.89 | 6/11/9/884/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / it | file_rest | 30/30 | 0 | 3.56 | 13/6/0/515/534 | 1.10 | 7/21/7/3148/3176 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / it / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.33 | 7/3/0/148/158 | 3.00 | 6/12/9/883/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / it / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.33 | 7/3/0/148/158 | 2.89 | 4/11/11/886/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / e2e / it / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.70 | 6/3/0/149/158 | 2.66 | 4/11/9/886/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.18 | 25/5/3/504/534 | 4.09 | 37/15/78/3124/3176 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.92 | 15/3/4/140/158 | 8.88 | 18/10/52/873/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 13.92 | 15/4/3/139/158 | 8.77 | 16/12/51/873/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 13.29 | 15/3/3/140/158 | 8.21 | 16/14/44/871/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / it | file_rest | 30/30 | 0 | 5.99 | 24/5/3/505/534 | 4.09 | 38/14/78/3124/3176 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / it / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.92 | 15/4/3/139/158 | 8.66 | 18/13/47/870/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / it / 320 ms | native_unpaced_quality | 9/9 | 0 | 14.56 | 17/3/3/138/158 | 9.10 | 16/12/54/873/901 | 0/0 | 0 | 0 | 0 |
| fleurs | it | gigaam_multilingual_v2 / rnnt / fp32 / raw / it / 640 ms | native_unpaced_quality | 9/9 | 0 | 12.66 | 14/3/3/141/158 | 7.66 | 16/12/41/873/901 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 6.79 | 21/4/0/343/368 | 2.16 | 19/32/13/2917/2968 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.74 | 6/0/0/83/89 | 2.04 | 8/6/0/671/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.74 | 6/0/0/83/89 | 1.90 | 6/6/1/673/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.74 | 6/0/0/83/89 | 1.75 | 4/8/0/673/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka | file_rest | 30/30 | 0 | 7.61 | 22/6/0/340/368 | 2.26 | 20/34/13/2914/2968 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 160 ms | native_unpaced_quality | 9/9 | 0 | 7.87 | 7/0/0/82/89 | 1.90 | 5/7/1/673/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.74 | 6/0/0/83/89 | 1.75 | 5/6/1/674/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.62 | 5/0/0/84/89 | 1.61 | 5/6/0/674/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 8.15 | 23/3/4/342/368 | 3.57 | 31/14/61/2923/2968 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.62 | 5/0/0/84/89 | 2.77 | 11/3/5/671/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.74 | 5/0/1/84/89 | 4.23 | 7/4/18/674/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.87 | 5/0/2/84/89 | 4.23 | 6/4/19/675/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka | file_rest | 30/30 | 0 | 8.15 | 23/3/4/342/368 | 3.57 | 31/14/61/2923/2968 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 160 ms | native_unpaced_quality | 9/9 | 0 | 8.99 | 7/0/1/82/89 | 4.38 | 6/6/18/673/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.62 | 4/0/1/85/89 | 3.94 | 7/3/17/675/685 | 0/0 | 0 | 0 | 0 |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.87 | 5/0/2/84/89 | 4.23 | 7/3/19/675/685 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 6.82 | 22/1/1/329/352 | 1.94 | 24/21/7/2639/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 9/0/0/86/95 | 2.67 | 6/12/2/730/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 9/0/0/86/95 | 2.67 | 6/12/2/730/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 9/0/0/86/95 | 2.81 | 7/12/2/729/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_rest | 30/30 | 0 | 5.97 | 19/1/1/332/352 | 1.75 | 22/18/7/2644/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.53 | 10/0/0/85/95 | 3.34 | 9/12/4/727/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 320 ms | native_unpaced_quality | 9/9 | 0 | 11.58 | 11/0/0/84/95 | 3.21 | 7/12/5/729/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 9/0/0/86/95 | 2.81 | 8/11/2/729/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 8.24 | 20/0/9/332/352 | 3.73 | 34/13/53/2637/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 13.68 | 11/0/2/84/95 | 5.48 | 17/14/10/717/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.53 | 10/0/0/85/95 | 2.94 | 6/14/2/728/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 9/0/0/86/95 | 2.94 | 7/13/2/728/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_rest | 30/30 | 0 | 8.24 | 20/0/9/332/352 | 3.69 | 33/13/53/2638/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.53 | 10/0/0/85/95 | 3.48 | 10/12/4/726/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 320 ms | native_unpaced_quality | 9/9 | 0 | 11.58 | 10/0/1/85/95 | 3.88 | 10/12/7/726/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.47 | 8/0/1/87/95 | 3.07 | 9/11/3/728/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 9.09 | 22/0/10/330/352 | 3.50 | 36/5/53/2643/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/95/0/0/95 | 100.00 | 0/748/0/0/748 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 7.95 | 19/0/9/333/352 | 3.32 | 31/6/52/2647/2684 | 0/0 | 0 | 0 | 0 |
| fleurs | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/95/0/0/95 | 100.00 | 0/748/0/0/748 | 0/0 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 6.49 | 12/9/3/349/370 | 3.18 | 7/69/12/2692/2768 | 8/8 | 0 | 1 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.73 | 6/1/0/97/104 | 1.42 | 4/3/4/770/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.65 | 7/1/1/96/104 | 2.45 | 7/3/9/767/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.77 | 5/1/0/98/104 | 1.29 | 3/3/4/771/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky | file_rest | 30/30 | 0 | 6.22 | 11/9/3/350/370 | 3.14 | 7/69/11/2692/2768 | 8/8 | 0 | 1 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.73 | 5/1/1/98/104 | 2.06 | 5/3/8/769/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.65 | 7/1/1/96/104 | 2.45 | 7/3/9/767/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ky / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 6/1/1/97/104 | 2.19 | 6/3/8/768/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 8.92 | 15/9/9/346/370 | 4.84 | 19/68/47/2681/2768 | 8/8 | 0 | 1 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 6/1/1/97/104 | 2.19 | 6/3/8/768/777 | 3/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 6/1/1/97/104 | 2.32 | 6/3/9/768/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 6/1/1/97/104 | 2.19 | 5/4/8/768/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky | file_rest | 30/30 | 0 | 8.92 | 15/9/9/346/370 | 4.84 | 19/68/47/2681/2768 | 8/8 | 0 | 1 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.73 | 5/1/1/98/104 | 2.06 | 5/3/8/769/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 6/1/1/97/104 | 2.32 | 6/3/9/768/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | gigaam_multilingual_v2 / rnnt / fp32 / raw / ky / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.77 | 4/1/1/99/104 | 1.80 | 5/3/6/769/777 | 4/4 | 0 | 0 | 0 |
| fleurs | ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 10.81 | 21/10/9/339/370 | 5.09 | 24/70/47/2674/2768 | 7/8 | 0 | 1 | 0 |
| fleurs | ky | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/104/0/0/104 | 100.00 | 0/777/0/0/777 | 0/4 | 0 | 0 | 0 |
| fleurs | ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 10.27 | 21/9/8/340/370 | 4.95 | 21/70/46/2677/2768 | 8/8 | 0 | 1 | 0 |
| fleurs | ky | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/104/0/0/104 | 100.00 | 0/777/0/0/777 | 0/4 | 0 | 0 | 1 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.42 | 16/1/1/510/527 | 1.36 | 17/23/5/3266/3306 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 8.61 | 10/2/1/139/151 | 2.67 | 6/10/9/920/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.30 | 7/0/1/144/151 | 2.14 | 2/8/10/926/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.31 | 4/0/1/147/151 | 1.71 | 3/8/5/925/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / nl | file_rest | 30/30 | 0 | 3.42 | 16/1/1/510/527 | 1.39 | 18/23/5/3265/3306 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / nl / 160 ms | native_unpaced_quality | 9/9 | 0 | 9.27 | 11/2/1/138/151 | 3.31 | 6/13/12/917/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / nl / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.30 | 7/0/1/144/151 | 2.14 | 2/8/10/926/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / nl / 640 ms | native_unpaced_quality | 9/9 | 0 | 2.65 | 3/0/1/148/151 | 1.60 | 3/7/5/926/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 3.61 | 16/2/1/509/527 | 2.09 | 29/6/34/3271/3306 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 8.61 | 11/1/1/139/151 | 5.24 | 13/2/34/921/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 4.64 | 5/0/2/146/151 | 4.17 | 11/1/27/924/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.64 | 5/0/2/146/151 | 4.38 | 12/3/26/921/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / nl | file_rest | 30/30 | 0 | 3.80 | 17/2/1/508/527 | 2.39 | 29/6/44/3271/3306 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / nl / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.30 | 7/0/1/144/151 | 4.81 | 12/0/33/924/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / nl / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.96 | 7/0/2/144/151 | 5.13 | 11/1/36/924/936 | 0/0 | 0 | 0 | 0 |
| fleurs | nl | gigaam_multilingual_v2 / rnnt / fp32 / raw / nl / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.30 | 6/0/2/145/151 | 5.24 | 12/0/37/924/936 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.98 | 17/1/2/485/503 | 1.10 | 18/12/7/3347/3377 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.84 | 7/1/0/109/117 | 1.15 | 7/1/1/778/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.55 | 10/0/0/107/117 | 1.53 | 9/1/2/776/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.84 | 8/0/0/109/117 | 1.40 | 8/2/1/776/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pl | file_rest | 30/30 | 0 | 2.98 | 13/0/2/490/503 | 0.98 | 16/11/6/3350/3377 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pl / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.84 | 7/1/0/109/117 | 1.02 | 6/1/1/779/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pl / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.98 | 7/0/0/110/117 | 1.02 | 6/1/1/779/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pl / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.84 | 8/0/0/109/117 | 1.15 | 6/1/2/779/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.76 | 24/1/9/478/503 | 4.95 | 38/14/115/3325/3377 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.84 | 8/0/0/109/117 | 1.78 | 7/5/2/774/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 8/0/1/109/117 | 1.53 | 10/1/1/775/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.98 | 7/0/0/110/117 | 1.27 | 7/2/1/777/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / pl | file_rest | 30/30 | 0 | 5.96 | 21/0/9/482/503 | 4.77 | 33/13/115/3331/3377 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / pl / 160 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 8/1/0/108/117 | 1.27 | 8/1/1/777/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / pl / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.13 | 6/0/0/111/117 | 0.89 | 5/1/1/780/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pl | gigaam_multilingual_v2 / rnnt / fp32 / raw / pl / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.69 | 8/0/1/109/117 | 1.65 | 10/1/2/775/786 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 4.20 | 13/5/4/506/524 | 1.68 | 11/28/12/3005/3044 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.94 | 6/1/1/155/162 | 1.08 | 6/3/1/918/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.17 | 7/0/3/155/162 | 1.40 | 10/0/3/917/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.94 | 7/0/1/155/162 | 0.86 | 6/0/2/921/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt | file_rest | 30/30 | 0 | 4.39 | 14/5/4/505/524 | 1.71 | 11/29/12/3004/3044 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 160 ms | native_unpaced_quality | 9/9 | 0 | 3.70 | 5/0/1/157/162 | 0.65 | 5/0/1/922/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 320 ms | native_unpaced_quality | 9/9 | 0 | 4.32 | 5/0/2/157/162 | 0.86 | 5/0/3/922/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.94 | 7/0/1/155/162 | 0.86 | 6/0/2/921/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.11 | 18/2/12/504/524 | 3.22 | 22/14/62/3008/3044 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.32 | 5/1/1/156/162 | 0.97 | 5/3/1/919/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.70 | 5/0/1/157/162 | 0.97 | 5/3/1/919/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.32 | 6/0/1/156/162 | 0.76 | 5/0/2/922/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt | file_rest | 30/30 | 0 | 6.11 | 18/2/12/504/524 | 3.22 | 22/14/62/3008/3044 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 160 ms | native_unpaced_quality | 9/9 | 0 | 3.09 | 4/0/1/158/162 | 0.54 | 4/0/1/923/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.70 | 4/0/2/158/162 | 0.76 | 4/0/3/923/927 | 0/0 | 0 | 0 | 0 |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 640 ms | native_unpaced_quality | 9/9 | 0 | 3.70 | 5/0/1/157/162 | 0.65 | 5/0/1/922/927 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 4.78 | 19/4/2/500/523 | 1.52 | 16/24/7/3061/3101 | 2/2 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 14.19 | 12/5/4/131/148 | 5.30 | 15/27/5/845/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 10/1/2/137/148 | 2.71 | 7/12/5/868/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.76 | 9/1/0/138/148 | 2.37 | 8/12/1/867/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ro | file_rest | 30/30 | 0 | 4.40 | 19/4/0/500/523 | 1.39 | 16/22/5/3063/3101 | 2/2 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ro / 160 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 10/1/2/137/148 | 2.93 | 11/12/3/864/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ro / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 10/1/2/137/148 | 2.82 | 9/13/3/865/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ro / 640 ms | native_unpaced_quality | 9/9 | 0 | 7.43 | 9/1/1/138/148 | 2.25 | 8/12/0/867/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 7.27 | 31/2/5/490/523 | 3.45 | 45/18/44/3038/3101 | 0/2 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 19.59 | 11/14/4/123/148 | 12.06 | 14/87/6/786/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 9.46 | 11/1/2/136/148 | 3.61 | 14/12/6/861/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 12/1/0/135/148 | 3.72 | 14/13/6/860/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / ro | file_rest | 30/30 | 0 | 7.27 | 33/1/4/489/523 | 3.55 | 45/18/47/3038/3101 | 0/2 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / ro / 160 ms | native_unpaced_quality | 9/9 | 0 | 9.46 | 12/1/1/135/148 | 4.74 | 13/16/13/858/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / ro / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 11/1/1/136/148 | 3.61 | 13/12/7/862/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ro | gigaam_multilingual_v2 / rnnt / fp32 / raw / ro / 640 ms | native_unpaced_quality | 9/9 | 0 | 8.78 | 11/1/1/136/148 | 3.49 | 14/10/7/863/887 | 0/0 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 3.29 | 13/1/0/411/425 | 1.60 | 18/17/11/2842/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 7/0/0/113/120 | 2.33 | 9/8/2/797/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 30/30 | 0 | 3.53 | 14/1/0/410/425 | 1.67 | 20/17/11/2840/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 3.93 | 12/8/12/794/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.83 | 6/1/0/113/120 | 3.81 | 11/8/12/795/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 6.12 | 18/1/7/406/425 | 4.14 | 30/0/89/2847/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.09 | 5/0/12/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.33 | 4/0/0/116/120 | 2.09 | 4/0/13/810/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.21 | 5/0/13/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 30/30 | 0 | 6.35 | 19/1/7/405/425 | 4.21 | 32/0/89/2845/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.09 | 5/0/12/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 9/9 | 0 | 3.33 | 4/0/0/116/120 | 2.09 | 4/0/13/810/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 9/9 | 0 | 4.17 | 5/0/0/115/120 | 2.21 | 5/0/13/809/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 30/30 | 0 | 5.41 | 21/1/1/403/425 | 1.91 | 25/18/12/2834/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.83 | 9/4/0/107/120 | 4.79 | 14/14/11/786/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 10.83 | 9/4/0/107/120 | 4.67 | 13/14/11/787/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 8.33 | 8/2/0/110/120 | 3.93 | 12/9/11/793/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 30/30 | 0 | 6.59 | 19/1/8/405/425 | 4.24 | 28/1/93/2848/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 8/3/0/109/120 | 3.19 | 9/5/12/800/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 8.33 | 6/4/0/110/120 | 2.95 | 8/5/11/801/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 2.33 | 6/1/12/807/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 30/30 | 0 | 4.00 | 16/1/0/408/425 | 1.88 | 23/19/12/2835/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 9/9 | 0 | 12.50 | 11/4/0/105/120 | 5.53 | 13/21/11/780/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 10/1/0/109/120 | 4.91 | 14/15/11/785/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 10/2/0/108/120 | 4.79 | 13/15/11/786/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 3/3 | 0 | 0.00 | 0/0/0/37/37 | 0.00 | 0/0/0/251/251 | 1/1 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 30/30 | 0 | 6.59 | 19/0/9/406/425 | 4.28 | 27/1/95/2849/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 9/9 | 0 | 10.00 | 10/2/0/108/120 | 3.81 | 7/11/13/796/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.67 | 7/1/0/112/120 | 2.58 | 6/3/12/805/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 9/9 | 0 | 9.17 | 10/1/0/109/120 | 3.44 | 8/8/12/798/814 | 2/2 | 0 | 0 | 0 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 3/3 | 0 | 2.70 | 1/0/0/36/37 | 0.80 | 0/2/0/249/251 | 1/1 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 8.24 | 27/0/8/398/425 | 4.55 | 31/3/97/2843/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 6.82 | 21/1/7/403/425 | 4.34 | 32/1/92/2844/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 30/30 | 0 | 6.12 | 22/2/2/401/425 | 2.26 | 27/19/19/2831/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 30/30 | 0 | 7.76 | 22/4/7/399/425 | 4.45 | 28/7/93/2842/2877 | 5/5 | 0 | 0 | 0 |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/120/0/0/120 | 100.00 | 0/814/0/0/814 | 0/2 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 5.06 | 16/2/4/417/435 | 2.03 | 20/24/12/2709/2753 | 1/1 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 4.32 | 5/0/1/134/139 | 1.77 | 6/1/8/842/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 5.76 | 6/1/1/132/139 | 2.59 | 9/0/13/840/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.04 | 5/1/1/133/139 | 2.12 | 6/0/12/843/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tg | file_rest | 30/30 | 0 | 5.06 | 16/2/4/417/435 | 2.03 | 20/24/12/2709/2753 | 1/1 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tg / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.88 | 3/0/1/136/139 | 1.18 | 3/0/7/846/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tg / 320 ms | native_unpaced_quality | 9/9 | 0 | 2.88 | 3/0/1/136/139 | 1.30 | 5/0/6/844/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tg / 640 ms | native_unpaced_quality | 9/9 | 0 | 5.04 | 5/1/1/133/139 | 2.12 | 6/0/12/843/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 7.59 | 21/3/9/411/435 | 4.21 | 35/20/61/2698/2753 | 1/1 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 6.47 | 7/1/1/131/139 | 3.77 | 11/0/21/838/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 7.19 | 8/1/1/130/139 | 4.36 | 16/0/21/833/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.47 | 7/1/1/131/139 | 3.77 | 11/0/21/838/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / tg | file_rest | 30/30 | 0 | 7.59 | 21/3/9/411/435 | 4.21 | 35/20/61/2698/2753 | 1/1 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / tg / 160 ms | native_unpaced_quality | 9/9 | 0 | 7.19 | 8/1/1/130/139 | 3.89 | 11/0/22/838/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / tg / 320 ms | native_unpaced_quality | 9/9 | 0 | 6.47 | 7/1/1/131/139 | 3.77 | 11/0/21/838/849 | 0/0 | 0 | 0 | 0 |
| fleurs | tg | gigaam_multilingual_v2 / rnnt / fp32 / raw / tg / 640 ms | native_unpaced_quality | 9/9 | 0 | 6.47 | 7/1/1/131/139 | 3.77 | 11/0/21/838/849 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 8.56 | 25/12/1/407/444 | 2.20 | 15/48/11/3298/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 18.90 | 17/2/5/108/127 | 9.76 | 30/14/39/806/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 12.60 | 12/3/1/112/127 | 6.47 | 23/15/17/812/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 11.81 | 11/4/0/112/127 | 4.24 | 16/11/9/823/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz | file_rest | 30/30 | 0 | 9.23 | 27/13/1/404/444 | 2.35 | 15/53/11/3293/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 160 ms | native_unpaced_quality | 9/9 | 0 | 14.17 | 15/2/1/110/127 | 6.12 | 13/11/28/826/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 320 ms | native_unpaced_quality | 9/9 | 0 | 11.81 | 13/2/0/112/127 | 5.29 | 12/9/24/829/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 640 ms | native_unpaced_quality | 9/9 | 0 | 10.24 | 11/2/0/114/127 | 4.24 | 9/9/18/832/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 10.36 | 30/7/9/407/444 | 4.25 | 29/33/81/3299/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 20.47 | 19/2/5/106/127 | 11.88 | 50/13/38/787/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 16.54 | 15/2/4/110/127 | 7.53 | 12/12/40/826/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 16.54 | 15/2/4/110/127 | 8.00 | 13/11/44/826/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz | file_rest | 30/30 | 0 | 11.49 | 33/8/10/403/444 | 4.49 | 28/37/86/3296/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 160 ms | native_unpaced_quality | 9/9 | 0 | 17.32 | 15/2/5/110/127 | 8.59 | 19/10/44/821/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 320 ms | native_unpaced_quality | 9/9 | 0 | 15.75 | 14/2/4/111/127 | 7.65 | 15/9/41/826/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 640 ms | native_unpaced_quality | 9/9 | 0 | 14.96 | 13/2/4/112/127 | 7.88 | 15/9/43/826/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 30/30 | 0 | 17.34 | 58/8/11/378/444 | 5.30 | 49/46/83/3266/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/127/0/0/127 | 100.00 | 0/850/0/0/850 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 30/30 | 0 | 14.41 | 46/7/11/391/444 | 5.03 | 44/41/84/3276/3361 | 0/0 | 0 | 0 | 0 |
| fleurs | uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/127/0/0/127 | 100.00 | 0/850/0/0/850 | 0/0 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 30/30 | 0 | 1.74 | 6/0/0/339/345 | 0.33 | 2/4/1/2129/2135 | 8/10 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.70 | 2/0/1/109/111 | 0.29 | 0/0/2/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 1.80 | 2/0/0/109/111 | 0.29 | 0/1/1/697/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.80 | 2/0/0/109/111 | 0.29 | 0/1/1/697/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tt | file_rest | 30/30 | 0 | 1.74 | 6/0/0/339/345 | 0.33 | 2/4/1/2129/2135 | 8/10 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tt / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.70 | 2/0/1/109/111 | 0.29 | 0/0/2/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tt / 320 ms | native_unpaced_quality | 9/9 | 0 | 0.90 | 1/0/0/110/111 | 0.14 | 0/0/1/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / tt / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.80 | 2/0/0/109/111 | 0.29 | 0/1/1/697/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 30/30 | 0 | 1.45 | 5/0/0/340/345 | 0.28 | 1/4/1/2130/2135 | 9/10 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.70 | 2/0/1/109/111 | 0.29 | 0/0/2/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 0.90 | 1/0/0/110/111 | 0.14 | 0/0/1/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.80 | 2/0/0/109/111 | 0.29 | 0/1/1/697/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / tt | file_rest | 30/30 | 0 | 1.45 | 5/0/0/340/345 | 0.28 | 1/4/1/2130/2135 | 9/10 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / tt / 160 ms | native_unpaced_quality | 9/9 | 0 | 2.70 | 2/0/1/109/111 | 0.29 | 0/0/2/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / tt / 320 ms | native_unpaced_quality | 9/9 | 0 | 0.90 | 1/0/0/110/111 | 0.14 | 0/0/1/698/698 | 2/2 | 0 | 0 | 0 |
| tatsc_audiobook | tt | gigaam_multilingual_v2 / rnnt / fp32 / raw / tt / 640 ms | native_unpaced_quality | 9/9 | 0 | 1.80 | 2/0/0/109/111 | 0.29 | 0/1/1/697/698 | 2/2 | 0 | 0 | 0 |

## Timing and process resources (successful requests only)

All request failures and missing observations remain in the tables. Each metric cell is observed/eligible successes: min / median / max / arithmetic mean. RTF is transport wall seconds/audio seconds; for paced sessions it includes sending time. First partial and Stop-to-first-post-Stop-final are reception clocks, not human word onset; only paced rows support a pacing interpretation. No partial/final time is invented for absent events. VmHWM is cumulative process high-water (KiB), VmRSS a process snapshot (KiB), not per-utterance allocation. Two-owner process CPU cannot be attributed to either request. Cold CLI elapsed/CPU/max RSS include process startup; warm REST dedicated repeats and server startup readiness remain separate. Timing repeats are not new quality samples. Fixed paced timing subset RU/EN/KK/KA/PT only.

| Corpus | Language | Profile / context | Mode | Attempted/planned | Failed | Wall s | RTF | First partial s (paced) | Stop → final s (paced) | CPU s | VmHWM KiB | VmRSS KiB | CLI elapsed s | CLI CPU s | CLI peak RSS KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.980/1.983/1.987/1.983 | 3/3: 0.308/0.309/0.309/0.309 | not paced | not paced | 3/3: 1.980/1.980/1.980/1.980 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.764/7.829/7.999/7.864 | 3/3: 1.209/1.220/1.246/1.225 | 3/3: 1.654/1.661/1.769/1.695 | 3/3: 1.340/1.406/1.575/1.440 | 3/3: 7.580/7.640/7.820/7.680 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.854/6.861/6.867/6.861 | 3/3: 1.068/1.069/1.070/1.069 | 3/3: 1.507/1.529/1.530/1.522 | 3/3: 0.431/0.437/0.443/0.437 | 3/3: 4.800/4.910/5.080/4.930 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.050/7.057/7.058/7.055 | 3/3: 1.098/1.099/1.099/1.099 | 3/3: 1.610/1.622/1.626/1.619 | 3/3: 0.627/0.633/0.635/0.632 | 3/3: 3.610/3.680/3.710/3.667 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest_timing | 3/3 | 0 | 3/3: 1.980/1.981/1.983/1.981 | 3/3: 0.308/0.309/0.309/0.309 | not paced | not paced | 3/3: 1.980/1.980/1.980/1.980 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.761/7.896/8.236/7.964 | 3/3: 1.209/1.230/1.283/1.241 | 3/3: 1.684/1.695/1.702/1.694 | 3/3: 1.337/1.472/1.812/1.541 | 3/3: 7.580/7.710/8.060/7.783 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.841/6.864/6.894/6.866 | 3/3: 1.066/1.069/1.074/1.069 | 3/3: 1.509/1.528/1.538/1.525 | 3/3: 0.418/0.441/0.470/0.443 | 3/3: 4.760/5.000/5.190/4.983 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.060/7.077/7.086/7.074 | 3/3: 1.100/1.102/1.104/1.102 | 3/3: 1.608/1.615/1.619/1.614 | 3/3: 0.637/0.653/0.662/0.651 | 3/3: 3.630/3.700/3.710/3.680 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11538032.000/11538160.000/11538053.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.970/1.976/1.976/1.974 | 3/3: 0.307/0.308/0.308/0.307 | not paced | not paced | 3/3: 1.970/1.970/1.970/1.970 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.921/7.942/7.953/7.939 | 3/3: 1.234/1.237/1.239/1.237 | 3/3: 1.678/1.679/1.687/1.682 | 3/3: 1.498/1.516/1.529/1.515 | 3/3: 7.710/7.720/7.740/7.723 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.858/6.859/6.860/6.859 | 3/3: 1.068/1.068/1.069/1.068 | 3/3: 1.508/1.511/1.512/1.511 | 3/3: 0.434/0.436/0.436/0.435 | 3/3: 4.830/4.850/4.880/4.853 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.055/7.059/7.061/7.058 | 3/3: 1.099/1.099/1.100/1.099 | 3/3: 1.608/1.609/1.609/1.609 | 3/3: 0.632/0.636/0.636/0.635 | 3/3: 3.600/3.620/3.680/3.633 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest_timing | 3/3 | 0 | 3/3: 1.970/1.970/1.977/1.972 | 3/3: 0.307/0.307/0.308/0.307 | not paced | not paced | 3/3: 1.970/1.970/1.970/1.970 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.858/7.929/7.947/7.911 | 3/3: 1.224/1.235/1.238/1.232 | 3/3: 1.664/1.665/1.670/1.666 | 3/3: 1.434/1.502/1.523/1.487 | 3/3: 7.670/7.740/7.770/7.727 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.854/6.858/6.866/6.859 | 3/3: 1.068/1.068/1.070/1.068 | 3/3: 1.510/1.511/1.511/1.511 | 3/3: 0.430/0.435/0.443/0.436 | 3/3: 4.800/4.830/4.840/4.823 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.055/7.057/7.068/7.060 | 3/3: 1.099/1.099/1.101/1.100 | 3/3: 1.608/1.617/1.621/1.615 | 3/3: 0.632/0.633/0.645/0.637 | 3/3: 3.630/3.640/3.640/3.637 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 11.525/11.525/11.525/11.525 | 1/1: 1.795/1.795/1.795/1.795 | 1/1: 3.063/3.063/3.063/3.063 | 1/1: 2.394/2.394/2.394/2.394 | 0/1: —/—/—/— | 1/1: 11515352.000/11515352.000/11515352.000/11515352.000 | 1/1: 11515352.000/11515352.000/11515352.000/11515352.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e | file_rest_timing | 3/3 | 0 | 3/3: 0.614/0.616/0.616/0.615 | 3/3: 0.096/0.096/0.096/0.096 | not paced | not paced | 3/3: 0.610/0.610/0.630/0.617 | 3/3: 2420080.000/2420080.000/2420080.000/2420080.000 | 3/3: 1587488.000/1587488.000/1587488.000/1587488.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.514/6.516/6.519/6.516 | 3/3: 1.015/1.015/1.015/1.015 | 3/3: 1.017/1.018/1.018/1.017 | 3/3: 0.091/0.093/0.096/0.093 | 3/3: 2.320/2.360/2.370/2.350 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678852.000/2678856.000/2678856.000/2678854.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.538/6.544/6.553/6.545 | 3/3: 1.018/1.019/1.021/1.019 | 3/3: 1.030/1.030/1.031/1.030 | 3/3: 0.114/0.120/0.130/0.122 | 3/3: 1.470/1.470/1.500/1.480 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678852.000/2678856.000/2678856.000/2678854.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.604/6.606/6.622/6.611 | 3/3: 1.029/1.029/1.031/1.030 | 3/3: 1.380/1.380/1.381/1.381 | 3/3: 0.180/0.183/0.199/0.187 | 3/3: 1.120/1.130/1.140/1.130 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678852.000/2678856.000/2678856.000/2678854.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw | file_rest_timing | 3/3 | 0 | 3/3: 0.614/0.616/0.618/0.616 | 3/3: 0.096/0.096/0.096/0.096 | not paced | not paced | 3/3: 0.610/0.620/0.620/0.617 | 3/3: 2420172.000/2420172.000/2420172.000/2420172.000 | 3/3: 1588256.000/1588256.000/1588256.000/1588256.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.513/6.524/6.526/6.521 | 3/3: 1.014/1.016/1.017/1.016 | 3/3: 1.016/1.017/1.018/1.017 | 3/3: 0.090/0.101/0.102/0.098 | 3/3: 2.290/2.300/2.360/2.317 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682688.000/2682816.000/2682816.000/2682773.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.536/6.537/6.553/6.542 | 3/3: 1.018/1.018/1.021/1.019 | 3/3: 1.028/1.030/1.030/1.029 | 3/3: 0.113/0.114/0.130/0.119 | 3/3: 1.440/1.440/1.460/1.447 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682688.000/2682816.000/2682816.000/2682773.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.601/6.602/6.612/6.605 | 3/3: 1.028/1.028/1.030/1.029 | 3/3: 1.381/1.381/1.382/1.381 | 3/3: 0.179/0.180/0.189/0.182 | 3/3: 1.100/1.110/1.120/1.110 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682688.000/2682816.000/2682824.000/2682776.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 8.564/8.564/8.564/8.564 | 1/1: 1.334/1.334/1.334/1.334 | 1/1: 1.096/1.096/1.096/1.096 | 1/1: 0.117/0.117/0.117/0.117 | 0/1: —/—/—/— | 1/1: 3560788.000/3560788.000/3560788.000/3560788.000 | 1/1: 2683544.000/2683544.000/2683544.000/2683544.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e | file_rest_timing | 3/3 | 0 | 3/3: 0.621/0.621/0.622/0.621 | 3/3: 0.097/0.097/0.097/0.097 | not paced | not paced | 3/3: 0.620/0.620/0.620/0.620 | 3/3: 2410824.000/2410824.000/2410824.000/2410824.000 | 3/3: 1561964.000/1561964.000/1561964.000/1561964.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.515/6.516/6.533/6.521 | 3/3: 1.015/1.015/1.018/1.016 | 3/3: 1.336/1.337/1.338/1.337 | 3/3: 0.092/0.093/0.109/0.098 | 3/3: 2.290/2.300/2.350/2.313 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675244.000/2675264.000/2675264.000/2675257.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.536/6.540/6.541/6.539 | 3/3: 1.018/1.019/1.019/1.019 | 3/3: 1.349/1.349/1.353/1.350 | 3/3: 0.112/0.117/0.118/0.116 | 3/3: 1.430/1.440/1.450/1.440 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675244.000/2675264.000/2675264.000/2675257.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.601/6.601/6.601/6.601 | 3/3: 1.028/1.028/1.028/1.028 | 3/3: 1.380/1.382/1.382/1.382 | 3/3: 0.177/0.178/0.178/0.178 | 3/3: 1.100/1.120/1.130/1.117 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675260.000/2675264.000/2675264.000/2675262.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw | file_rest_timing | 3/3 | 0 | 3/3: 0.624/0.624/0.625/0.624 | 3/3: 0.097/0.097/0.097/0.097 | not paced | not paced | 3/3: 0.620/0.620/0.630/0.623 | 3/3: 2410880.000/2410880.000/2410880.000/2410880.000 | 3/3: 1561676.000/1561676.000/1561676.000/1561676.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.511/6.512/6.514/6.513 | 3/3: 1.014/1.014/1.015/1.014 | 3/3: 1.337/1.338/1.339/1.338 | 3/3: 0.088/0.089/0.091/0.089 | 3/3: 2.280/2.290/2.300/2.290 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650756.000/2650756.000/2650752.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.539/6.541/6.546/6.542 | 3/3: 1.019/1.019/1.020/1.019 | 3/3: 1.349/1.351/1.352/1.351 | 3/3: 0.116/0.118/0.123/0.119 | 3/3: 1.450/1.460/1.460/1.457 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650756.000/2650756.000/2650752.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.601/6.602/6.602/6.602 | 3/3: 1.028/1.028/1.028/1.028 | 3/3: 1.380/1.381/1.382/1.381 | 3/3: 0.177/0.179/0.179/0.178 | 3/3: 1.110/1.110/1.120/1.113 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650756.000/2650756.000/2650752.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 8.560/8.560/8.560/8.560 | 1/1: 1.333/1.333/1.333/1.333 | 1/1: 1.420/1.420/1.420/1.420 | 1/1: 0.114/0.114/0.114/0.114 | 0/1: —/—/—/— | 1/1: 3525216.000/3525216.000/3525216.000/3525216.000 | 1/1: 2651472.000/2651472.000/2651472.000/2651472.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 0.497/0.498/0.498/0.498 | 3/3: 0.077/0.077/0.078/0.078 | not paced | not paced | 3/3: 0.490/0.500/0.500/0.497 | 3/3: 682200.000/682200.000/682200.000/682200.000 | 3/3: 574260.000/574260.000/574260.000/574260.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 1.283/1.284/1.294/1.287 | 3/3: 0.200/0.200/0.201/0.200 | not paced | not paced | 3/3: 1.280/1.280/1.280/1.280 | 3/3: 2296384.000/2296384.000/2296384.000/2296384.000 | 3/3: 1268760.000/1268760.000/1268760.000/1268760.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest_timing | 3/3 | 0 | 3/3: 2.318/2.319/2.323/2.320 | 3/3: 0.307/0.307/0.307/0.307 | not paced | not paced | 3/3: 2.310/2.320/2.330/2.320 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 8.824/9.234/9.591/9.216 | 3/3: 1.167/1.221/1.269/1.219 | 3/3: 2.169/2.239/2.295/2.234 | 3/3: 1.261/1.670/2.027/1.653 | 3/3: 8.650/9.050/9.400/9.033 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.811/7.814/7.826/7.817 | 3/3: 1.033/1.034/1.035/1.034 | 3/3: 2.149/2.151/2.155/2.152 | 3/3: 0.248/0.251/0.263/0.254 | 3/3: 5.490/5.500/5.560/5.517 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.891/7.900/7.901/7.897 | 3/3: 1.044/1.045/1.045/1.045 | 3/3: 2.251/2.253/2.257/2.254 | 3/3: 0.324/0.332/0.335/0.331 | 3/3: 3.970/4.010/4.020/4.000 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka | file_rest_timing | 3/3 | 0 | 3/3: 2.319/2.322/2.327/2.323 | 3/3: 0.307/0.307/0.308/0.307 | not paced | not paced | 3/3: 2.320/2.320/2.320/2.320 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 9.082/9.174/9.543/9.266 | 3/3: 1.201/1.213/1.262/1.226 | 3/3: 2.035/2.067/2.372/2.158 | 3/3: 1.518/1.609/1.977/1.701 | 3/3: 8.890/8.990/9.360/9.080 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.815/7.815/7.835/7.822 | 3/3: 1.034/1.034/1.036/1.035 | 3/3: 1.826/1.830/1.850/1.836 | 3/3: 0.251/0.252/0.272/0.258 | 3/3: 5.470/5.620/5.770/5.620 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ka / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.886/7.888/7.893/7.889 | 3/3: 1.043/1.043/1.044/1.044 | 3/3: 2.256/2.260/2.262/2.259 | 3/3: 0.319/0.322/0.327/0.323 | 3/3: 3.950/3.960/4.060/3.990 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest_timing | 3/3 | 0 | 3/3: 2.307/2.308/2.314/2.309 | 3/3: 0.305/0.305/0.306/0.305 | not paced | not paced | 3/3: 2.300/2.300/2.310/2.303 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 9.214/9.233/9.248/9.232 | 3/3: 1.219/1.221/1.223/1.221 | 3/3: 2.210/2.231/2.244/2.228 | 3/3: 1.651/1.669/1.685/1.668 | 3/3: 8.980/9.030/9.050/9.020 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.821/7.825/7.826/7.824 | 3/3: 1.034/1.035/1.035/1.035 | 3/3: 2.151/2.152/2.161/2.154 | 3/3: 0.257/0.262/0.263/0.261 | 3/3: 5.490/5.520/5.590/5.533 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.888/7.888/7.890/7.888 | 3/3: 1.043/1.043/1.044/1.043 | 3/3: 2.248/2.251/2.252/2.250 | 3/3: 0.321/0.321/0.322/0.321 | 3/3: 3.940/3.950/3.990/3.960 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka | file_rest_timing | 3/3 | 0 | 3/3: 2.312/2.325/2.327/2.321 | 3/3: 0.306/0.308/0.308/0.307 | not paced | not paced | 3/3: 2.310/2.330/2.330/2.323 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 9.249/9.294/9.313/9.286 | 3/3: 1.223/1.229/1.232/1.228 | 3/3: 2.043/2.067/2.083/2.064 | 3/3: 1.684/1.731/1.750/1.722 | 3/3: 9.020/9.090/9.100/9.070 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.817/7.818/7.822/7.819 | 3/3: 1.034/1.034/1.035/1.034 | 3/3: 1.827/1.830/1.833/1.830 | 3/3: 0.253/0.254/0.258/0.255 | 3/3: 5.510/5.520/5.540/5.523 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ka | gigaam_multilingual_v2 / rnnt / fp32 / raw / ka / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.890/7.891/7.901/7.894 | 3/3: 1.044/1.044/1.045/1.044 | 3/3: 2.249/2.249/2.250/2.249 | 3/3: 0.323/0.323/0.334/0.327 | 3/3: 3.940/3.960/3.980/3.960 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.903/1.907/1.918/1.909 | 3/3: 0.305/0.306/0.307/0.306 | not paced | not paced | 3/3: 1.890/1.900/1.920/1.903 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.366/7.497/7.600/7.488 | 3/3: 1.181/1.201/1.218/1.200 | 3/3: 1.860/1.866/1.885/1.870 | 3/3: 1.123/1.254/1.356/1.244 | 3/3: 7.170/7.320/7.420/7.303 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.536/6.538/6.541/6.538 | 3/3: 1.047/1.048/1.048/1.048 | 3/3: 1.827/1.827/1.831/1.828 | 3/3: 0.292/0.294/0.298/0.295 | 3/3: 4.540/4.580/4.660/4.593 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.563/6.566/6.570/6.566 | 3/3: 1.052/1.052/1.053/1.052 | 3/3: 1.612/1.623/1.624/1.620 | 3/3: 0.316/0.319/0.323/0.320 | 3/3: 3.250/3.290/3.320/3.287 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_cli_cold | 3/3 | 0 | 3/3: 14.557/14.605/15.666/14.943 | 3/3: 2.333/2.341/2.511/2.395 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 14.550/14.570/15.630/14.917 | 3/3: 13.830/13.950/14.410/14.063 | 3/3: 7908744.000/7908800.000/7909080.000/7908874.667 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_rest_timing | 3/3 | 0 | 3/3: 1.904/1.908/1.915/1.909 | 3/3: 0.305/0.306/0.307/0.306 | not paced | not paced | 3/3: 1.900/1.910/1.910/1.907 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.195/7.366/7.420/7.327 | 3/3: 1.153/1.180/1.189/1.174 | 3/3: 1.599/1.636/1.661/1.632 | 3/3: 0.952/1.123/1.177/1.084 | 3/3: 7.010/7.190/7.240/7.147 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.524/6.562/6.580/6.556 | 3/3: 1.046/1.052/1.055/1.051 | 3/3: 1.508/1.508/1.511/1.509 | 3/3: 0.281/0.319/0.336/0.312 | 3/3: 4.470/4.560/4.640/4.557 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.565/6.568/6.571/6.568 | 3/3: 1.052/1.053/1.053/1.053 | 3/3: 1.605/1.608/1.609/1.608 | 3/3: 0.317/0.322/0.323/0.321 | 3/3: 3.270/3.280/3.320/3.290 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.901/1.902/1.903/1.902 | 3/3: 0.305/0.305/0.305/0.305 | not paced | not paced | 3/3: 1.900/1.900/1.900/1.900 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.483/7.525/7.538/7.515 | 3/3: 1.199/1.206/1.208/1.204 | 3/3: 1.841/1.850/1.858/1.850 | 3/3: 1.240/1.281/1.293/1.272 | 3/3: 7.290/7.330/7.350/7.323 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.537/6.544/6.552/6.544 | 3/3: 1.048/1.049/1.050/1.049 | 3/3: 1.830/1.831/1.833/1.831 | 3/3: 0.293/0.301/0.309/0.301 | 3/3: 4.620/4.640/4.650/4.637 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.568/6.570/6.574/6.571 | 3/3: 1.053/1.053/1.053/1.053 | 3/3: 1.608/1.609/1.617/1.611 | 3/3: 0.322/0.325/0.327/0.325 | 3/3: 3.270/3.280/3.290/3.280 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_cli_cold | 3/3 | 0 | 3/3: 13.903/16.118/16.384/15.468 | 3/3: 2.228/2.583/2.626/2.479 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 13.850/16.110/16.370/15.443 | 3/3: 13.830/14.170/14.870/14.290 | 3/3: 7908276.000/7908876.000/7925196.000/7914116.000 |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_rest_timing | 3/3 | 0 | 3/3: 1.895/1.904/1.906/1.902 | 3/3: 0.304/0.305/0.305/0.305 | not paced | not paced | 3/3: 1.890/1.900/1.900/1.897 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.514/7.518/7.532/7.521 | 3/3: 1.204/1.205/1.207/1.205 | 3/3: 1.653/1.665/1.666/1.661 | 3/3: 1.271/1.275/1.289/1.278 | 3/3: 7.310/7.310/7.340/7.320 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.537/6.541/6.544/6.541 | 3/3: 1.048/1.048/1.049/1.048 | 3/3: 1.509/1.512/1.517/1.513 | 3/3: 0.293/0.298/0.301/0.297 | 3/3: 4.590/4.590/4.590/4.590 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.572/6.573/6.608/6.584 | 3/3: 1.053/1.053/1.059/1.055 | 3/3: 1.610/1.610/1.612/1.611 | 3/3: 0.326/0.327/0.363/0.338 | 3/3: 3.300/3.330/3.330/3.320 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 0.475/0.476/0.478/0.476 | 3/3: 0.076/0.076/0.077/0.076 | not paced | not paced | 3/3: 0.470/0.470/0.480/0.473 | 3/3: 682200.000/682200.000/682200.000/682200.000 | 3/3: 574260.000/574260.000/574260.000/574260.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 1.234/1.234/1.234/1.234 | 3/3: 0.198/0.198/0.198/0.198 | not paced | not paced | 3/3: 1.230/1.230/1.240/1.233 | 3/3: 2296384.000/2296384.000/2296384.000/2296384.000 | 3/3: 1268760.000/1268760.000/1268760.000/1268760.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest_timing | 3/3 | 0 | 3/3: 2.180/2.191/2.191/2.187 | 3/3: 0.308/0.309/0.310/0.309 | not paced | not paced | 3/3: 2.170/2.180/2.180/2.177 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 8.210/8.495/8.654/8.453 | 3/3: 1.160/1.200/1.222/1.194 | 3/3: 2.489/2.562/2.602/2.551 | 3/3: 1.126/1.412/1.571/1.370 | 3/3: 8.030/8.310/8.470/8.270 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.496/7.505/7.506/7.502 | 3/3: 1.059/1.060/1.060/1.060 | 3/3: 2.467/2.471/2.475/2.471 | 3/3: 0.413/0.422/0.422/0.419 | 3/3: 5.210/5.250/5.320/5.260 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.694/7.701/7.713/7.703 | 3/3: 1.087/1.088/1.089/1.088 | 3/3: 2.245/2.255/2.259/2.253 | 3/3: 0.610/0.616/0.629/0.618 | 3/3: 3.940/3.940/4.010/3.963 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt | file_rest_timing | 3/3 | 0 | 3/3: 2.169/2.177/2.178/2.175 | 3/3: 0.306/0.308/0.308/0.307 | not paced | not paced | 3/3: 2.170/2.170/2.170/2.170 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 8.336/8.475/8.499/8.436 | 3/3: 1.177/1.197/1.200/1.192 | 3/3: 2.358/2.382/2.389/2.376 | 3/3: 1.253/1.391/1.415/1.353 | 3/3: 8.150/8.300/8.320/8.257 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.488/7.495/7.504/7.496 | 3/3: 1.058/1.059/1.060/1.059 | 3/3: 2.147/2.147/2.148/2.147 | 3/3: 0.404/0.411/0.421/0.412 | 3/3: 5.130/5.250/5.290/5.223 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / e2e / pt / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.681/7.701/7.717/7.699 | 3/3: 1.085/1.088/1.090/1.087 | 3/3: 2.241/2.251/2.259/2.250 | 3/3: 0.596/0.617/0.633/0.615 | 3/3: 3.850/3.960/4.000/3.937 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest_timing | 3/3 | 0 | 3/3: 2.162/2.174/2.183/2.173 | 3/3: 0.305/0.307/0.308/0.307 | not paced | not paced | 3/3: 2.160/2.170/2.190/2.173 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 8.616/8.641/8.653/8.637 | 3/3: 1.217/1.220/1.222/1.220 | 3/3: 2.611/2.611/2.617/2.613 | 3/3: 1.533/1.558/1.570/1.554 | 3/3: 8.410/8.420/8.470/8.433 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.496/7.500/7.500/7.499 | 3/3: 1.059/1.059/1.059/1.059 | 3/3: 2.471/2.471/2.472/2.471 | 3/3: 0.413/0.416/0.416/0.415 | 3/3: 5.250/5.280/5.290/5.273 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.693/7.695/7.703/7.697 | 3/3: 1.087/1.087/1.088/1.087 | 3/3: 2.246/2.254/2.257/2.252 | 3/3: 0.609/0.611/0.620/0.613 | 3/3: 3.930/3.960/3.960/3.950 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt | file_rest_timing | 3/3 | 0 | 3/3: 2.162/2.164/2.169/2.165 | 3/3: 0.305/0.306/0.306/0.306 | not paced | not paced | 3/3: 2.150/2.160/2.160/2.157 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 8.658/8.676/8.685/8.673 | 3/3: 1.223/1.225/1.227/1.225 | 3/3: 2.411/2.416/2.420/2.416 | 3/3: 1.575/1.592/1.602/1.589 | 3/3: 8.440/8.480/8.490/8.470 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.500/7.500/7.504/7.501 | 3/3: 1.059/1.059/1.060/1.060 | 3/3: 2.149/2.149/2.151/2.150 | 3/3: 0.416/0.417/0.420/0.418 | 3/3: 5.280/5.320/5.320/5.307 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | pt | gigaam_multilingual_v2 / rnnt / fp32 / raw / pt / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.689/7.700/7.747/7.712 | 3/3: 1.086/1.088/1.094/1.089 | 3/3: 2.250/2.253/2.253/2.252 | 3/3: 0.604/0.615/0.662/0.627 | 3/3: 3.930/3.950/4.010/3.963 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_cli_cold | 3/3 | 0 | 3/3: 15.067/15.111/20.680/16.953 | 3/3: 2.537/2.544/3.482/2.854 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 15.020/15.060/20.650/16.910 | 3/3: 14.010/14.240/15.170/14.473 | 3/3: 7908620.000/7908780.000/7944796.000/7920732.000 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.833/1.835/1.837/1.835 | 3/3: 0.309/0.309/0.309/0.309 | not paced | not paced | 3/3: 1.830/1.840/1.840/1.837 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.201/7.285/7.877/7.454 | 3/3: 1.212/1.226/1.326/1.255 | 3/3: 1.774/1.851/2.004/1.876 | 3/3: 1.258/1.342/1.933/1.511 | 3/3: 7.020/7.100/7.700/7.273 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.220/6.227/6.227/6.225 | 3/3: 1.047/1.048/1.048/1.048 | 3/3: 1.827/1.831/1.886/1.848 | 3/3: 0.277/0.283/0.284/0.282 | 3/3: 4.400/4.420/4.430/4.417 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.416/6.418/6.421/6.418 | 3/3: 1.080/1.080/1.081/1.081 | 3/3: 2.250/2.252/2.261/2.254 | 3/3: 0.472/0.475/0.478/0.475 | 3/3: 3.280/3.330/3.410/3.340 | 3/3: 11538084.000/11538084.000/11538160.000/11538109.333 | 3/3: 11537968.000/11537968.000/11538160.000/11538032.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest_timing | 3/3 | 0 | 3/3: 1.840/1.850/1.861/1.850 | 3/3: 0.310/0.311/0.313/0.311 | not paced | not paced | 3/3: 1.830/1.850/1.850/1.843 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 3/3: 8054544.000/8054544.000/8054544.000/8054544.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.178/7.196/7.201/7.192 | 3/3: 1.208/1.212/1.212/1.211 | 3/3: 1.784/1.834/1.835/1.818 | 3/3: 1.234/1.253/1.257/1.248 | 3/3: 7.000/7.020/7.030/7.017 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.211/6.218/6.227/6.218 | 3/3: 1.046/1.047/1.048/1.047 | 3/3: 1.827/1.829/1.830/1.829 | 3/3: 0.267/0.271/0.283/0.274 | 3/3: 4.290/4.350/4.360/4.333 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.403/6.415/6.435/6.418 | 3/3: 1.078/1.080/1.083/1.080 | 3/3: 2.245/2.252/2.351/2.283 | 3/3: 0.459/0.472/0.492/0.475 | 3/3: 3.240/3.300/3.510/3.350 | 3/3: 11538084.000/11538160.000/11538160.000/11538134.667 | 3/3: 11537968.000/11538160.000/11538160.000/11538096.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_cli_cold | 3/3 | 0 | 3/3: 14.807/17.013/17.330/16.383 | 3/3: 2.493/2.864/2.918/2.758 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 14.750/16.980/17.290/16.340 | 3/3: 13.920/13.960/15.030/14.303 | 3/3: 7892688.000/7908584.000/7909624.000/7903632.000 |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest_timing | 3/3 | 0 | 3/3: 1.823/1.826/1.833/1.827 | 3/3: 0.307/0.307/0.309/0.308 | not paced | not paced | 3/3: 1.820/1.820/1.830/1.823 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.334/7.348/7.361/7.348 | 3/3: 1.235/1.237/1.239/1.237 | 3/3: 1.853/1.859/1.880/1.864 | 3/3: 1.391/1.405/1.418/1.405 | 3/3: 7.120/7.150/7.170/7.147 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.215/6.232/6.232/6.226 | 3/3: 1.046/1.049/1.049/1.048 | 3/3: 1.835/1.839/1.839/1.838 | 3/3: 0.271/0.289/0.289/0.283 | 3/3: 4.360/4.370/4.380/4.370 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.415/6.420/6.425/6.420 | 3/3: 1.080/1.081/1.082/1.081 | 3/3: 2.249/2.252/2.255/2.252 | 3/3: 0.472/0.477/0.483/0.477 | 3/3: 3.290/3.290/3.300/3.293 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest_timing | 3/3 | 0 | 3/3: 1.823/1.826/1.832/1.827 | 3/3: 0.307/0.307/0.308/0.308 | not paced | not paced | 3/3: 1.830/1.830/1.830/1.830 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 3/3: 8070980.000/8070980.000/8070980.000/8070980.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 7.317/7.353/7.392/7.354 | 3/3: 1.232/1.238/1.244/1.238 | 3/3: 1.835/1.849/1.865/1.850 | 3/3: 1.374/1.409/1.448/1.410 | 3/3: 7.120/7.160/7.190/7.157 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.218/6.221/6.227/6.222 | 3/3: 1.047/1.047/1.048/1.047 | 3/3: 1.830/1.831/1.832/1.831 | 3/3: 0.274/0.277/0.284/0.278 | 3/3: 4.360/4.400/4.410/4.390 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.415/6.415/6.423/6.418 | 3/3: 1.080/1.080/1.081/1.080 | 3/3: 2.250/2.252/2.255/2.252 | 3/3: 0.472/0.472/0.480/0.475 | 3/3: 3.290/3.300/3.300/3.297 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 3/3: 11514252.000/11514252.000/11514252.000/11514252.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 11.525/11.525/11.525/11.525 | 1/1: 1.940/1.940/1.940/1.940 | 1/1: 2.143/2.143/2.143/2.143 | 1/1: 3.558/3.558/3.558/3.558 | 0/1: —/—/—/— | 1/1: 11515352.000/11515352.000/11515352.000/11515352.000 | 1/1: 11515352.000/11515352.000/11515352.000/11515352.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e | file_cli_cold | 3/3 | 0 | 3/3: 4.882/8.543/8.944/7.456 | 3/3: 0.822/1.438/1.506/1.255 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 4.860/8.500/8.900/7.420 | 3/3: 4.850/5.150/5.320/5.107 | 3/3: 2419040.000/2419320.000/2419540.000/2419300.000 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest_timing | 3/3 | 0 | 3/3: 0.570/0.571/0.571/0.571 | 3/3: 0.096/0.096/0.096/0.096 | not paced | not paced | 3/3: 0.570/0.570/0.570/0.570 | 3/3: 2420080.000/2420080.000/2420080.000/2420080.000 | 3/3: 1587488.000/1587488.000/1587488.000/1587488.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.035/6.038/6.039/6.037 | 3/3: 1.016/1.016/1.017/1.016 | 3/3: 1.337/1.338/1.339/1.338 | 3/3: 0.091/0.094/0.095/0.093 | 3/3: 2.160/2.160/2.170/2.163 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678852.000/2678856.000/2678856.000/2678854.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.010/6.012/6.013/6.012 | 3/3: 1.012/1.012/1.012/1.012 | 3/3: 1.350/1.351/1.354/1.352 | 3/3: 0.064/0.065/0.069/0.066 | 3/3: 1.310/1.320/1.320/1.317 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678852.000/2678856.000/2678856.000/2678854.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.042/6.043/6.043/6.043 | 3/3: 1.017/1.017/1.017/1.017 | 3/3: 1.381/1.383/1.387/1.383 | 3/3: 0.096/0.096/0.097/0.096 | 3/3: 1.020/1.020/1.020/1.020 | 3/3: 3561200.000/3561200.000/3561200.000/3561200.000 | 3/3: 2678856.000/2678856.000/2678856.000/2678856.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw | file_cli_cold | 3/3 | 0 | 3/3: 4.934/4.981/5.789/5.234 | 3/3: 0.831/0.838/0.975/0.881 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 4.920/4.970/5.750/5.213 | 3/3: 4.910/4.940/4.950/4.933 | 3/3: 2419044.000/2419304.000/2419708.000/2419352.000 |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw | file_rest_timing | 3/3 | 0 | 3/3: 0.570/0.573/0.580/0.574 | 3/3: 0.096/0.096/0.098/0.097 | not paced | not paced | 3/3: 0.570/0.570/0.570/0.570 | 3/3: 2420172.000/2420172.000/2420172.000/2420172.000 | 3/3: 1588256.000/1588256.000/1588256.000/1588256.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.033/6.033/6.035/6.034 | 3/3: 1.016/1.016/1.016/1.016 | 3/3: 1.336/1.341/1.342/1.339 | 3/3: 0.090/0.091/0.091/0.091 | 3/3: 2.110/2.160/2.160/2.143 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682688.000/2682816.000/2682816.000/2682773.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.011/6.012/6.014/6.012 | 3/3: 1.012/1.012/1.012/1.012 | 3/3: 1.349/1.350/1.354/1.351 | 3/3: 0.064/0.064/0.070/0.066 | 3/3: 1.290/1.300/1.310/1.300 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682688.000/2682816.000/2682816.000/2682773.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.043/6.043/6.045/6.044 | 3/3: 1.017/1.017/1.018/1.017 | 3/3: 1.381/1.381/1.388/1.383 | 3/3: 0.097/0.097/0.098/0.097 | 3/3: 1.010/1.020/1.020/1.017 | 3/3: 3560788.000/3560788.000/3560788.000/3560788.000 | 3/3: 2682800.000/2682816.000/2682824.000/2682813.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 8.564/8.564/8.564/8.564 | 1/1: 1.442/1.442/1.442/1.442 | 1/1: 1.352/1.352/1.352/1.352 | 1/1: 0.064/0.064/0.064/0.064 | 0/1: —/—/—/— | 1/1: 3560788.000/3560788.000/3560788.000/3560788.000 | 1/1: 2683544.000/2683544.000/2683544.000/2683544.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e | file_cli_cold | 3/3 | 0 | 3/3: 4.879/5.337/5.641/5.286 | 3/3: 0.821/0.898/0.950/0.890 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 4.870/5.290/5.630/5.263 | 3/3: 4.860/5.060/5.150/5.023 | 3/3: 2409648.000/2409896.000/2410348.000/2409964.000 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest_timing | 3/3 | 0 | 3/3: 0.577/0.578/0.578/0.578 | 3/3: 0.097/0.097/0.097/0.097 | not paced | not paced | 3/3: 0.570/0.570/0.590/0.577 | 3/3: 2410824.000/2410824.000/2410824.000/2410824.000 | 3/3: 1561964.000/1561964.000/1561964.000/1561964.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.032/6.034/6.051/6.039 | 3/3: 1.016/1.016/1.019/1.017 | 3/3: 1.495/1.497/1.498/1.497 | 3/3: 0.089/0.091/0.107/0.096 | 3/3: 2.110/2.140/2.160/2.137 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675244.000/2675264.000/2675264.000/2675257.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.009/6.010/6.011/6.010 | 3/3: 1.012/1.012/1.012/1.012 | 3/3: 1.669/1.669/1.671/1.670 | 3/3: 0.063/0.064/0.065/0.064 | 3/3: 1.300/1.310/1.320/1.310 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675244.000/2675264.000/2675264.000/2675257.333 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.042/6.043/6.044/6.043 | 3/3: 1.017/1.017/1.017/1.017 | 3/3: 2.022/2.022/2.022/2.022 | 3/3: 0.096/0.096/0.097/0.096 | 3/3: 1.010/1.020/1.030/1.020 | 3/3: 3548892.000/3548892.000/3548892.000/3548892.000 | 3/3: 2675260.000/2675264.000/2675264.000/2675262.667 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_cold | 3/3 | 0 | 3/3: 4.985/5.032/5.185/5.067 | 3/3: 0.839/0.847/0.873/0.853 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 4.950/5.020/5.130/5.033 | 3/3: 4.940/4.960/5.010/4.970 | 3/3: 2409756.000/2410328.000/2410584.000/2410222.667 |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest_timing | 3/3 | 0 | 3/3: 0.578/0.578/0.585/0.580 | 3/3: 0.097/0.097/0.099/0.098 | not paced | not paced | 3/3: 0.580/0.580/0.580/0.580 | 3/3: 2410880.000/2410880.000/2410880.000/2410880.000 | 3/3: 1561676.000/1561676.000/1561676.000/1561676.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.033/6.034/6.035/6.034 | 3/3: 1.016/1.016/1.016/1.016 | 3/3: 1.496/1.497/1.500/1.498 | 3/3: 0.090/0.091/0.092/0.091 | 3/3: 2.110/2.120/2.170/2.133 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650756.000/2650756.000/2650752.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.009/6.012/6.012/6.011 | 3/3: 1.012/1.012/1.012/1.012 | 3/3: 1.348/1.349/1.351/1.350 | 3/3: 0.065/0.068/0.069/0.067 | 3/3: 1.310/1.320/1.330/1.320 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650756.000/2650756.000/2650752.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_paced_timing | 3/3 | 0 | 3/3: 6.041/6.042/6.044/6.042 | 3/3: 1.017/1.017/1.017/1.017 | 3/3: 2.022/2.022/2.022/2.022 | 3/3: 0.095/0.096/0.097/0.096 | 3/3: 1.010/1.020/1.030/1.020 | 3/3: 3525216.000/3525216.000/3525216.000/3525216.000 | 3/3: 2650744.000/2650744.000/2650756.000/2650748.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_paced_two_owner | 1/1 | 0 | 1/1: 8.560/8.560/8.560/8.560 | 1/1: 1.441/1.441/1.441/1.441 | 1/1: 1.351/1.351/1.351/1.351 | 1/1: 0.064/0.064/0.064/0.064 | 0/1: —/—/—/— | 1/1: 3525216.000/3525216.000/3525216.000/3525216.000 | 1/1: 2651472.000/2651472.000/2651472.000/2651472.000 | 0/1: —/—/—/— | 0/1: —/—/—/— | 0/1: —/—/—/— |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_cli_cold | 3/3 | 0 | 3/3: 2.071/2.174/3.631/2.625 | 3/3: 0.349/0.366/0.611/0.442 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 2.030/2.130/3.600/2.587 | 3/3: 1.990/2.040/2.070/2.033 | 3/3: 681560.000/681704.000/684308.000/682524.000 |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 0.457/0.459/0.459/0.458 | 3/3: 0.077/0.077/0.077/0.077 | not paced | not paced | 3/3: 0.450/0.460/0.460/0.457 | 3/3: 682200.000/682200.000/682200.000/682200.000 | 3/3: 574260.000/574260.000/574260.000/574260.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_cli_cold | 3/3 | 0 | 3/3: 5.033/5.233/5.385/5.217 | 3/3: 0.847/0.881/0.906/0.878 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 5.000/5.220/5.330/5.183 | 3/3: 4.900/5.080/5.210/5.063 | 3/3: 2294596.000/2297852.000/2298520.000/2296989.333 |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest_timing | 3/3 | 0 | 3/3: 1.178/1.180/1.183/1.180 | 3/3: 0.198/0.199/0.199/0.199 | not paced | not paced | 3/3: 1.170/1.170/1.180/1.173 | 3/3: 2296384.000/2296384.000/2296384.000/2296384.000 | 3/3: 1268760.000/1268760.000/1268760.000/1268760.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_cli_cold | 3/3 | 0 | 3/3: 2.072/2.122/2.222/2.139 | 3/3: 0.349/0.357/0.374/0.360 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 2.050/2.100/2.170/2.107 | 3/3: 1.980/2.030/2.120/2.043 | 3/3: 1183716.000/1183744.000/1183780.000/1183746.667 |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest_timing | 3/3 | 0 | 3/3: 0.304/0.305/0.305/0.305 | 3/3: 0.051/0.051/0.051/0.051 | not paced | not paced | 3/3: 0.300/0.300/0.310/0.303 | 3/3: 1185404.000/1185404.000/1185404.000/1185404.000 | 3/3: 656300.000/656300.000/656300.000/656300.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_cli_cold | 3/3 | 0 | 3/3: 2.021/2.074/2.122/2.072 | 3/3: 0.340/0.349/0.357/0.349 | not paced | not paced | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— | 3/3: 2.000/2.070/2.100/2.057 | 3/3: 1.940/2.000/2.050/1.997 | 3/3: 1183180.000/1183464.000/1183820.000/1183488.000 |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest_timing | 3/3 | 0 | 3/3: 0.306/0.306/0.306/0.306 | 3/3: 0.051/0.051/0.052/0.052 | not paced | not paced | 3/3: 0.300/0.310/0.310/0.307 | 3/3: 1184964.000/1184964.000/1184964.000/1184964.000 | 3/3: 678248.000/678248.000/678248.000/678248.000 | 0/3: —/—/—/— | 0/3: —/—/—/— | 0/3: —/—/—/— |
| fleurs | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_timing | 3/3 | 3 | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— | 0/0: —/—/—/— |

Full per-stratum timing (including ordinary quality lanes and all missing counts) is in the timing TSV. Absolute throughput and resource snapshots are descriptive for this host and invocation, not portable performance guarantees.

## Historical and safety evidence — not primary pooled WER

Previously exposed natural code-switch/KK and UZ conversation data are not independent holdout; KK/RU selection spans two videos, UZ is from a train-named corpus. Historical loss and false standalone да counts are shown without pooling overlapping strata. Timed anchors and digital-silence controls lack whole human references, so no WER/CER is computed for them. Intersections of returned timestamps with known silence are metadata checks, not verified word onset. The historical relative 0.9 s appearance criterion is descriptive only, not a release threshold. No claim is made that the earlier phrase-omission (#376) or false-да (#484) reports are fixed or closed.

| Corpus | Language | Profile / context | Route | Scored/planned | Failed | WER % | Word S/D/I/C/N | CER % | Char S/D/I/C/N | Mandatory critical matches/total | Critical ambiguous | False-да clips | False-да view events |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 24/24 | 0 | 24.22 | 24/14/1/123/161 | 12.00 | 42/73/9/918/1033 | 3/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 38.10 | 15/9/0/39/63 | 20.70 | 25/57/7/348/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 26.98 | 14/3/0/46/63 | 9.30 | 16/18/6/396/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 22.22 | 10/4/0/49/63 | 8.14 | 8/23/4/399/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk | file_rest | 24/24 | 0 | 21.74 | 19/16/0/126/161 | 11.81 | 21/94/7/918/1033 | 3/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 160 ms | native_unpaced_quality | 9/9 | 0 | 23.81 | 9/4/2/50/63 | 10.00 | 14/17/12/399/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 320 ms | native_unpaced_quality | 9/9 | 0 | 19.05 | 7/3/2/53/63 | 8.60 | 14/10/13/406/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk / 640 ms | native_unpaced_quality | 9/9 | 0 | 15.87 | 6/4/0/53/63 | 6.98 | 6/19/5/405/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 24/24 | 0 | 23.60 | 20/18/0/123/161 | 13.46 | 28/104/7/901/1033 | 3/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 38.10 | 14/10/0/39/63 | 21.16 | 29/58/4/343/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 20.63 | 10/3/0/50/63 | 8.37 | 16/15/5/399/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 15.87 | 6/4/0/53/63 | 6.98 | 5/22/3/403/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk | file_rest | 24/24 | 0 | 21.12 | 18/16/0/127/161 | 12.29 | 27/93/7/913/1033 | 3/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 160 ms | native_unpaced_quality | 9/9 | 0 | 22.22 | 8/4/2/51/63 | 9.07 | 14/12/13/404/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 320 ms | native_unpaced_quality | 9/9 | 0 | 17.46 | 7/3/1/53/63 | 8.37 | 13/11/12/406/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk / 640 ms | native_unpaced_quality | 9/9 | 0 | 15.87 | 6/4/0/53/63 | 6.98 | 6/19/5/405/430 | 1/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 24/24 | 0 | 36.02 | 39/18/1/104/161 | 13.94 | 52/83/9/898/1033 | 3/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/63/0/0/63 | 100.00 | 0/430/0/0/430 | 0/1 | 0 | 0 | 0 |
| historical_kk_conversation | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 24/24 | 0 | 31.06 | 34/15/1/112/161 | 12.20 | 44/71/11/918/1033 | 2/3 | 0 | 0 | 0 |
| historical_kk_conversation | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/63/0/0/63 | 100.00 | 0/430/0/0/430 | 0/1 | 0 | 0 | 0 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 31/31 | 0 | 18.98 | 83/8/10/441/532 | 5.44 | 61/55/68/3268/3384 | 12/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 31/31 | 0 | 19.92 | 90/9/7/433/532 | 5.82 | 69/59/69/3256/3384 | 12/12 | 0 | 1 | 20 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 31/31 | 0 | 18.61 | 84/8/7/440/532 | 5.53 | 65/55/67/3264/3384 | 12/12 | 0 | 1 | 11 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 31/31 | 0 | 23.87 | 81/36/10/415/532 | 11.50 | 64/250/75/3070/3384 | 9/12 | 0 | 1 | 7 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk-ru | file_rest | 31/31 | 0 | 18.05 | 78/8/10/446/532 | 5.14 | 55/51/68/3278/3384 | 12/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk-ru / 160 ms | native_unpaced_quality | 31/31 | 0 | 18.42 | 84/8/6/440/532 | 5.44 | 65/55/64/3264/3384 | 12/12 | 0 | 1 | 20 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk-ru / 320 ms | native_unpaced_quality | 31/31 | 0 | 18.80 | 85/7/8/440/532 | 5.53 | 65/52/70/3267/3384 | 12/12 | 0 | 1 | 11 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / e2e / kk-ru / 640 ms | native_unpaced_quality | 31/31 | 0 | 18.80 | 81/8/11/443/532 | 5.56 | 60/49/79/3275/3384 | 12/12 | 0 | 1 | 7 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 31/31 | 0 | 17.67 | 77/7/10/448/532 | 4.49 | 38/33/81/3313/3384 | 12/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 31/31 | 0 | 18.42 | 82/9/7/441/532 | 4.73 | 55/34/71/3295/3384 | 12/12 | 0 | 1 | 21 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 31/31 | 0 | 17.29 | 78/7/7/447/532 | 4.46 | 49/29/73/3306/3384 | 12/12 | 0 | 1 | 11 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 31/31 | 0 | 18.05 | 76/11/9/445/532 | 5.53 | 48/63/76/3273/3384 | 10/12 | 0 | 1 | 7 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk-ru | file_rest | 31/31 | 0 | 17.86 | 77/8/10/447/532 | 4.52 | 36/36/81/3312/3384 | 12/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk-ru / 160 ms | native_unpaced_quality | 31/31 | 0 | 17.11 | 76/8/7/448/532 | 4.58 | 51/33/71/3300/3384 | 12/12 | 0 | 1 | 21 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk-ru / 320 ms | native_unpaced_quality | 31/31 | 0 | 17.29 | 77/6/9/449/532 | 4.55 | 48/26/80/3310/3384 | 12/12 | 0 | 1 | 11 |
| historical_kk_ru_code_switch | kk | gigaam_multilingual_v2 / rnnt / fp32 / raw / kk-ru / 640 ms | native_unpaced_quality | 31/31 | 0 | 17.11 | 76/6/9/450/532 | 4.52 | 48/28/77/3308/3384 | 12/12 | 0 | 1 | 7 |
| historical_kk_ru_code_switch | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 31/31 | 0 | 17.11 | 75/11/5/446/532 | 4.28 | 39/44/62/3301/3384 | 11/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 31/31 | 31 | 100.00 | 0/532/0/0/532 | 100.00 | 0/3384/0/0/3384 | 0/12 | 0 | 0 | 6 |
| historical_kk_ru_code_switch | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 31/31 | 0 | 16.35 | 69/12/6/451/532 | 4.26 | 37/48/59/3299/3384 | 11/12 | 0 | 1 | 0 |
| historical_kk_ru_code_switch | kk | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 31/31 | 31 | 100.00 | 0/532/0/0/532 | 100.00 | 0/3384/0/0/3384 | 0/12 | 0 | 0 | 5 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 24/24 | 0 | 14.34 | 26/3/6/215/244 | 6.01 | 44/43/18/1661/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 29.63 | 14/6/4/61/81 | 14.94 | 9/66/16/534/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 27.16 | 17/1/4/63/81 | 8.37 | 14/25/12/570/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 23.46 | 15/0/4/66/81 | 7.39 | 9/21/15/579/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz | file_rest | 24/24 | 0 | 13.52 | 26/3/4/215/244 | 4.86 | 25/47/13/1676/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 160 ms | native_unpaced_quality | 9/9 | 0 | 19.75 | 13/0/3/68/81 | 4.93 | 7/10/13/592/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 320 ms | native_unpaced_quality | 9/9 | 0 | 25.93 | 18/1/2/62/81 | 7.22 | 11/20/13/578/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / e2e / uz / 640 ms | native_unpaced_quality | 9/9 | 0 | 23.46 | 15/0/4/66/81 | 6.90 | 10/19/13/580/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 24/24 | 0 | 13.11 | 22/3/7/219/244 | 5.43 | 62/14/19/1672/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 9/9 | 0 | 22.22 | 12/3/3/66/81 | 8.54 | 11/31/10/567/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 9/9 | 0 | 20.99 | 10/4/3/67/81 | 9.52 | 7/36/15/566/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 9/9 | 0 | 19.75 | 12/1/3/68/81 | 6.08 | 9/13/15/587/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz | file_rest | 24/24 | 0 | 13.11 | 23/2/7/219/244 | 4.18 | 30/20/23/1698/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 160 ms | native_unpaced_quality | 9/9 | 0 | 20.99 | 14/1/2/66/81 | 5.25 | 8/11/13/590/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 320 ms | native_unpaced_quality | 9/9 | 0 | 22.22 | 13/2/3/66/81 | 5.75 | 9/10/16/590/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | gigaam_multilingual_v2 / rnnt / fp32 / raw / uz / 640 ms | native_unpaced_quality | 9/9 | 0 | 20.99 | 12/1/4/68/81 | 5.25 | 11/6/15/592/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 24/24 | 0 | 15.57 | 31/3/4/210/244 | 4.58 | 36/26/18/1686/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/81/0/0/81 | 100.00 | 0/609/0/0/609 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 24/24 | 0 | 13.11 | 28/1/3/215/244 | 3.38 | 23/20/16/1705/1748 | 0/0 | 0 | 0 | 0 |
| historical_uz_conversation | uz | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 9/9 | 9 | 100.00 | 0/81/0/0/81 | 100.00 | 0/609/0/0/609 | 0/0 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 13/13 | 0 | 26.32 | 13/6/1/57/76 | 24.79 | 20/99/1/365/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 14/14 | 0 | 29.63 | 17/6/1/58/81 | 27.65 | 35/99/7/376/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 14/14 | 0 | 28.40 | 16/6/1/59/81 | 27.25 | 34/99/6/377/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 14/14 | 0 | 32.10 | 19/6/1/56/81 | 28.82 | 41/99/7/370/510 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 13/13 | 0 | 26.32 | 13/6/1/57/76 | 24.79 | 20/99/1/365/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 14/14 | 0 | 27.16 | 15/6/1/60/81 | 25.49 | 25/99/6/386/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 14/14 | 0 | 25.93 | 14/6/1/61/81 | 25.10 | 24/99/5/387/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 14/14 | 0 | 25.93 | 14/6/1/61/81 | 25.49 | 25/99/6/386/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 13/13 | 0 | 7.89 | 4/1/1/71/76 | 0.83 | 2/1/1/481/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 14/14 | 0 | 13.58 | 9/1/1/71/81 | 5.10 | 17/2/7/491/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 14/14 | 0 | 8.64 | 6/0/1/75/81 | 4.31 | 16/0/6/494/510 | 15/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 14/14 | 0 | 13.58 | 10/0/1/71/81 | 5.88 | 23/0/7/487/510 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 13/13 | 0 | 7.89 | 4/1/1/71/76 | 0.83 | 2/1/1/481/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 14/14 | 0 | 11.11 | 7/1/1/73/81 | 2.94 | 7/2/6/501/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 14/14 | 0 | 6.17 | 4/0/1/77/81 | 2.16 | 6/0/5/504/510 | 15/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 14/14 | 0 | 8.64 | 6/0/1/75/81 | 2.75 | 7/1/6/502/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 13/13 | 0 | 26.32 | 13/6/1/57/76 | 24.79 | 20/99/1/365/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 14/14 | 0 | 30.86 | 18/6/1/57/81 | 27.65 | 35/100/6/375/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 14/14 | 0 | 28.40 | 16/6/1/59/81 | 27.06 | 33/100/5/377/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 14/14 | 0 | 29.63 | 17/6/1/58/81 | 27.65 | 34/100/7/376/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 13/13 | 0 | 5.26 | 2/1/1/73/76 | 0.41 | 0/1/1/483/484 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 14/14 | 0 | 12.35 | 8/1/1/72/81 | 4.90 | 18/1/6/491/510 | 12/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 14/14 | 0 | 8.64 | 5/1/1/75/81 | 3.92 | 14/1/5/495/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 14/14 | 0 | 9.88 | 6/1/1/74/81 | 4.51 | 15/1/7/494/510 | 13/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 13/13 | 0 | 30.26 | 16/6/1/54/76 | 26.24 | 28/98/1/358/484 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 14/14 | 0 | 32.10 | 19/6/1/56/81 | 28.63 | 41/99/6/370/510 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 14/14 | 0 | 33.33 | 20/6/1/55/81 | 28.63 | 41/99/6/370/510 | 10/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 14/14 | 0 | 33.33 | 20/6/1/55/81 | 28.82 | 41/99/7/370/510 | 10/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 13/13 | 0 | 9.21 | 5/1/1/70/76 | 1.86 | 8/0/1/476/484 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 13/13 | 0 | 9.21 | 5/1/1/70/76 | 1.86 | 8/0/1/476/484 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 14/14 | 0 | 12.35 | 6/3/1/72/81 | 5.88 | 20/4/6/486/510 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 14/14 | 0 | 13.58 | 9/1/1/71/81 | 5.88 | 23/0/7/487/510 | 10/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 14/14 | 0 | 13.58 | 7/3/1/71/81 | 6.27 | 23/2/7/485/510 | 10/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 14/14 | 0 | 11.11 | 6/2/1/73/81 | 4.51 | 16/1/6/493/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 14/14 | 0 | 7.41 | 4/1/1/76/81 | 0.78 | 1/1/2/508/510 | 14/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/81/0/0/81 | 100.00 | 0/510/0/0/510 | 0/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 14/14 | 0 | 2.47 | 1/0/1/80/81 | 0.20 | 0/0/1/510/510 | 15/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/81/0/0/81 | 100.00 | 0/510/0/0/510 | 0/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 14/14 | 0 | 25.93 | 10/10/1/61/81 | 27.65 | 34/104/3/372/510 | 15/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/81/0/0/81 | 100.00 | 0/510/0/0/510 | 0/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 14/14 | 0 | 8.64 | 3/3/1/75/81 | 0.78 | 0/3/1/507/510 | 11/15 | 0 | 0 | 0 |
| historical_safety_cohort_1 | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/81/0/0/81 | 100.00 | 0/510/0/0/510 | 0/15 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 12/12 | 0 | 1.72 | 1/0/0/57/58 | 0.58 | 2/0/0/341/343 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 14/14 | 0 | 9.09 | 6/0/0/60/66 | 8.52 | 30/1/3/368/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 14/14 | 0 | 13.64 | 7/1/1/58/66 | 9.77 | 30/2/7/367/399 | 14/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 14/14 | 0 | 9.09 | 6/0/0/60/66 | 7.77 | 27/1/3/371/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 12/12 | 0 | 3.45 | 1/1/0/56/58 | 1.46 | 2/3/0/338/343 | 14/16 | 2 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 14/14 | 0 | 4.55 | 3/0/0/63/66 | 2.76 | 8/0/3/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 14/14 | 0 | 6.06 | 3/0/1/63/66 | 3.76 | 8/0/7/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 14/14 | 0 | 4.55 | 3/0/0/63/66 | 2.76 | 8/0/3/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 12/12 | 0 | 1.72 | 1/0/0/57/58 | 0.58 | 1/0/1/342/343 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 14/14 | 0 | 7.58 | 5/0/0/61/66 | 8.52 | 30/1/3/368/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 14/14 | 0 | 7.58 | 5/0/0/61/66 | 8.77 | 30/1/4/368/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 14/14 | 0 | 6.06 | 4/0/0/62/66 | 6.02 | 20/1/3/378/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 12/12 | 0 | 1.72 | 1/0/0/57/58 | 0.87 | 2/0/1/341/343 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 14/14 | 0 | 4.55 | 3/0/0/63/66 | 2.76 | 8/0/3/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 14/14 | 0 | 4.55 | 3/0/0/63/66 | 2.76 | 8/0/3/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 14/14 | 0 | 4.55 | 3/0/0/63/66 | 2.76 | 8/0/3/391/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 12/12 | 0 | 0.00 | 0/0/0/58/58 | 0.00 | 0/0/0/343/343 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 14/14 | 0 | 15.15 | 9/0/1/57/66 | 11.28 | 33/2/10/364/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 14/14 | 0 | 13.64 | 8/0/1/58/66 | 10.28 | 34/2/5/363/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 14/14 | 0 | 15.15 | 9/0/1/57/66 | 11.53 | 37/2/7/360/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 12/12 | 0 | 0.00 | 0/0/0/58/58 | 0.00 | 0/0/0/343/343 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 14/14 | 0 | 15.15 | 9/0/1/57/66 | 11.03 | 32/2/10/365/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 14/14 | 0 | 15.15 | 9/0/1/57/66 | 11.03 | 34/2/8/363/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 14/14 | 0 | 15.15 | 9/0/1/57/66 | 11.53 | 36/2/8/361/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 12/12 | 0 | 1.72 | 0/1/0/57/58 | 0.87 | 0/3/0/340/343 | 14/16 | 2 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 14/14 | 0 | 12.12 | 7/0/1/59/66 | 8.52 | 26/1/7/372/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 14/14 | 0 | 9.09 | 4/1/1/61/66 | 5.01 | 10/3/7/386/399 | 14/16 | 2 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 14/14 | 0 | 13.64 | 8/1/0/57/66 | 13.03 | 45/4/3/350/399 | 14/16 | 2 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 12/12 | 0 | 1.72 | 0/1/0/57/58 | 1.17 | 0/4/0/339/343 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 12/12 | 0 | 1.72 | 0/1/0/57/58 | 1.17 | 0/4/0/339/343 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 14/14 | 0 | 9.09 | 5/1/0/60/66 | 4.76 | 10/4/5/385/399 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 14/14 | 0 | 6.06 | 3/1/0/62/66 | 4.01 | 9/4/3/386/399 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 14/14 | 0 | 12.12 | 7/1/0/58/66 | 13.03 | 43/5/4/351/399 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 14/14 | 0 | 9.09 | 5/1/0/60/66 | 9.77 | 30/5/4/364/399 | 12/16 | 4 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 14/14 | 0 | 6.06 | 4/0/0/62/66 | 2.01 | 4/0/4/395/399 | 15/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/66/0/0/66 | 100.00 | 0/399/0/0/399 | 0/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 14/14 | 0 | 3.03 | 2/0/0/64/66 | 1.00 | 4/0/0/395/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/66/0/0/66 | 100.00 | 0/399/0/0/399 | 0/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 14/14 | 0 | 10.61 | 7/0/0/59/66 | 11.78 | 43/1/3/355/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/66/0/0/66 | 100.00 | 0/399/0/0/399 | 0/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 14/14 | 0 | 3.03 | 2/0/0/64/66 | 0.75 | 3/0/0/396/399 | 16/16 | 0 | 0 | 0 |
| historical_safety_cohort_2 | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 14/14 | 14 | 100.00 | 0/66/0/0/66 | 100.00 | 0/399/0/0/399 | 0/16 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 25.81 | 4/0/4/27/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 58.06 | 14/0/4/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 58.06 | 14/0/4/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 58.06 | 14/0/4/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 2/2 | 0 | 0.00 | 0/0/0/2/2 | 0.00 | 0/0/0/5/5 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 61.29 | 14/0/5/17/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 3/3 | 0 | 14.29 | 1/0/0/6/7 | 3.23 | 0/0/1/31/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 3/3 | 3 | 100.00 | 0/7/0/0/7 | 100.00 | 0/31/0/0/31 | 0/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 3/3 | 0 | 0.00 | 0/0/0/7/7 | 0.00 | 0/0/0/31/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 3/3 | 3 | 100.00 | 0/7/0/0/7 | 100.00 | 0/31/0/0/31 | 0/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 3/3 | 0 | 42.86 | 3/0/0/4/7 | 54.84 | 15/0/2/16/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 3/3 | 3 | 100.00 | 0/7/0/0/7 | 100.00 | 0/31/0/0/31 | 0/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 3/3 | 0 | 0.00 | 0/0/0/7/7 | 0.00 | 0/0/0/31/31 | 2/2 | 0 | 0 | 0 |
| historical_vad_controls | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 3/3 | 3 | 100.00 | 0/7/0/0/7 | 100.00 | 0/31/0/0/31 | 0/2 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 2/2 | 0 | 14.04 | 5/3/0/49/57 | 7.67 | 7/19/2/339/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 5/1/0/51/57 | 6.03 | 11/6/5/348/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 2/2 | 0 | 12.28 | 5/2/0/50/57 | 7.12 | 9/15/2/341/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 4/2/0/51/57 | 6.85 | 8/13/4/344/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en | file_rest | 2/2 | 0 | 12.28 | 4/3/0/50/57 | 7.12 | 6/18/2/341/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 160 ms | native_unpaced_quality | 2/2 | 0 | 12.28 | 5/2/0/50/57 | 6.58 | 11/11/2/343/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 320 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 5/1/0/51/57 | 6.03 | 7/13/2/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / en / 640 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 3/3/0/51/57 | 7.12 | 6/17/3/342/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 2/2 | 0 | 12.28 | 4/3/0/50/57 | 7.40 | 6/18/3/341/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 2/2 | 0 | 12.28 | 6/1/0/50/57 | 6.85 | 12/8/5/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 2/2 | 0 | 12.28 | 5/2/0/50/57 | 6.58 | 8/13/3/344/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 2/2 | 0 | 15.79 | 6/1/2/50/57 | 10.14 | 14/6/17/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en | file_rest | 2/2 | 0 | 12.28 | 4/3/0/50/57 | 7.40 | 6/18/3/341/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 160 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 6/1/3/50/57 | 10.68 | 12/7/20/346/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 320 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 6/1/3/50/57 | 11.23 | 13/6/22/346/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_multilingual_v2 / rnnt / fp32 / raw / en / 640 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 6/1/3/50/57 | 11.23 | 12/7/22/346/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / e2e | file_rest | 2/2 | 0 | 8.77 | 4/1/0/52/57 | 5.21 | 11/5/3/349/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 2/2 | 0 | 15.79 | 8/1/0/48/57 | 7.67 | 10/12/6/343/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 5/1/0/51/57 | 5.48 | 8/7/5/350/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 5/1/0/51/57 | 5.21 | 7/7/5/351/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / raw | file_rest | 2/2 | 0 | 10.53 | 5/1/0/51/57 | 6.30 | 12/8/3/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 8/1/1/48/57 | 10.96 | 15/9/16/341/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 2/2 | 0 | 14.04 | 5/1/2/51/57 | 9.04 | 13/5/15/347/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 2/2 | 0 | 12.28 | 5/1/1/51/57 | 8.22 | 12/5/13/348/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 2/2 | 0 | 8.77 | 3/2/0/52/57 | 5.75 | 6/12/3/347/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 2/2 | 0 | 8.77 | 4/1/0/52/57 | 5.21 | 8/6/5/351/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 4/1/1/52/57 | 4.93 | 6/6/6/353/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 2/2 | 0 | 10.53 | 4/1/1/52/57 | 4.93 | 6/6/6/353/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 2/2 | 0 | 14.04 | 5/1/2/51/57 | 8.77 | 15/5/12/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw | file_rest | 2/2 | 0 | 14.04 | 5/1/2/51/57 | 8.77 | 15/5/12/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 2/2 | 0 | 15.79 | 5/1/3/51/57 | 10.14 | 12/5/20/348/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 5/1/4/51/57 | 10.14 | 11/5/21/349/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 2/2 | 0 | 17.54 | 5/1/4/51/57 | 10.14 | 11/5/21/349/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 2/2 | 0 | 14.04 | 5/1/2/51/57 | 8.77 | 15/5/12/345/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 2/2 | 0 | 24.56 | 8/1/5/48/57 | 12.05 | 17/6/21/342/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 2/2 | 2 | 100.00 | 0/57/0/0/57 | 100.00 | 0/365/0/0/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 2/2 | 0 | 21.05 | 8/1/3/48/57 | 12.60 | 16/12/18/337/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 2/2 | 2 | 100.00 | 0/57/0/0/57 | 100.00 | 0/365/0/0/365 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 1.45 | 6/0/0/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.72 | 2/1/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 160 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.48 | 1/1/0/412/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 320 ms | native_unpaced_quality | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru / 640 ms | native_unpaced_quality | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 7/7 | 0 | 3.45 | 1/1/0/56/58 | 2.42 | 2/8/0/404/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.62 | 5/0/10/409/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.62 | 5/0/10/409/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 7/7 | 0 | 3.45 | 1/1/0/56/58 | 2.42 | 2/8/0/404/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 160 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 320 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.62 | 5/0/10/409/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru / 640 ms | native_unpaced_quality | 7/7 | 0 | 6.90 | 2/0/2/56/58 | 3.62 | 5/0/10/409/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 7/7 | 0 | 5.17 | 3/0/0/55/58 | 0.97 | 3/1/0/410/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.72 | 3/0/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.72 | 3/0/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 7/7 | 0 | 10.34 | 4/0/2/54/58 | 4.11 | 7/0/10/407/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 7/7 | 0 | 10.34 | 4/0/2/54/58 | 4.35 | 8/0/10/406/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 7/7 | 0 | 10.34 | 4/0/2/54/58 | 4.35 | 8/0/10/406/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 1.45 | 6/0/0/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 7/7 | 0 | 5.17 | 3/0/0/55/58 | 0.72 | 3/0/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.72 | 3/0/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 7/7 | 0 | 3.45 | 2/0/0/56/58 | 0.72 | 3/0/0/411/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 7/7 | 0 | 10.34 | 4/0/2/54/58 | 4.11 | 7/0/10/407/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 4.11 | 7/0/10/407/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 7/7 | 7 | 100.00 | 0/58/0/0/58 | 100.00 | 0/414/0/0/414 | 0/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 7/7 | 7 | 100.00 | 0/58/0/0/58 | 100.00 | 0/414/0/0/414 | 0/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 7/7 | 0 | 1.72 | 1/0/0/57/58 | 0.24 | 1/0/0/413/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | legacy_paced_quality | 7/7 | 7 | 100.00 | 0/58/0/0/58 | 100.00 | 0/414/0/0/414 | 0/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 7/7 | 0 | 8.62 | 3/0/2/55/58 | 3.86 | 6/0/10/408/414 | 4/4 | 0 | 0 | 0 |
| historical_release_controls | ru | v3_legacy / rnnt / rnnt / int8 / raw | legacy_paced_quality | 7/7 | 7 | 100.00 | 0/58/0/0/58 | 100.00 | 0/414/0/0/414 | 0/4 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 1/1 | 0 | 20.00 | 6/0/2/34/40 | 15.82 | 31/5/11/261/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 160 ms | native_unpaced_quality | 1/1 | 0 | 27.50 | 9/0/2/31/40 | 27.61 | 65/6/11/226/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 320 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 10/0/2/30/40 | 25.59 | 58/7/11/232/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto / 640 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 10/0/2/30/40 | 25.93 | 58/8/11/231/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru-en | file_rest | 1/1 | 0 | 22.50 | 7/0/2/33/40 | 19.53 | 41/6/11/250/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru-en / 160 ms | native_unpaced_quality | 1/1 | 0 | 25.00 | 8/0/2/32/40 | 22.56 | 45/11/11/241/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru-en / 320 ms | native_unpaced_quality | 1/1 | 0 | 27.50 | 9/0/2/31/40 | 22.56 | 49/7/11/241/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru-en / 640 ms | native_unpaced_quality | 1/1 | 0 | 27.50 | 9/0/2/31/40 | 21.21 | 45/7/11/245/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 1/1 | 0 | 25.00 | 7/0/3/33/40 | 19.87 | 47/1/11/249/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 160 ms | native_unpaced_quality | 1/1 | 0 | 25.00 | 7/0/3/33/40 | 19.19 | 45/0/12/252/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 320 ms | native_unpaced_quality | 1/1 | 0 | 25.00 | 8/0/2/32/40 | 20.88 | 52/0/10/245/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto / 640 ms | native_unpaced_quality | 1/1 | 0 | 25.00 | 8/0/2/32/40 | 19.53 | 44/3/11/250/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru-en | file_rest | 1/1 | 0 | 15.00 | 4/0/2/36/40 | 10.44 | 14/6/11/277/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru-en / 160 ms | native_unpaced_quality | 1/1 | 0 | 27.50 | 9/0/2/31/40 | 24.92 | 60/2/12/235/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru-en / 320 ms | native_unpaced_quality | 1/1 | 0 | 22.50 | 7/0/2/33/40 | 20.54 | 47/3/11/247/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru-en / 640 ms | native_unpaced_quality | 1/1 | 0 | 17.50 | 5/0/2/35/40 | 16.16 | 35/2/11/260/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / e2e | file_rest | 1/1 | 0 | 22.50 | 6/0/3/34/40 | 13.13 | 20/7/12/270/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / e2e / 160 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 10/0/2/30/40 | 21.21 | 42/9/12/246/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / e2e / 320 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 10/0/2/30/40 | 16.84 | 31/8/11/258/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / e2e / 640 ms | native_unpaced_quality | 1/1 | 0 | 20.00 | 6/0/2/34/40 | 14.14 | 22/9/11/266/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / raw | file_rest | 1/1 | 0 | 20.00 | 5/0/3/35/40 | 11.11 | 19/2/12/276/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / raw / 160 ms | native_unpaced_quality | 1/1 | 0 | 27.50 | 9/0/2/31/40 | 18.86 | 40/4/12/253/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / raw / 320 ms | native_unpaced_quality | 1/1 | 0 | 32.50 | 10/1/2/29/40 | 16.16 | 32/5/11/260/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / ctc / fp32 / raw / 640 ms | native_unpaced_quality | 1/1 | 0 | 20.00 | 6/0/2/34/40 | 12.79 | 24/4/10/269/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 1/1 | 0 | 17.50 | 4/0/3/36/40 | 11.45 | 14/6/14/277/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / e2e / 160 ms | native_unpaced_quality | 1/1 | 0 | 37.50 | 12/0/3/28/40 | 21.89 | 43/9/13/245/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / e2e / 320 ms | native_unpaced_quality | 1/1 | 0 | 22.50 | 6/0/3/34/40 | 16.50 | 30/8/11/259/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / e2e / 640 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 9/0/3/31/40 | 24.58 | 54/8/11/235/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 1/1 | 0 | 20.00 | 5/0/3/35/40 | 16.16 | 36/0/12/261/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw | file_rest | 1/1 | 0 | 20.00 | 5/0/3/35/40 | 16.16 | 36/0/12/261/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 1/1 | 0 | 30.00 | 8/1/3/31/40 | 19.87 | 44/3/12/250/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 1/1 | 0 | 25.00 | 6/1/3/33/40 | 18.86 | 41/3/12/253/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 1/1 | 0 | 22.50 | 7/1/1/32/40 | 17.51 | 41/4/7/252/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 1/1 | 0 | 20.00 | 6/0/2/34/40 | 18.52 | 39/4/12/254/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 1/1 | 0 | 35.00 | 12/0/2/28/40 | 31.99 | 80/4/11/213/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | v3_legacy / ctc / ml_ctc / int8 / legacy_character | legacy_paced_quality | 1/1 | 1 | 100.00 | 0/40/0/0/40 | 100.00 | 0/297/0/0/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 1/1 | 0 | 40.00 | 12/1/3/27/40 | 35.35 | 81/10/14/206/297 | 0/0 | 0 | 0 | 0 |
| historical_release_controls | ru-en | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | legacy_paced_quality | 1/1 | 1 | 100.00 | 0/40/0/0/40 | 100.00 | 0/297/0/0/297 | 0/0 | 0 | 0 | 0 |

### Historical paired occurrence accounting

Every fixed pair in the paired TSV retains counts of mandatory critical losses, all-word losses, ambiguous matched occurrences, denominator and matched support. First uniquely mapped critical appearance/final delay summaries on fixed paced comparisons are in the paced-critical TSV. These compare reference occurrence identities across all optimal alignments, not timestamps on a human-aligned reference.

### Non-reference diagnostics

| Corpus | Language | Profile / context | Route | Memberships | Failed | Anchor memberships | Analyzable | Hits/observed anchors | Silence memberships | Whole-silence nonempty outputs | Word/silence intersections |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| historical_phrase_anchors | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / auto | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_multilingual_v2 / rnnt / fp32 / e2e / ru | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / auto | file_rest | 2 | 0 | 2 | 2 | 2/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_multilingual_v2 / rnnt / fp32 / raw / ru | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_v4 / ctc / fp32 / e2e | file_rest | 2 | 0 | 2 | 2 | 2/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_v4 / ctc / fp32 / raw | file_rest | 2 | 0 | 2 | 2 | 2/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_v4 / rnnt / fp32 / e2e | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | v3_legacy / ctc / ml_ctc / int8 / legacy_character | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | v3_legacy / ctc / ml_ctc_large / int8 / legacy_character | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | v3_legacy / rnnt / e2e_rnnt / int8 / e2e | file_rest | 2 | 0 | 2 | 2 | 1/3 | 0 | 0 | 0 |
| historical_phrase_anchors | ru | v3_legacy / rnnt / rnnt / int8 / raw | file_rest | 2 | 0 | 2 | 2 | 0/3 | 0 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_cli_compare_vad | 1 | 0 | 0 | 0 | 0/0 | 1 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | file_rest | 1 | 0 | 0 | 0 | 0/0 | 1 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 160 ms | native_unpaced_quality | 1 | 0 | 0 | 0 | 0/0 | 1 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 320 ms | native_unpaced_quality | 1 | 0 | 0 | 0 | 0/0 | 1 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw / 640 ms | native_unpaced_quality | 1 | 0 | 0 | 0 | 0/0 | 1 | 0 | 0 |
| historical_vad_controls | ru | gigaam_v4 / rnnt / fp32 / raw | vad_cli | 2 | 0 | 0 | 0 | 0/0 | 2 | 0 | 0 |

## Provenance

Exact aggregate input identities (SHA-256), with no per-case data:

- corpus_sha256: d769acafbcb5584dceb7ef203e034a47d4137817aa3bad05de47ccb5b5f4464f
- design_sha256: 562ffbf73178434b687159dc9a2ce1bdffa0cdcdd260136a380f38299da9fd00
- executor_completion_sha256: 9255fc9d0b6585bb4d1db98129408f5ee570616e4f2943ec39711b6562baa303
- independent_saved_report_audit_sha256: 30be07dc152cfa32c74e59e55970cfeaa646a832734ca192559a03d829eeb60d
- matrix_sha256: d3028066cd961201a38afef42e4e71aa37e74298545daffc06bb94c7cf134295
- private_report_sha256: 74f128e258ba93c5184f6d1dcf0e073efa2c26b70b51cd00b956598b4b269bd5
- public_summary_design_sha256: 9f7fe742bf1a70d459db419bbb5a7771effa6a78cbee64027e1d237322631f64
- reporter_sha256: 1aeeea3734db2882f3aca25819a938ed91d2df7ed1ec62f53557c2ce45da52a0
- schedule_sha256: 1b600f785838e94f69bb95561c338d9fc7d27d207fdc6ae9fb2e768308d6f027
- scorer_sha256: 9bd2ee1387894d05afd8612a6eda6b1f38704dd5cf5072efe7dfc805b6118929
- secondary_scorer_sha256: 71e0703f3b78182b63e9629c2b9963c5f08938e2d010d660eb1cb8cf16370be2
- tatsc_sha256: 35a0320eb623661e61493160e865ac0c8e460b878337d213d5eb76bd302dcddc
- views_sha256: 5c6838cec1dcb51664cbe398f53f3e06c20509989b73c0106bdf57bdc8577ee6
