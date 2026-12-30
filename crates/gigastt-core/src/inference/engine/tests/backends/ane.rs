//! Full-pipeline frame, accuracy and throughput measurements.
use super::*;
use crate::model::ANE_BUCKETS;
use crate::runtime::coreml::encoder_session::{calc_output_length, select_bucket};
const FILL_FLOOR: f64 = 0.5;

/// Word-level edit distance / WER between a reference and a hypothesis
/// transcript (Levenshtein over whitespace tokens, normalized by reference
/// word count). Used by the ANE measurement harness below.
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<&str> = reference.split_whitespace().collect();
    let h: Vec<&str> = hypothesis.split_whitespace().collect();
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let mut prev: Vec<usize> = (0..=h.len()).collect();
    let mut cur = vec![0usize; h.len() + 1];
    for (i, rw) in r.iter().enumerate() {
        cur[0] = i + 1;
        for (j, hw) in h.iter().enumerate() {
            let cost = if rw == hw { 0 } else { 1 };
            cur[j + 1] = (prev[j] + cost).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[h.len()] as f64 / r.len() as f64
}

/// The 15 Golos fixtures with ground-truth references (from
/// `crates/gigastt/tests/fixtures/manifest.json`). `(path, reference)`.
fn golos_fixtures() -> Vec<(String, &'static str)> {
    const REFS: [&str; 15] = [
        "шестьдесят тысяч тенге сколько будет стоить",
        "покажи мне на смотрешке телеканал синергия тв",
        "заказать яблоки зеленые",
        "алиса закажи килограммовый торт графские развалины",
        "ищи телеканал про бизнес на тиви",
        "михаила мурадяна",
        "любовницы две тысячи тринадцать пятнадцатый сезон",
        "найди боевики",
        "гетто сезон три",
        "хочу посмотреть ростов папа на телевизоре",
        "сбер какое твое самое ненавистное занятие",
        "афина чем платят у китайцев",
        "джой как работает досрочное погашение кредита",
        "у тебя найдется люк кейдж",
        "у тебя будет лучшая часть пинк",
    ];
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../gigastt/tests/fixtures/");
    REFS.into_iter()
        .enumerate()
        .map(|(i, r)| (format!("{dir}golos_{i:02}.wav"), r))
        .collect()
}

/// Build the two engines (ort baseline + composite ANE) on the rnnt model in
/// the default model dir. Returns `None` (with a printed SKIP) when the
/// rnnt model or the bucket-768 `.mlpackage` is absent so the `#[ignore]`d
/// measurement tests degrade cleanly on machines without the assets.
fn ane_measurement_engines() -> Option<(Engine, Engine)> {
    let model_dir = crate::model::default_model_dir();
    let model_path = Path::new(&model_dir);

    let ane_dir = model_path.join("ane");
    let bucket_768 = ane_dir.join(crate::model::ane_package_dir_name(768));
    if !crate::model::ane_package_complete(&bucket_768) {
        eprintln!(
            "SKIP: ANE bucket-768 package missing in {} (run `gigastt download --ane` or convert locally)",
            ane_dir.display()
        );
        return None;
    }
    if ModelVariant::detect_in_dir(model_path).is_none() {
        eprintln!("SKIP: no model files in {model_dir} (run `gigastt download`)");
        return None;
    }

    let ort_engine =
        load(model_path, crate::runtime::cpu_factory(), "cpu").expect("ort engine should load");
    let ane_engine =
        load(model_path, crate::runtime::ane_factory(), "ane").expect("ANE engine should load");
    Some((ort_engine, ane_engine))
}

/// Run one encoder pass directly through a checked-out triplet (mirrors
/// [`Engine::run_inference`]'s encoder setup) and return the emitted
/// `encoded_len`. Used to compare the ANE and ort encoders' length tensors
/// for the SAME mel input, pinning [`calc_output_length`] against ONNX drift.
fn encoder_emitted_len(engine: &Engine, features: &[f32], num_frames: usize) -> usize {
    let mut guard = engine.pool.checkout_blocking().expect("checkout");
    let outputs = super::super::author_oracle::encoder_output(&mut guard, features, num_frames);
    match outputs[1].view().data() {
        TensorDataView::I32(v) => usize::try_from(v[0]).expect("non-negative len"),
        TensorDataView::I64(v) => usize::try_from(v[0]).expect("non-negative len"),
        _ => panic!("unexpected encoder length tensor type"),
    }
}

fn clip_name(path: &str) -> &str {
    Path::new(path)
        .file_stem()
        .and_then(|name| name.to_str())
        .unwrap_or(path)
}

fn transcribe(engine: &Engine, path: &str, name: &str) -> String {
    let mut guard = engine
        .pool
        .checkout_blocking()
        .unwrap_or_else(|e| panic!("{name} checkout: {e:?}"));
    engine
        .transcribe_file(path, &mut guard)
        .unwrap_or_else(|e| panic!("{name} transcription: {e:?}"))
        .text
}

struct Measurements {
    ort: Engine,
    ane: Engine,
    sum_wer_ane_ort: f64,
    sum_wer_ane_truth: f64,
    sum_wer_ort_truth: f64,
    frame_eq_checked: Vec<usize>,
    clip_word_diffs: Vec<(String, usize)>,
}

impl Measurements {
    fn check_frames(&mut self, path: &str, features: &[f32], num_frames: usize) -> Option<usize> {
        let bucket = select_bucket(num_frames, ANE_BUCKETS, FILL_FLOOR);
        // Frame-count equality: the ANE and ort encoders must emit the SAME
        // encoded_len for the same mel input. (On the ort-fallback path this
        // is trivially the same session class, but we still assert it; on the
        // ANE path it pins calc_output_length against the ONNX length op.)
        let ane_len = encoder_emitted_len(&self.ane, features, num_frames);
        let ort_len = encoder_emitted_len(&self.ort, features, num_frames);
        assert_eq!(
            ane_len, ort_len,
            "encoded_len mismatch ANE={ane_len} ort={ort_len} for T={num_frames} ({path})"
        );
        if bucket.is_some() {
            let formula = calc_output_length(num_frames);
            assert_eq!(
                formula, ort_len,
                "calc_output_length({num_frames})={formula} != ort encoder emitted {ort_len}"
            );
            self.frame_eq_checked.push(num_frames);
        }

        bucket
    }

    fn record(&mut self, path: &str, reference: &str) {
        let samples = audio::decode_audio_file(path).expect("decode fixture");
        let (features, num_frames) = self.ane.features.compute(&samples);
        let bucket = self.check_frames(path, &features, num_frames);
        let fill = bucket.map_or(0., |n| num_frames as f64 / n as f64);
        let path_label = bucket.map_or_else(|| "ort-fb".to_owned(), |n| format!("ANE-{n}"));
        let ort_text = transcribe(&self.ort, path, "ort");
        let ane_text = transcribe(&self.ane, path, "ANE");
        let wer_ane_ort = word_error_rate(&ort_text, &ane_text);
        let wer_ane_truth = word_error_rate(reference, &ane_text);
        let wer_ort_truth = word_error_rate(reference, &ort_text);
        self.sum_wer_ane_ort += wer_ane_ort;
        self.sum_wer_ane_truth += wer_ane_truth;
        self.sum_wer_ort_truth += wer_ort_truth;

        // Absolute word-edit distance vs ort (WER * ort word count, rounded).
        let ort_words = ort_text.split_whitespace().count().max(1);
        let word_diff = (wer_ane_ort * ort_words as f64).round() as usize;

        let clip = clip_name(path);
        self.clip_word_diffs.push((clip.to_string(), word_diff));
        let ident = ort_text == ane_text;
        eprintln!(
            "{clip:<12} {num_frames:>5} {:>5.1}% {path_label:>9} {ident:>6} ort={ort_text:?}",
            fill * 100.
        );
        eprintln!(
            "{:<12} {:>5} {:>6} {:>9} {:>6} ane={ane_text:?}  truth={reference:?}",
            "", "", "", "", ""
        );
        eprintln!(
            "{:<12} WER ANE-vs-ort={wer_ane_ort:.4} (word_diff={word_diff}) ANE-vs-truth={wer_ane_truth:.4} ort-vs-truth={wer_ort_truth:.4}",
            ""
        );
    }

    fn verify(&self) {
        // Aggregate gate: the mean WER(ANE vs ort) across all 15 clips must stay
        // small. Per-clip gate: at most ONE word may differ from ort — the
        // documented FP16-pad-up borderline-token flip (see FILL_FLOOR) is allowed
        // on a single word, but a multi-word divergence is a real regression.
        const MAX_MEAN_WER: f64 = 0.05;
        const MAX_WORD_DIFF_PER_CLIP: usize = 1;

        let count = self.clip_word_diffs.len();
        let n = count as f64;
        let mean_ane_ort = self.sum_wer_ane_ort / n;
        eprintln!("\n=== AGGREGATE (n={count}) ===");
        eprintln!("mean WER(ANE vs ort)   = {mean_ane_ort:.4}");
        eprintln!("mean WER(ANE vs truth) = {:.4}", self.sum_wer_ane_truth / n);
        eprintln!("mean WER(ort vs truth) = {:.4}", self.sum_wer_ort_truth / n);
        eprintln!(
            "frame-count equality (ANE==ort encoded_len & ==calc_output_length) verified for T = {:?}",
            self.frame_eq_checked
        );

        // Gate AFTER measuring every clip (a measurement harness must not abort
        // mid-run). Aggregate parity must be tight; per clip, at most one word may
        // differ from ort (the documented single FP16-pad-up borderline flip).
        assert!(
            mean_ane_ort <= MAX_MEAN_WER,
            "mean WER(ANE vs ort) {mean_ane_ort:.4} > {MAX_MEAN_WER}"
        );
        for (clip, diff) in &self.clip_word_diffs {
            assert!(
                *diff <= MAX_WORD_DIFF_PER_CLIP,
                "clip {clip}: {diff} words differ from ort (> {MAX_WORD_DIFF_PER_CLIP}) — multi-word ANE divergence is a regression, not a borderline flip"
            );
        }
    }
}

pub(super) fn transcription_parity() {
    let Some((ort, ane)) = ane_measurement_engines() else {
        return;
    };
    let fixtures = golos_fixtures();
    let mut run = Measurements {
        ort,
        ane,
        sum_wer_ane_ort: 0.,
        sum_wer_ane_truth: 0.,
        sum_wer_ort_truth: 0.,
        frame_eq_checked: Vec::new(),
        clip_word_diffs: Vec::new(),
    };
    eprintln!(
        "\n{:<12} {:>5} {:>6} {:>9} {:>6} texts",
        "clip", "T", "fill%", "path", "ident"
    );
    for (path, reference) in &fixtures {
        run.record(path, reference);
    }
    run.verify();
}

const WARM: usize = 1;
const TIMED: usize = 6;

fn median_secs(engine: &Engine, path: &str) -> f64 {
    // Warmup (discarded) + timed full-pipeline runs.
    for _ in 0..WARM {
        let mut g = engine.pool.checkout_blocking().expect("checkout");
        let _ = engine.transcribe_file(path, &mut g).expect("transcribe");
    }
    let mut times: Vec<f64> = Vec::with_capacity(TIMED);
    for _ in 0..TIMED {
        let mut g = engine.pool.checkout_blocking().expect("checkout");
        let t = std::time::Instant::now();
        let _ = engine.transcribe_file(path, &mut g).expect("transcribe");
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    times[times.len() / 2]
}

fn measure_clip(ort_engine: &Engine, ane_engine: &Engine, path: &str) -> bool {
    let samples = audio::decode_audio_file(path).expect("decode fixture");
    let (_features, num_frames) = ane_engine.features.compute(&samples);
    let Some(bucket) = select_bucket(num_frames, ANE_BUCKETS, FILL_FLOOR) else {
        return false;
    };
    let audio_s = samples.len() as f64 / 16000.0;
    let ort_med = median_secs(ort_engine, path);
    let ane_med = median_secs(ane_engine, path);
    let ort_rtfx = audio_s / ort_med;
    let ane_rtfx = audio_s / ane_med;
    let speedup = ort_med / ane_med;
    let clip = clip_name(path);
    eprintln!(
        "{:<12} {:>5} {:>6} {:>6.2} {:>9.4} {:>9.4} {:>9.1} {:>9.1} {:>7.2}x",
        clip, num_frames, bucket, audio_s, ort_med, ane_med, ort_rtfx, ane_rtfx, speedup
    );
    true
}

pub(super) fn e2e_rtfx() {
    let Some((ort_engine, ane_engine)) = ane_measurement_engines() else {
        return;
    };
    eprintln!(
        "\n{:<12} {:>5} {:>6} {:>6} {:>9} {:>9} {:>9} {:>9} {:>8}",
        "clip",
        "T",
        "bucket",
        "audio_s",
        "ort_med_s",
        "ane_med_s",
        "ort_RTFx",
        "ane_RTFx",
        "speedup"
    );
    let mut any_ane = false;
    for (path, _ref) in golos_fixtures() {
        any_ane |= measure_clip(&ort_engine, &ane_engine, &path);
    }
    assert!(
        any_ane,
        "no Golos fixture took the ANE path (>= 256 mel frames at >= 50% fill); cannot measure e2e RTFx"
    );
}
