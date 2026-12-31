use super::super::LoadOptions;
use super::*;
use crate::inference::{Engine, TranscriptSegment, audio::decode_audio_file};
use crate::model::ModelVariant;
use serde_json::{Value, json};
use std::path::Path;
use std::sync::{Arc, Barrier};
use std::time::Instant;

#[derive(Clone)]
struct Clip {
    name: String,
    reference: String,
    samples: Vec<f32>,
}
fn environment<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name)
        .ok()
        .map(|s| s.parse().ok().expect("invalid research parameter"))
        .unwrap_or(default)
}
fn proc_cpu_ticks() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
    let fields: Vec<_> = stat
        .rsplit_once(") ")
        .unwrap()
        .1
        .split_whitespace()
        .collect();
    fields[11].parse::<u64>().unwrap() + fields[12].parse::<u64>().unwrap()
}
fn rss_kib() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    status
        .lines()
        .find(|line| line.starts_with("VmRSS:"))
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap()
}
#[derive(Default)]
struct Transcript {
    events: Vec<Value>,
    finals: Vec<String>,
}

impl Transcript {
    fn receive(&mut self, segment: TranscriptSegment, elapsed_ms: u128) {
        if segment.is_final && !segment.text.trim().is_empty() {
            self.finals.push(segment.text.clone());
        }
        self.events.push(json!({
            "at_ms":elapsed_ms, "final":segment.is_final, "text":segment.text,
            "committed":segment.committed, "tentative":segment.tentative, "endpoint":segment.endpoint_reason
        }));
    }
}

fn load(model_dir: &Path, variant: ModelVariant, slots: usize) -> Engine {
    Engine::load_with_factory(
        model_dir,
        Some(variant),
        crate::runtime::cpu_factory(),
        LoadOptions::cpu(slots, 4),
    )
    .unwrap()
}

fn fixtures(count: usize) -> Vec<Clip> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gigastt/tests/fixtures");
    let manifest: Vec<Value> =
        serde_json::from_slice(&std::fs::read(root.join("manifest.json")).unwrap()).unwrap();
    manifest
        .iter()
        .take(count)
        .map(|row| {
            let name = row["filename"].as_str().unwrap();
            Clip {
                name: name.into(),
                reference: row["reference"].as_str().unwrap().into(),
                samples: decode_audio_file(root.join(name).to_str().unwrap()).unwrap(),
            }
        })
        .collect()
}

fn live_clips() -> Vec<Clip> {
    let mut clips = fixtures(usize::MAX);
    let long = Clip {
        name: "concatenated_00_01_02".into(),
        reference: clips[..3]
            .iter()
            .map(|c| c.reference.as_str())
            .collect::<Vec<_>>()
            .join(" "),
        samples: clips[..3]
            .iter()
            .flat_map(|c| c.samples.iter().copied())
            .collect(),
    };
    let mut padded = vec![0.0; 32000];
    padded.extend_from_slice(&clips[2].samples);
    padded.extend_from_slice(&[0.0; 32000]);
    clips.push(Clip {
        name: "silence_padded_02".into(),
        reference: clips[2].reference.clone(),
        samples: padded,
    });
    clips.push(Clip {
        name: "silence_only".into(),
        reference: String::new(),
        samples: vec![0.0; 48000],
    });
    clips.push(long);
    clips
}

fn live_engine(cfg: &LiveConfig) -> Engine {
    let model_dir = crate::model::default_model_dir();
    let mut engine = load(Path::new(&model_dir), ModelVariant::Rnnt, cfg.concurrent)
        .with_stream_max_window_secs(cfg.window_secs)
        .with_stream_stable_prefix(true)
        .with_itn(true)
        .with_punctuator(Some(
            crate::punctuation::Punctuator::load(Path::new(
                &crate::model::default_punct_model_dir(),
            ))
            .unwrap(),
        ));
    if cfg.vad {
        let vad =
            Path::new(&crate::model::default_vad_model_dir()).join(crate::vad::VAD_MODEL_FILE);
        let detector = crate::vad::SileroVad::load(&vad).unwrap();
        engine = engine.with_vad(Some(detector), crate::vad::VadConfig::default());
    }
    engine.warmup().unwrap();
    engine
}

fn start_probe(stride_ms: usize) {
    PROBE.with(|probe| {
        *probe.borrow_mut() = Some(Probe {
            stride_samples: stride_ms * 16,
            cpu_enabled: environment("GIGASTT_LIVE_STAGE_CPU", 0_u8) != 0,
            ..Probe::default()
        })
    });
}

fn wait_until(start: Instant, due: Duration) {
    if let Some(delay) = due.checked_sub(start.elapsed()) {
        std::thread::sleep(delay);
    }
}

fn stream(engine: &Engine, clip: &Clip, stride_ms: usize, barrier: &Barrier) -> Value {
    let mut triplet = engine.pool.checkout_blocking().unwrap();
    let mut state = engine.create_state(false);
    start_probe(stride_ms);
    let mut transcript = Transcript::default();
    let mut peak_rss = rss_kib();
    let mut work_ns = 0;
    let mut max_audio_samples = 0;
    barrier.wait();
    let start = Instant::now();
    for (index, chunk) in clip.samples.chunks(1600).enumerate() {
        wait_until(start, Duration::from_millis(index as u64 * 100));
        let work = Instant::now();
        let segments = engine
            .process_chunk(chunk, &mut state, &mut triplet)
            .unwrap();
        for segment in segments {
            transcript.receive(segment, start.elapsed().as_millis());
        }
        work_ns += work.elapsed().as_nanos();
        max_audio_samples = max_audio_samples.max(state.audio_buffer.len());
        peak_rss = peak_rss.max(rss_kib());
    }
    wait_until(
        start,
        Duration::from_secs_f64(clip.samples.len() as f64 / 16000.0),
    );
    let stop = Instant::now();
    if let Some(segment) = engine.finish_stream(&mut state, &mut triplet) {
        transcript.receive(segment, start.elapsed().as_millis());
    }
    let finalize_ns = stop.elapsed().as_nanos();
    work_ns += finalize_ns;
    let probe = PROBE.with(|probe| probe.borrow_mut().take().unwrap());
    json!({"file":clip.name,"reference":clip.reference,"audio_samples":clip.samples.len(),"text":transcript.finals.join(" "),"events":transcript.events,"final_after_stop_ms":finalize_ns as f64 / 1e6,"elapsed_ms":start.elapsed().as_millis(),"work_ns":work_ns,"peak_rss_kib":peak_rss,"max_audio_samples":max_audio_samples,"probe":probe})
}

struct LiveConfig {
    concurrent: usize,
    stride_ms: usize,
    window_secs: f64,
    vad: bool,
}

impl LiveConfig {
    fn read() -> Self {
        let concurrent = environment("GIGASTT_LIVE_CONCURRENT", 1_usize);
        assert!((1..=2).contains(&concurrent));
        assert!(environment("GIGASTT_LIVE_STAGE_CPU", 0_u8) == 0 || concurrent == 1);
        let stride_ms = environment("GIGASTT_LIVE_STRIDE_MS", 800_usize);
        assert!(stride_ms > 0);
        let window_secs = environment("GIGASTT_LIVE_WINDOW_SECS", 2.5_f64);
        let vad = environment("GIGASTT_LIVE_VAD", 0_u8) != 0;

        Self {
            concurrent,
            stride_ms,
            window_secs,
            vad,
        }
    }
}

fn play(
    engine: &Arc<Engine>,
    clips: &[Clip],
    barrier: &Arc<Barrier>,
    cfg: &LiveConfig,
) -> Vec<Value> {
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..cfg.concurrent)
            .map(|worker| {
                let engine = engine.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    clips
                        .iter()
                        .map(|clip| {
                            let mut row = stream(&engine, clip, cfg.stride_ms, &barrier);
                            row["worker"] = json!(worker);
                            row
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect::<Vec<_>>()
    })
}

#[test]
#[ignore = "long local live-window experiment; requires GIGASTT_LIVE_PROBE output path"]
fn benchmark_live_window_workload() {
    let Ok(output) = std::env::var("GIGASTT_LIVE_PROBE") else {
        eprintln!("skip live-window experiment: set GIGASTT_LIVE_PROBE to an output JSON path");
        return;
    };
    let cfg = LiveConfig::read();
    let engine = live_engine(&cfg);
    let clips = live_clips();
    // Warm the punctuation sidecar before CPU/time sampling.
    engine
        .punctuator
        .as_ref()
        .unwrap()
        .restore("заказать яблоки зеленые");
    let engine = Arc::new(engine);
    let barrier = Arc::new(Barrier::new(cfg.concurrent));
    let cpu_start = proc_cpu_ticks();
    let start = Instant::now();
    let rows = play(&engine, &clips, &barrier, &cfg);
    let artifact = json!({"schema":1,"config":{"concurrent":cfg.concurrent,"stride_ms":cfg.stride_ms,"window_secs":cfg.window_secs,"vad":cfg.vad,"punctuation":true,"itn":true,"encoder_threads_per_slot":4,"chunk_ms":100},"process_cpu_ticks":proc_cpu_ticks()-cpu_start,"elapsed_ms":start.elapsed().as_millis(),"rows":rows});
    std::fs::write(output, serde_json::to_vec_pretty(&artifact).unwrap()).unwrap();
}

fn endpoint_clips() -> Vec<Clip> {
    let mut clips = fixtures(3);
    let mut paused = clips[0].samples.clone();
    let midpoint = paused.len() / 2;
    paused.splice(midpoint..midpoint, std::iter::repeat_n(0.0, 12800));
    clips.push(Clip {
        name: "synthetic_midpoint_pause_800ms".into(),
        reference: clips[0].reference.clone(),
        samples: paused,
    });
    // Pitch-changing slowdown is a stress probe, not natural slow speech.
    let slowed = clips[0].samples.iter().flat_map(|&s| [s, s]).collect();
    clips.push(Clip {
        name: "synthetic_half_speed".into(),
        reference: clips[0].reference.clone(),
        samples: slowed,
    });
    clips
}

fn endpoint_row(engine: &Engine, clip: &Clip, ms: u32) -> Value {
    let mut state = engine.create_state(false);
    state.endpoint_silence = crate::inference::EndpointSilence::new(ms).unwrap();
    let mut guard = engine.pool.checkout_blocking().unwrap();
    let mut samples = clip.samples.clone();
    samples.extend(std::iter::repeat_n(0.0, 48000));
    let mut transcript = Transcript::default();
    let started = Instant::now();
    for (index, chunk) in samples.chunks(1600).enumerate() {
        for segment in engine.process_chunk(chunk, &mut state, &mut guard).unwrap() {
            transcript.receive(segment, ((index + 1) * 100) as u128);
        }
    }
    if let Some(segment) = engine.finish_stream(&mut state, &mut guard) {
        transcript.receive(segment, (samples.len() / 16) as u128);
    }
    json!({"file":clip.name,"reference":clip.reference,"text":transcript.finals.join(" "),"endpoint_silence_ms":ms,"audio_samples":clip.samples.len(),"events":transcript.events,"work_ms":started.elapsed().as_secs_f64()*1000.0})
}

/// Fast local replay: input-audio time, not wall-clock/network final latency.
#[test]
#[ignore = "requires models and GIGASTT_ENDPOINT_PROBE output path"]
fn benchmark_endpoint_duration() {
    let output = std::env::var("GIGASTT_ENDPOINT_PROBE").expect("output path required");
    assert!(
        !Path::new(&output).exists(),
        "preserve previous measurements"
    );
    let model_dir = std::env::var("GIGASTT_TEST_MODEL_DIR").expect("explicit model directory");
    let variant = match std::env::var("GIGASTT_ENDPOINT_VARIANT").as_deref() {
        Ok("e2e_rnnt") => ModelVariant::E2eRnnt,
        _ => ModelVariant::Rnnt,
    };
    let engine = load(Path::new(&model_dir), variant, 1).with_itn(false);
    engine.warmup().unwrap();
    let clips = endpoint_clips();
    let mut rows = Vec::new();
    for ms in [600, 1000, 1500] {
        for clip in &clips {
            rows.push(endpoint_row(&engine, clip, ms));
        }
    }
    std::fs::write(output, serde_json::to_vec_pretty(&json!({"schema":1,"variant":format!("{variant:?}"),"clock":"input_audio_ms_not_wall_time","chunk_ms":100,"tail_silence_ms":3000,"rows":rows})).unwrap()).unwrap();
}
