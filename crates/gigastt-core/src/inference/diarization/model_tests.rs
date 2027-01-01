//! Real-model oracle and latency guard. Missing assets must fail, never skip.
use super::*;
use ort::session::{Session, builder::GraphOptimizationLevel};
use ort::value::Tensor;
use polyvoice::features::{FbankConfig, FbankExtractor, apply_cmvn};
use sha2::Digest;
use std::time::Instant;

#[path = "tests/latency.rs"]
mod latency;

struct CpuOracle(Mutex<Session>);

impl CpuOracle {
    fn new(model: &Path, intra_threads: usize) -> Self {
        Self(Mutex::new(Self::session(model, intra_threads).unwrap()))
    }

    fn session(model: &Path, intra_threads: usize) -> ort::Result<Session> {
        let env = crate::runtime::ort::factory::shared_environment().unwrap();
        Session::builder(&env)?
            // Registering CPU alone still lets ORT assign subgraphs to CoreML on macOS.
            .with_auto_device(ort::session::builder::AutoDevicePolicy::PreferCPU)?
            .with_execution_providers([ort::ep::CPU::default().build()])?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(intra_threads)?
            .with_inter_threads(1)?
            .with_intra_op_spinning(false)?
            .commit_from_file(model)
    }
}

impl Embedder for CpuOracle {
    fn dim(&self) -> usize {
        SPEAKER_EMBEDDING_DIM
    }
    fn embed(&self, samples: &[f32]) -> Result<Vec<f32>, EmbedderError> {
        let fbank = FbankExtractor::new(FbankConfig::default());
        let padded;
        let samples = if samples.len() < 400 {
            padded = {
                let mut p = vec![0.0; 400];
                p[..samples.len()].copy_from_slice(samples);
                p
            };
            &padded
        } else {
            samples
        };
        let frames = apply_cmvn(&fbank.extract(samples).unwrap());
        let input = Tensor::from_array((
            [1, frames.len(), 80],
            frames.into_iter().flatten().collect::<Vec<_>>(),
        ))
        .unwrap();
        let mut session = self.0.lock();
        let outputs = session.run(ort::inputs![input]).unwrap();
        let mut embedding = outputs[0].try_extract_tensor::<f32>().unwrap().1.to_vec();
        polyvoice::utils::l2_normalize(&mut embedding);
        Ok(embedding)
    }
}

fn pinned_model() -> PathBuf {
    let model_dir = PathBuf::from(crate::model::default_model_dir());
    let model = model_dir.join("wespeaker_resnet34.onnx");
    assert!(
        model.is_file(),
        "download WeSpeaker before running this test"
    );
    let hash: String = sha2::Sha256::digest(std::fs::read(&model).unwrap())
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(
        hash, "3955447b0499dc9e0a4541a895df08b03c69098eba4e56c02b5603e9f7f4fcbb",
        "unexpected WeSpeaker weights"
    );
    model
}

fn golos_clips() -> Vec<Vec<f32>> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../gigastt/tests/fixtures");
    let mut clips = Vec::new();
    for name in ["golos_00.wav", "golos_01.wav", "golos_02.wav"] {
        let samples =
            crate::inference::audio::decode_audio_file(root.join(name).to_str().unwrap()).unwrap();
        for seconds in [0.5, 1.5, 3.0] {
            let len = (seconds * 16000.0) as usize;
            assert!(samples.len() >= len, "fixture too short: {name}");
            clips.push(samples[..len].to_vec());
        }
    }
    clips
}

fn assert_frozen_embeddings(encoder: &impl Embedder, clips: &[Vec<f32>]) {
    // Frozen CPU outputs catch frontend changes shared by candidate and oracle.
    // Three 1.5 s Golos prefixes, 256 little-endian f32 values each.
    let golden: Vec<f32> = include_bytes!("speaker-embeddings.f32le")
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect();
    assert_eq!(golden.len(), 3 * SPEAKER_EMBEDDING_DIM);
    for (clip, expected) in [1, 4, 7]
        .into_iter()
        .zip(golden.as_chunks::<SPEAKER_EMBEDDING_DIM>().0.iter())
    {
        let actual = encoder.embed(&clips[clip]).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(
            actual
                .iter()
                .zip(expected)
                .all(|(a, b)| a.is_finite() && (a - b).abs() < 0.001),
            "frozen speaker oracle drift"
        );
    }
}

fn assert_embeddings(encoder: &impl Embedder, oracle: &CpuOracle, clips: &[Vec<f32>]) {
    let expected = encoder.embed(&clips[1]).unwrap();
    std::thread::scope(|scope| {
        let workers: Vec<_> = (0..6)
            .map(|_| scope.spawn(|| encoder.embed(&clips[1]).unwrap()))
            .collect();
        for worker in workers {
            assert_eq!(worker.join().unwrap(), expected);
        }
    });
    // Silence and sub-window inputs also exercise padding and normalization.
    for samples in clips
        .iter()
        .chain([vec![], vec![0.0; 80], vec![0.0; 16000]].iter())
    {
        let actual = encoder.embed(samples).unwrap();
        let expected = oracle.embed(samples).unwrap();
        assert_eq!(actual.len(), SPEAKER_EMBEDDING_DIM);
        assert!(actual.iter().all(|v| v.is_finite()));
        let max_error = actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_error < 0.001, "speaker embedding drift: {max_error}");
    }
}

fn reference_turns(samples: &[f32], oracle: &CpuOracle) -> polyvoice::DiarizationResult {
    let config = DiaConfig::default();
    let vad_config = VadConfig::default();
    LegacyPipeline::new(config, vad_config)
        .run(
            samples,
            oracle,
            &mut EnergyVad::new(-40.0, 16000, vad_config.frame_size),
        )
        .unwrap()
}

fn assert_turns(reference: &polyvoice::DiarizationResult, actual: &[LabeledTurn]) {
    assert!(!reference.turns.is_empty());
    assert_eq!(actual.len(), reference.turns.len());
    for (a, b) in actual.iter().zip(&reference.turns) {
        assert_eq!(
            (a.start, a.end, a.speaker),
            (b.time.start, b.time.end, b.speaker.0)
        );
    }
}

fn reference_stream(oracle: CpuOracle) -> StreamingPipeline<EnergyVad, CpuOracle> {
    let vad_config = VadConfig::default();
    StreamingPipeline::new(
        EnergyVad::new(-40.0, 16000, vad_config.frame_size),
        oracle,
        DiaConfig {
            cluster: ClusterConfig {
                threshold: 0.5,
                ..ClusterConfig::default()
            },
            ..DiaConfig::default()
        },
        vad_config,
    )
    .unwrap()
}

fn assert_streaming(
    samples: &[f32],
    actual_stream: &mut StreamingDiarizationState,
    reference_stream: &mut StreamingPipeline<EnergyVad, CpuOracle>,
) {
    for chunk in samples.chunks(1600) {
        actual_stream.feed(chunk).unwrap();
        reference_stream.feed(chunk).unwrap();
        assert_eq!(actual_stream.turns(), reference_stream.turns());
    }
    assert_eq!(
        actual_stream.flush().unwrap(),
        reference_stream.flush().unwrap()
    );
}

// The revision benchmark loads this module directly and runs the tests by exact name.
include!("tests/model.rs");
