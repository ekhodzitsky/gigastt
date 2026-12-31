//! In-memory sessions and exact synthetic tokenizer geometry for streaming.
use super::*;

pub(super) struct Mock<F>(pub(super) F);
impl<F> RuntimeSession for Mock<F>
where
    F: Fn(&[Tensor]) -> Result<Vec<Tensor>, RuntimeError> + Send + Sync + 'static,
{
    fn run(&self, inputs: &[Tensor]) -> Result<Vec<Tensor>, RuntimeError> {
        (self.0)(inputs)
    }
}
pub(super) fn i64_value(input: &Tensor) -> usize {
    input.view().data().as_i64().unwrap()[0] as usize
}
pub(super) fn floats(input: &Tensor) -> &[f32] {
    input.view().data().as_f32().unwrap()
}
fn add_caches(outputs: &mut Vec<Tensor>, inputs: &[Tensor]) {
    outputs.extend(inputs.iter().map(|t| {
        let data = floats(t).iter().map(|x| x + 1.).collect();
        f32_tensor(t.shape().dims(), data).unwrap()
    }));
}
fn varint(mut n: u64, out: &mut Vec<u8>) {
    while n >= 128 {
        out.push((n & 127) as u8 | 128);
        n >>= 7;
    }
    out.push(n as u8);
}
fn field(n: u64, value: &[u8], out: &mut Vec<u8>) {
    varint(n * 8 + 2, out);
    varint(value.len() as u64, out);
    out.extend_from_slice(value);
}
fn integer(n: u64, value: u64, out: &mut Vec<u8>) {
    varint(n * 8, out);
    varint(value, out);
}
pub(super) fn tokenizer_proto(blank: usize, pieces: &[&str]) -> Vec<u8> {
    let mut proto = Vec::new();
    for id in 0..blank {
        let piece = pieces
            .get(id)
            .map_or_else(|| format!("z{id}"), |s| (*s).to_owned());
        let mut p = Vec::new();
        field(1, piece.as_bytes(), &mut p);
        integer(3, if id == 0 { 2 } else { 1 }, &mut p);
        field(1, &p, &mut proto);
    }
    let mut trainer = Vec::new();
    integer(3, 2, &mut trainer);
    integer(41, u64::MAX, &mut trainer);
    integer(42, u64::MAX, &mut trainer);
    field(2, &trainer, &mut proto);
    proto
}

#[derive(Default)]
pub(super) struct Faults {
    stage: AtomicUsize,
    pub(super) cancel: AtomicBool,
    mode: AtomicUsize,
    calls: [AtomicUsize; 4],
}
impl Faults {
    pub(super) fn untouched_after(&self, stage: usize) -> bool {
        self.calls[stage..]
            .iter()
            .all(|x| x.load(Ordering::Relaxed) == 0)
    }
    pub(super) fn at(&self, stage: usize) -> Result<(), RuntimeError> {
        self.calls[stage - 1].fetch_add(1, Ordering::Relaxed);
        if self.stage.load(Ordering::Relaxed) != stage {
            return Ok(());
        }
        if self.mode.load(Ordering::Relaxed) != 1 {
            return Err(RuntimeError::InferenceFailed(
                "injected native failure".into(),
            ));
        }
        self.cancel.store(true, Ordering::Relaxed);
        Ok(())
    }
    pub(super) fn set(&self, stage: usize, mode: usize) {
        self.stage.store(stage, Ordering::Relaxed);
        self.mode.store(mode, Ordering::Relaxed);
        self.cancel.store(false, Ordering::Relaxed);
    }
}
pub(super) fn predictor_output(values: [f32; 3]) -> Vec<Tensor> {
    values
        .into_iter()
        .map(|v| f32_tensor(&[1, 1, 320], vec![v; 320]).unwrap())
        .collect()
}

fn mock_head(style: TranscriptStyle, faults: Arc<Faults>) -> Head {
    let predict_faults = faults.clone();
    let proto = tokenizer_proto(1024, &["<unk>", "▁alpha", "▁beta"]);
    Head {
        tokenizer: V4Tokenizer::from_bytes(style, &proto).unwrap(),
        predictor: Box::new(Mock(move |inputs: &[Tensor]| {
            predict_faults.at(3)?;
            Ok(predictor_output([i64_value(&inputs[0]) as f32, 1., 2.]))
        })),
        joiner: Box::new(Mock(move |inputs: &[Tensor]| {
            faults.at(4)?;
            let label = floats(&inputs[1])[0] as usize;
            let next = match label {
                1024 => 1,
                1 => 2,
                _ => 1024,
            };
            let mut output = vec![-10.; 8 * 1025];
            for row in output.as_chunks_mut::<1025>().0 {
                row[next] = -0.1;
            }
            Ok(vec![f32_tensor(&[1, 8, 1, 1025], output).unwrap()])
        })),
    }
}

pub(super) fn front_output(inputs: &[Tensor], channels: usize, value: f32) -> Vec<Tensor> {
    let physical = inputs[0].shape().dims()[2] / 4;
    let valid = i64_value(&inputs[1]).div_ceil(4);
    let data = vec![value; physical * channels];
    let mut output = vec![
        f32_tensor(&[1, physical, channels], data).unwrap(),
        scalar(valid).unwrap(),
    ];
    add_caches(&mut output, &inputs[2..]);
    output
}

pub(super) fn step_output(
    inputs: &[Tensor],
    channels: usize,
    encoded: Vec<f32>,
    cache_start: usize,
) -> Vec<Tensor> {
    let physical = inputs[0].shape().dims()[1];
    let valid = i64_value(&inputs[1]);
    let position = i64_value(&inputs[3]);
    let cache_valid = i64_value(&inputs[4]);
    let mut outputs = vec![
        f32_tensor(&[1, channels, physical], encoded).unwrap(),
        scalar(valid).unwrap(),
        scalar(position + valid).unwrap(),
        scalar((cache_valid + valid).min(32)).unwrap(),
    ];
    add_caches(&mut outputs, &inputs[cache_start..]);
    outputs
}

pub(super) fn mock_mel(pcm: &[f32]) -> Vec<f32> {
    let frames = complete_mel_frames(pcm.len());
    (0..MELS)
        .flat_map(|m| (0..frames).map(move |f| pcm[f * HOP] + m as f32))
        .collect()
}

pub(super) fn mock_engine(faults: Arc<Faults>) -> Arc<V4StreamingEngine> {
    let front_faults = faults.clone();
    let step_faults = faults.clone();
    Arc::new(V4StreamingEngine {
        mel: Box::new(|pcm| Ok(mock_mel(pcm))),
        front: Box::new(Mock(move |inputs: &[Tensor]| {
            front_faults.at(1)?;
            assert_eq!(inputs.len(), 2 + V4_STREAMING_FRONT_CACHE_SHAPES.len());
            Ok(front_output(inputs, CHANNELS, 3.))
        })),
        step: Box::new(Mock(move |inputs: &[Tensor]| {
            step_faults.at(2)?;
            assert_eq!(inputs.len(), 5 + V4_STREAMING_LAYER_CACHE_SHAPES.len());
            let physical = inputs[0].shape().dims()[1];
            Ok(step_output(
                inputs,
                CHANNELS,
                vec![5.; physical * CHANNELS],
                5,
            ))
        })),
        raw: StreamHead::Rnnt(Box::new(mock_head(TranscriptStyle::Raw, faults.clone()))),
        e2e: StreamHead::Rnnt(Box::new(mock_head(TranscriptStyle::E2e, faults))),
        request: Mutex::new(()),
        active: AtomicUsize::new(0),
        pack_identity: "test".into(),
        profile: StreamProfile::V4,
    })
}
