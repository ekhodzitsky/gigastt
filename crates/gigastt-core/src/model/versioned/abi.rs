//! Static full-context RNN-T graph geometry.
use super::*;

impl PackAbi {
    /// Semantic tensor specification for this ABI. Symbolic ONNX dimension
    /// names are not the actual physical or valid lengths.
    pub const fn specification(self) -> &'static SplitAbi {
        match self {
            Self::V4RnntSplitV1 => &V4_RNNT_SPLIT_ABI,
        }
    }
}

pub(super) const fn tensor(
    name: &'static str,
    element: TensorElement,
    axes: &'static [TensorAxis],
) -> TensorSpec {
    TensorSpec {
        name,
        element,
        axes,
    }
}

/// The first qualified v4 RNN-T metadata-preserving split contract.
pub const V4_RNNT_SPLIT_ABI: SplitAbi = SplitAbi {
    opset: 17,
    sample_rate: 16_000,
    mel_bins: 64,
    fft_size: 320,
    hop_length: 160,
    center: false,
    subsampling: 4,
    encoder_channels: 768,
    predictor_hidden: 320,
    predictor_layers: 1,
    tokenizer_format: "sentencepiece",
    vocabulary_pieces: 1024,
    blank_id: 1024,
    max_symbols_per_step: 10,
    joiner_window: 8,
    max_batch_size: 1,
    encoder_inputs: &[
        tensor("audio_signal", F32, &[Batch, Fixed(64), MelFrames]),
        tensor("length", I64, &[Batch]),
    ],
    encoder_outputs: &[
        tensor("encoded", F32, &[Batch, Fixed(768), Frames]),
        tensor("encoded_len", I64, &[Batch]),
    ],
    decoder_inputs: &[
        tensor("x", I64, &[Batch, Fixed(1)]),
        tensor("hi", F32, &[Fixed(1), Batch, Fixed(320)]),
        tensor("ci", F32, &[Fixed(1), Batch, Fixed(320)]),
    ],
    decoder_outputs: &[
        tensor("dec", F32, &[Batch, Fixed(1), Fixed(320)]),
        tensor("ho", F32, &[Fixed(1), Batch, Fixed(320)]),
        tensor("co", F32, &[Fixed(1), Batch, Fixed(320)]),
    ],
    joint_inputs: &[
        tensor("enc", F32, &[Batch, Fixed(768), Frames]),
        tensor("dec", F32, &[Batch, Fixed(320), Fixed(1)]),
    ],
    joint_outputs: &[tensor(
        "joint",
        F32,
        &[Batch, Frames, Fixed(1), Fixed(1025)],
    )],
    encoder_cache: &[],
};
