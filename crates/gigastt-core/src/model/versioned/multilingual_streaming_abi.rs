//! Exact ONNX outlet and physical cache metadata for the qualified conditioned dynamic graphs.
use crate::model::{
    StreamingTensorSpec,
    TensorElement::{F32, I64},
};

macro_rules! tensor {
    ($name:literal,$kind:ident,$shape:expr) => {
        StreamingTensorSpec {
            name: $name,
            element: $kind,
            shape: $shape,
        }
    };
}

/// Physical runtime cache shapes, in the pinned upstream manifest order.
pub const MULTILINGUAL_STREAMING_FRONT_CACHE_SHAPES: &[&[usize]] = &[
    &[1, 1, 2, 64],
    &[1, 16, 1, 64],
    &[1, 64, 1, 31],
    &[1, 128, 2, 15],
];

/// Physical runtime cache shapes, in the pinned upstream manifest order.
pub const MULTILINGUAL_STREAMING_LAYER_CACHE_SHAPES: &[&[usize]] = &layer_cache_shapes();

// Each of the 25 layers stores three attention caches and a convolution cache.
// Only the middle 12 layers use the 1280-channel, shorter-context geometry.
const fn layer_cache_shapes() -> [&'static [usize]; 100] {
    let mut shapes: [&[usize]; 100] = [&[]; 100];
    let mut layer = 0;
    while layer < 25 {
        let (attention, convolution) = if layer >= 7 && layer < 19 {
            (&[1, 16, 1280], &[1, 1280, 1])
        } else {
            (&[1, 32, 1024], &[1, 1024, 2])
        };
        let offset = 4 * layer;
        shapes[offset] = attention;
        shapes[offset + 1] = attention;
        shapes[offset + 2] = attention;
        shapes[offset + 3] = convolution;
        layer += 1;
    }
    shapes
}

pub(super) const FRONTEND_INPUTS: &[StreamingTensorSpec] = &[
    tensor!("features", F32, &[1, 64, -1]),
    tensor!("feature_lengths", I64, &[1]),
    tensor!("front_0", F32, &[1, 1, 2, 64]),
    tensor!("front_1", F32, &[1, 16, 1, 64]),
    tensor!("front_2", F32, &[1, 64, 1, 31]),
    tensor!("front_3", F32, &[1, 128, 2, 15]),
];

pub(super) const FRONTEND_OUTPUTS: &[StreamingTensorSpec] = &[
    tensor!("pre_encoded", F32, &[-1, -1, 1024]),
    tensor!("encoded_lengths", I64, &[1]),
    tensor!("next_front_0", F32, &[-1, -1, -1, -1]),
    tensor!("next_front_1", F32, &[-1, -1, -1, -1]),
    tensor!("next_front_2", F32, &[-1, -1, -1, -1]),
    tensor!("next_front_3", F32, &[-1, -1, -1, -1]),
];

pub(super) const STEP_INPUTS: &[StreamingTensorSpec] = &[
    tensor!("features", F32, &[1, -1, 1024]),
    tensor!("feature_lengths", I64, &[1]),
    tensor!("context_frames", I64, &[1]),
    tensor!("position", I64, &[1]),
    tensor!("cache_valid", I64, &[1]),
    tensor!("language_vector", F32, &[1, 32]),
    tensor!("cache_0", F32, &[1, 32, 1024]),
    tensor!("cache_1", F32, &[1, 32, 1024]),
    tensor!("cache_2", F32, &[1, 32, 1024]),
    tensor!("cache_3", F32, &[1, 1024, 2]),
    tensor!("cache_4", F32, &[1, 32, 1024]),
    tensor!("cache_5", F32, &[1, 32, 1024]),
    tensor!("cache_6", F32, &[1, 32, 1024]),
    tensor!("cache_7", F32, &[1, 1024, 2]),
    tensor!("cache_8", F32, &[1, 32, 1024]),
    tensor!("cache_9", F32, &[1, 32, 1024]),
    tensor!("cache_10", F32, &[1, 32, 1024]),
    tensor!("cache_11", F32, &[1, 1024, 2]),
    tensor!("cache_12", F32, &[1, 32, 1024]),
    tensor!("cache_13", F32, &[1, 32, 1024]),
    tensor!("cache_14", F32, &[1, 32, 1024]),
    tensor!("cache_15", F32, &[1, 1024, 2]),
    tensor!("cache_16", F32, &[1, 32, 1024]),
    tensor!("cache_17", F32, &[1, 32, 1024]),
    tensor!("cache_18", F32, &[1, 32, 1024]),
    tensor!("cache_19", F32, &[1, 1024, 2]),
    tensor!("cache_20", F32, &[1, 32, 1024]),
    tensor!("cache_21", F32, &[1, 32, 1024]),
    tensor!("cache_22", F32, &[1, 32, 1024]),
    tensor!("cache_23", F32, &[1, 1024, 2]),
    tensor!("cache_24", F32, &[1, 32, 1024]),
    tensor!("cache_25", F32, &[1, 32, 1024]),
    tensor!("cache_26", F32, &[1, 32, 1024]),
    tensor!("cache_27", F32, &[1, 1024, 2]),
    tensor!("cache_28", F32, &[1, 16, 1280]),
    tensor!("cache_29", F32, &[1, 16, 1280]),
    tensor!("cache_30", F32, &[1, 16, 1280]),
    tensor!("cache_31", F32, &[1, 1280, 1]),
    tensor!("cache_32", F32, &[1, 16, 1280]),
    tensor!("cache_33", F32, &[1, 16, 1280]),
    tensor!("cache_34", F32, &[1, 16, 1280]),
    tensor!("cache_35", F32, &[1, 1280, 1]),
    tensor!("cache_36", F32, &[1, 16, 1280]),
    tensor!("cache_37", F32, &[1, 16, 1280]),
    tensor!("cache_38", F32, &[1, 16, 1280]),
    tensor!("cache_39", F32, &[1, 1280, 1]),
    tensor!("cache_40", F32, &[1, 16, 1280]),
    tensor!("cache_41", F32, &[1, 16, 1280]),
    tensor!("cache_42", F32, &[1, 16, 1280]),
    tensor!("cache_43", F32, &[1, 1280, 1]),
    tensor!("cache_44", F32, &[1, 16, 1280]),
    tensor!("cache_45", F32, &[1, 16, 1280]),
    tensor!("cache_46", F32, &[1, 16, 1280]),
    tensor!("cache_47", F32, &[1, 1280, 1]),
    tensor!("cache_48", F32, &[1, 16, 1280]),
    tensor!("cache_49", F32, &[1, 16, 1280]),
    tensor!("cache_50", F32, &[1, 16, 1280]),
    tensor!("cache_51", F32, &[1, 1280, 1]),
    tensor!("cache_52", F32, &[1, 16, 1280]),
    tensor!("cache_53", F32, &[1, 16, 1280]),
    tensor!("cache_54", F32, &[1, 16, 1280]),
    tensor!("cache_55", F32, &[1, 1280, 1]),
    tensor!("cache_56", F32, &[1, 16, 1280]),
    tensor!("cache_57", F32, &[1, 16, 1280]),
    tensor!("cache_58", F32, &[1, 16, 1280]),
    tensor!("cache_59", F32, &[1, 1280, 1]),
    tensor!("cache_60", F32, &[1, 16, 1280]),
    tensor!("cache_61", F32, &[1, 16, 1280]),
    tensor!("cache_62", F32, &[1, 16, 1280]),
    tensor!("cache_63", F32, &[1, 1280, 1]),
    tensor!("cache_64", F32, &[1, 16, 1280]),
    tensor!("cache_65", F32, &[1, 16, 1280]),
    tensor!("cache_66", F32, &[1, 16, 1280]),
    tensor!("cache_67", F32, &[1, 1280, 1]),
    tensor!("cache_68", F32, &[1, 16, 1280]),
    tensor!("cache_69", F32, &[1, 16, 1280]),
    tensor!("cache_70", F32, &[1, 16, 1280]),
    tensor!("cache_71", F32, &[1, 1280, 1]),
    tensor!("cache_72", F32, &[1, 16, 1280]),
    tensor!("cache_73", F32, &[1, 16, 1280]),
    tensor!("cache_74", F32, &[1, 16, 1280]),
    tensor!("cache_75", F32, &[1, 1280, 1]),
    tensor!("cache_76", F32, &[1, 32, 1024]),
    tensor!("cache_77", F32, &[1, 32, 1024]),
    tensor!("cache_78", F32, &[1, 32, 1024]),
    tensor!("cache_79", F32, &[1, 1024, 2]),
    tensor!("cache_80", F32, &[1, 32, 1024]),
    tensor!("cache_81", F32, &[1, 32, 1024]),
    tensor!("cache_82", F32, &[1, 32, 1024]),
    tensor!("cache_83", F32, &[1, 1024, 2]),
    tensor!("cache_84", F32, &[1, 32, 1024]),
    tensor!("cache_85", F32, &[1, 32, 1024]),
    tensor!("cache_86", F32, &[1, 32, 1024]),
    tensor!("cache_87", F32, &[1, 1024, 2]),
    tensor!("cache_88", F32, &[1, 32, 1024]),
    tensor!("cache_89", F32, &[1, 32, 1024]),
    tensor!("cache_90", F32, &[1, 32, 1024]),
    tensor!("cache_91", F32, &[1, 1024, 2]),
    tensor!("cache_92", F32, &[1, 32, 1024]),
    tensor!("cache_93", F32, &[1, 32, 1024]),
    tensor!("cache_94", F32, &[1, 32, 1024]),
    tensor!("cache_95", F32, &[1, 1024, 2]),
    tensor!("cache_96", F32, &[1, 32, 1024]),
    tensor!("cache_97", F32, &[1, 32, 1024]),
    tensor!("cache_98", F32, &[1, 32, 1024]),
    tensor!("cache_99", F32, &[1, 1024, 2]),
];

pub(super) const STEP_OUTPUTS: &[StreamingTensorSpec] = &[
    tensor!("encoded", F32, &[-1, -1, -1]),
    tensor!("encoded_lengths", I64, &[1]),
    tensor!("next_position", I64, &[1]),
    tensor!("next_cache_valid", I64, &[1]),
    tensor!("next_cache_0", F32, &[1, -1, 1024]),
    tensor!("next_cache_1", F32, &[1, -1, 1024]),
    tensor!("next_cache_2", F32, &[1, -1, 1024]),
    tensor!("next_cache_3", F32, &[1, 1024, -1]),
    tensor!("next_cache_4", F32, &[1, -1, 1024]),
    tensor!("next_cache_5", F32, &[1, -1, 1024]),
    tensor!("next_cache_6", F32, &[1, -1, 1024]),
    tensor!("next_cache_7", F32, &[1, 1024, -1]),
    tensor!("next_cache_8", F32, &[1, -1, 1024]),
    tensor!("next_cache_9", F32, &[1, -1, 1024]),
    tensor!("next_cache_10", F32, &[1, -1, 1024]),
    tensor!("next_cache_11", F32, &[1, 1024, -1]),
    tensor!("next_cache_12", F32, &[1, -1, 1024]),
    tensor!("next_cache_13", F32, &[1, -1, 1024]),
    tensor!("next_cache_14", F32, &[1, -1, 1024]),
    tensor!("next_cache_15", F32, &[1, 1024, -1]),
    tensor!("next_cache_16", F32, &[1, -1, 1024]),
    tensor!("next_cache_17", F32, &[1, -1, 1024]),
    tensor!("next_cache_18", F32, &[1, -1, 1024]),
    tensor!("next_cache_19", F32, &[1, 1024, -1]),
    tensor!("next_cache_20", F32, &[1, -1, 1024]),
    tensor!("next_cache_21", F32, &[1, -1, 1024]),
    tensor!("next_cache_22", F32, &[1, -1, 1024]),
    tensor!("next_cache_23", F32, &[1, 1024, -1]),
    tensor!("next_cache_24", F32, &[1, -1, 1024]),
    tensor!("next_cache_25", F32, &[1, -1, 1024]),
    tensor!("next_cache_26", F32, &[1, -1, 1024]),
    tensor!("next_cache_27", F32, &[1, 1024, -1]),
    tensor!("next_cache_28", F32, &[1, -1, 1280]),
    tensor!("next_cache_29", F32, &[1, -1, 1280]),
    tensor!("next_cache_30", F32, &[1, -1, 1280]),
    tensor!("next_cache_31", F32, &[1, 1280, -1]),
    tensor!("next_cache_32", F32, &[1, -1, 1280]),
    tensor!("next_cache_33", F32, &[1, -1, 1280]),
    tensor!("next_cache_34", F32, &[1, -1, 1280]),
    tensor!("next_cache_35", F32, &[1, 1280, -1]),
    tensor!("next_cache_36", F32, &[1, -1, 1280]),
    tensor!("next_cache_37", F32, &[1, -1, 1280]),
    tensor!("next_cache_38", F32, &[1, -1, 1280]),
    tensor!("next_cache_39", F32, &[1, 1280, -1]),
    tensor!("next_cache_40", F32, &[1, -1, 1280]),
    tensor!("next_cache_41", F32, &[1, -1, 1280]),
    tensor!("next_cache_42", F32, &[1, -1, 1280]),
    tensor!("next_cache_43", F32, &[1, 1280, -1]),
    tensor!("next_cache_44", F32, &[1, -1, 1280]),
    tensor!("next_cache_45", F32, &[1, -1, 1280]),
    tensor!("next_cache_46", F32, &[1, -1, 1280]),
    tensor!("next_cache_47", F32, &[1, 1280, -1]),
    tensor!("next_cache_48", F32, &[1, -1, 1280]),
    tensor!("next_cache_49", F32, &[1, -1, 1280]),
    tensor!("next_cache_50", F32, &[1, -1, 1280]),
    tensor!("next_cache_51", F32, &[1, 1280, -1]),
    tensor!("next_cache_52", F32, &[1, -1, 1280]),
    tensor!("next_cache_53", F32, &[1, -1, 1280]),
    tensor!("next_cache_54", F32, &[1, -1, 1280]),
    tensor!("next_cache_55", F32, &[1, 1280, -1]),
    tensor!("next_cache_56", F32, &[1, -1, 1280]),
    tensor!("next_cache_57", F32, &[1, -1, 1280]),
    tensor!("next_cache_58", F32, &[1, -1, 1280]),
    tensor!("next_cache_59", F32, &[1, 1280, -1]),
    tensor!("next_cache_60", F32, &[1, -1, 1280]),
    tensor!("next_cache_61", F32, &[1, -1, 1280]),
    tensor!("next_cache_62", F32, &[1, -1, 1280]),
    tensor!("next_cache_63", F32, &[1, 1280, -1]),
    tensor!("next_cache_64", F32, &[1, -1, 1280]),
    tensor!("next_cache_65", F32, &[1, -1, 1280]),
    tensor!("next_cache_66", F32, &[1, -1, 1280]),
    tensor!("next_cache_67", F32, &[1, 1280, -1]),
    tensor!("next_cache_68", F32, &[1, -1, 1280]),
    tensor!("next_cache_69", F32, &[1, -1, 1280]),
    tensor!("next_cache_70", F32, &[1, -1, 1280]),
    tensor!("next_cache_71", F32, &[1, 1280, -1]),
    tensor!("next_cache_72", F32, &[1, -1, 1280]),
    tensor!("next_cache_73", F32, &[1, -1, 1280]),
    tensor!("next_cache_74", F32, &[1, -1, 1280]),
    tensor!("next_cache_75", F32, &[1, 1280, -1]),
    tensor!("next_cache_76", F32, &[1, -1, 1024]),
    tensor!("next_cache_77", F32, &[1, -1, 1024]),
    tensor!("next_cache_78", F32, &[1, -1, 1024]),
    tensor!("next_cache_79", F32, &[1, 1024, -1]),
    tensor!("next_cache_80", F32, &[1, -1, 1024]),
    tensor!("next_cache_81", F32, &[1, -1, 1024]),
    tensor!("next_cache_82", F32, &[1, -1, 1024]),
    tensor!("next_cache_83", F32, &[1, 1024, -1]),
    tensor!("next_cache_84", F32, &[1, -1, 1024]),
    tensor!("next_cache_85", F32, &[1, -1, 1024]),
    tensor!("next_cache_86", F32, &[1, -1, 1024]),
    tensor!("next_cache_87", F32, &[1, 1024, -1]),
    tensor!("next_cache_88", F32, &[1, -1, 1024]),
    tensor!("next_cache_89", F32, &[1, -1, 1024]),
    tensor!("next_cache_90", F32, &[1, -1, 1024]),
    tensor!("next_cache_91", F32, &[1, 1024, -1]),
    tensor!("next_cache_92", F32, &[1, -1, 1024]),
    tensor!("next_cache_93", F32, &[1, -1, 1024]),
    tensor!("next_cache_94", F32, &[1, -1, 1024]),
    tensor!("next_cache_95", F32, &[1, 1024, -1]),
    tensor!("next_cache_96", F32, &[1, -1, 1024]),
    tensor!("next_cache_97", F32, &[1, -1, 1024]),
    tensor!("next_cache_98", F32, &[1, -1, 1024]),
    tensor!("next_cache_99", F32, &[1, 1024, -1]),
];

pub(super) const DECODER_INPUTS: &[StreamingTensorSpec] = &[
    tensor!("x", I64, &[-1, 1]),
    tensor!("hi", F32, &[1, -1, 320]),
    tensor!("ci", F32, &[1, -1, 320]),
];

pub(super) const DECODER_OUTPUTS: &[StreamingTensorSpec] = &[
    tensor!("dec", F32, &[-1, 1, 320]),
    tensor!("ho", F32, &[1, -1, 320]),
    tensor!("co", F32, &[1, -1, 320]),
];

pub(super) const JOINT_INPUTS: &[StreamingTensorSpec] = &[
    tensor!("enc", F32, &[-1, 1024, -1]),
    tensor!("dec", F32, &[-1, 320, 1]),
];

pub(super) const RAW_JOINT_OUTPUTS: &[StreamingTensorSpec] =
    &[tensor!("joint", F32, &[-1, -1, 1, 2027])];

pub(super) const E2E_JOINT_OUTPUTS: &[StreamingTensorSpec] =
    &[tensor!("joint", F32, &[-1, -1, 1, 4027])];
