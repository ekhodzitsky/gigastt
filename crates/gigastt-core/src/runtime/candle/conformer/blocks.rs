//! Subsampling, rotary MHSA, feed-forward, and convolution blocks.

use candle_core::{Result, Tensor};
use candle_nn::{Conv1d, Conv1dConfig, LayerNorm, Linear, Module, VarBuilder};

use super::EncoderConfig;
use super::rope::apply_rotary_pos_emb;

/// Each strided convolution halves the time dimension.
pub(super) struct StridingSubsampling {
    convs: Vec<Conv1d>,
}

impl StridingSubsampling {
    pub(super) fn load(config: &EncoderConfig, vb: VarBuilder) -> Result<Self> {
        let n_layers = (config.subsampling_factor as f64).log2() as usize;
        let kernel_size = config.subs_kernel_size;
        let padding = (kernel_size - 1) / 2;
        let cfg = Conv1dConfig {
            padding,
            stride: 2,
            dilation: 1,
            groups: 1,
            ..Default::default()
        };

        let mut convs = Vec::with_capacity(n_layers);
        let mut in_ch = config.feat_in;

        for i in 0..n_layers {
            // PyTorch stores the ReLUs at odd indices.
            let layer_idx = i * 2;
            let conv = candle_nn::conv1d(
                in_ch,
                config.d_model,
                kernel_size,
                cfg,
                vb.pp(format!("conv.{layer_idx}")),
            )?;
            convs.push(conv);
            in_ch = config.d_model;
        }

        Ok(Self { convs })
    }

    /// Convert `[batch, time, mel]` to `[batch, encoded_time, d_model]`.
    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let mut h = x.transpose(1, 2)?;
        for conv in &self.convs {
            h = conv.forward(&h)?;
            h = h.relu()?;
        }
        h.transpose(1, 2)
    }
}

/// Multi-head self-attention with rotary position embeddings.
pub(super) struct RotaryMHSA {
    linear_q: Linear,
    linear_k: Linear,
    linear_v: Linear,
    linear_out: Linear,
    n_heads: usize,
    d_k: usize,
}

impl RotaryMHSA {
    pub(super) fn load(d_model: usize, n_heads: usize, vb: VarBuilder) -> Result<Self> {
        let d_k = d_model / n_heads;
        let linear_q = candle_nn::linear(d_model, d_model, vb.pp("linear_q"))?;
        let linear_k = candle_nn::linear(d_model, d_model, vb.pp("linear_k"))?;
        let linear_v = candle_nn::linear(d_model, d_model, vb.pp("linear_v"))?;
        let linear_out = candle_nn::linear(d_model, d_model, vb.pp("linear_out"))?;

        Ok(Self {
            linear_q,
            linear_k,
            linear_v,
            linear_out,
            n_heads,
            d_k,
        })
    }

    /// GigaAM rotates the raw inputs before the linear Q/K projections.
    pub(super) fn forward(
        &self,
        x: &Tensor,
        (cos, sin): &(Tensor, Tensor),
        att_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t, _) = x.dims3()?;
        let x_rope = x.transpose(0, 1)?.reshape((t, b, self.n_heads, self.d_k))?;
        let (q_rope, k_rope) = apply_rotary_pos_emb(&x_rope, &x_rope, cos, sin)?;

        let flatten = |x: &Tensor| x.reshape((t, b, self.n_heads * self.d_k))?.transpose(0, 1);
        let q_in = flatten(&q_rope)?;
        let k_in = flatten(&k_rope)?;
        let v_in = flatten(&x_rope)?;

        let project = |layer: &Linear, input: &Tensor| {
            layer
                .forward(input)?
                .reshape((b, t, self.n_heads, self.d_k))?
                .transpose(1, 2)?
                .contiguous()
        };
        let q = project(&self.linear_q, &q_in)?;
        let k = project(&self.linear_k, &k_in)?;
        let v = project(&self.linear_v, &v_in)?;

        let scale = (self.d_k as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? / scale)?;
        let attn = Self::attention_weights(scores, att_mask)?;
        let context = attn
            .matmul(&v)?
            .transpose(1, 2)?
            .reshape((b, t, self.n_heads * self.d_k))?;
        self.linear_out.forward(&context)
    }

    fn attention_weights(mut scores: Tensor, mask: Option<&Tensor>) -> Result<Tensor> {
        let mask = mask.map(|m| m.unsqueeze(1)).transpose()?;
        if let Some(mask) = &mask {
            let fill = Tensor::new(-10_000f32, scores.device())?.broadcast_as(scores.shape())?;
            scores = mask.where_cond(&fill, &scores)?;
        }
        let attn = candle_nn::ops::softmax_last_dim(&scores)?;
        match mask {
            Some(mask) => mask.where_cond(&Tensor::zeros_like(&attn)?, &attn),
            None => Ok(attn),
        }
    }
}

/// Linear → SiLU → Linear.
pub(super) struct ConformerFeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl ConformerFeedForward {
    pub(super) fn load(d_model: usize, d_ff: usize, vb: VarBuilder) -> Result<Self> {
        let linear1 = candle_nn::linear(d_model, d_ff, vb.pp("linear1"))?;
        let linear2 = candle_nn::linear(d_ff, d_model, vb.pp("linear2"))?;
        Ok(Self { linear1, linear2 })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let h = self.linear1.forward(x)?;
        let h = candle_nn::Activation::Silu.forward(&h)?;
        self.linear2.forward(&h)
    }
}

/// Pointwise convolution → GLU → depthwise convolution → LayerNorm → SiLU → pointwise convolution.
pub(super) struct ConformerConvolution {
    pointwise_conv1: Conv1d,
    depthwise_conv: Conv1d,
    norm: LayerNorm,
    pointwise_conv2: Conv1d,
    d_model: usize,
}

impl ConformerConvolution {
    pub(super) fn load(d_model: usize, kernel_size: usize, vb: VarBuilder) -> Result<Self> {
        let padding = (kernel_size - 1) / 2;

        let pointwise = Conv1dConfig::default();
        let pointwise_conv1 =
            candle_nn::conv1d(d_model, d_model * 2, 1, pointwise, vb.pp("pointwise_conv1"))?;

        let depthwise = Conv1dConfig {
            padding,
            groups: d_model,
            ..Default::default()
        };
        let depthwise_conv = candle_nn::conv1d(
            d_model,
            d_model,
            kernel_size,
            depthwise,
            vb.pp("depthwise_conv"),
        )?;

        // The converted PyTorch weights keep the original batch_norm key.
        let norm = candle_nn::layer_norm(d_model, 1e-5, vb.pp("batch_norm"))?;
        let pointwise_conv2 =
            candle_nn::conv1d(d_model, d_model, 1, pointwise, vb.pp("pointwise_conv2"))?;

        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            norm,
            pointwise_conv2,
            d_model,
        })
    }

    pub(super) fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Conv1d expects channels first, LayerNorm expects them last.
        let h = x.transpose(1, 2)?;
        let h = self.pointwise_conv1.forward(&h)?;

        // GLU gates the first half of the projected channels with the second.
        let h1 = h.narrow(1, 0, self.d_model)?;
        let h2 = h.narrow(1, self.d_model, self.d_model)?;
        let h = (h1 * candle_nn::ops::sigmoid(&h2)?)?;

        let h = self.depthwise_conv.forward(&h)?;
        let h = h.transpose(1, 2)?;
        let h = self.norm.forward(&h)?;
        let h = h.transpose(1, 2)?;
        let h = candle_nn::Activation::Silu.forward(&h)?;
        let h = self.pointwise_conv2.forward(&h)?;
        h.transpose(1, 2)
    }
}
