#![allow(dead_code, reason = "Optional provider entry points")]

use crate::runtime::{error::RuntimeError, factory::Runtime, session::RuntimeSession};

use super::config::EncoderConfig;
use super::conformer::ConformerEncoder;
use super::factory::CandleDevice;
use super::session::{DecoderSession, EncoderSession, JoinerSession};

/// Candle runtime owning a device handle.
pub struct CandleRuntime {
    device: candle_core::Device,
}

impl CandleRuntime {
    pub fn new(dev: CandleDevice) -> Result<Self, RuntimeError> {
        let device = match dev {
            CandleDevice::Metal => candle_core::Device::new_metal(0).map_err(|e| {
                RuntimeError::InferenceFailed(format!("candle Metal device init failed: {e}"))
            })?,
            CandleDevice::Cpu => candle_core::Device::Cpu,
        };
        Ok(Self { device })
    }
}

impl Runtime for CandleRuntime {
    fn load_session(
        &self,
        model_path: &std::path::Path,
        is_encoder: bool,
    ) -> Result<Box<dyn RuntimeSession>, RuntimeError> {
        // The converted Candle weights live in a `candle/` subdirectory next to
        // the ONNX models: `<model_dir>/candle/{encoder,decoder,joiner}.safetensors`.
        // Encoder is flagged explicitly; otherwise dispatch by filename.
        let dir = model_path.parent().ok_or_else(|| {
            RuntimeError::InferenceFailed("model path has no parent directory".to_string())
        })?;

        let role = Role::from_path(model_path, is_encoder)?;
        let path = dir.join(role.relative_path());
        let vb = self.var_builder(&path)?;
        let load_error = |message| RuntimeError::LoadFailed { path, message };
        let device = self.device.clone();
        match role {
            Role::Encoder => {
                let encoder = ConformerEncoder::load(&EncoderConfig::v3_rnnt(), vb)
                    .map_err(|e| load_error(e.to_string()))?;
                Ok(Box::new(EncoderSession::new(encoder, device)))
            }
            Role::Decoder => Ok(Box::new(
                DecoderSession::load(vb, device).map_err(|e| load_error(e.to_string()))?,
            )),
            Role::Joiner => Ok(Box::new(
                JoinerSession::load(vb, device).map_err(|e| load_error(e.to_string()))?,
            )),
        }
    }
}

enum Role {
    Encoder,
    Decoder,
    Joiner,
}

impl Role {
    fn from_path(path: &std::path::Path, is_encoder: bool) -> Result<Self, RuntimeError> {
        if is_encoder {
            return Ok(Self::Encoder);
        }
        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("decoder") {
            Ok(Self::Decoder)
        } else if name.contains("joint") || name.contains("joiner") {
            Ok(Self::Joiner)
        } else {
            Err(RuntimeError::InferenceFailed(format!(
                "candle backend cannot classify model file: {name}"
            )))
        }
    }

    fn relative_path(&self) -> &'static str {
        match self {
            Self::Encoder => "candle/encoder.safetensors",
            Self::Decoder => "candle/decoder.safetensors",
            Self::Joiner => "candle/joiner.safetensors",
        }
    }
}

impl CandleRuntime {
    /// Build an F32 `VarBuilder` over a sibling `candle/*.safetensors`, with a
    /// clear error when the converted weights are missing.
    fn var_builder(
        &self,
        st: &std::path::Path,
    ) -> Result<candle_nn::VarBuilder<'static>, RuntimeError> {
        if !st.exists() {
            return Err(RuntimeError::LoadFailed {
                path: st.to_path_buf(),
                message: format!(
                    "candle weights not found ({}); run benchmark/research/models/convert_gigaam_candle.py",
                    st.file_name().and_then(|n| n.to_str()).unwrap_or("?")
                ),
            });
        }
        // SAFETY: `from_mmaped_safetensors` memory-maps `st` and requires the
        // file to stay valid and unchanged for the VarBuilder's lifetime. `st`
        // lives under `~/.gigastt/models/candle/`, is produced by gigastt's own
        // converter, and is not mutated or truncated by gigastt while loaded. The
        // preceding `exists()` check is advisory only; the mmap call itself is the
        // authoritative error path (a missing/corrupt file returns `Err` here).
        unsafe {
            candle_nn::VarBuilder::from_mmaped_safetensors(
                std::slice::from_ref(&st.to_path_buf()),
                candle_core::DType::F32,
                &self.device,
            )
            .map_err(|e| RuntimeError::LoadFailed {
                path: st.to_path_buf(),
                message: e.to_string(),
            })
        }
    }
}

#[cfg(test)]
mod tests;
