//! Model loading for verified streaming profiles.

use super::*;
use crate::model::{
    CtcStreamingArtifactRole as CtcRole, QualifiedMultilingualStreamingPack,
    QualifiedV4CtcStreamingPack, QualifiedV4StreamingPack, StreamingArtifactRole as Role,
};
use crate::runtime::ort::v4::{
    load_multilingual_streaming_cpu, load_verified_ctc_streaming_cpu, load_verified_streaming_cpu,
};

impl Head {
    fn load_multilingual(
        pack: &QualifiedMultilingualStreamingPack,
        style: TranscriptStyle,
    ) -> AnyResult<Self> {
        let (predictor, joiner, _) = Role::for_style(style);
        Ok(Self {
            tokenizer: V4Tokenizer::from_multilingual_streaming_pack(pack, style)?,
            predictor: load_multilingual_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_multilingual_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
    fn load(pack: &QualifiedV4StreamingPack, style: TranscriptStyle) -> AnyResult<Self> {
        let (predictor, joiner, _) = Role::for_style(style);
        Ok(Self {
            tokenizer: V4Tokenizer::from_bytes(style, &pack.read_tokenizer_bytes(style)?)?,
            predictor: load_verified_streaming_cpu(pack.read_graph_bytes(predictor)?)?,
            joiner: load_verified_streaming_cpu(pack.read_graph_bytes(joiner)?)?,
        })
    }
}

impl CtcHead {
    fn load(pack: &QualifiedV4CtcStreamingPack, style: TranscriptStyle) -> AnyResult<Self> {
        Ok(Self {
            vocabulary: pack
                .vocabulary(style)?
                .into_iter()
                .map(|c| c.to_string())
                .collect(),
            scorer: load_verified_ctc_streaming_cpu(pack.read_head(style)?)?,
        })
    }
}

impl V4StreamingEngine {
    /// Load a side-loaded verified streaming pack and explicit local MKL runtime.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedV4StreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack_with_runtime(&pack, mkl_runtime_dir)
    }
    /// Load verified graph/tokenizer bytes from a validated streaming pack.
    pub fn from_pack(
        pack: &QualifiedV4StreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        Self::from_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_pack_with_runtime(
        pack: &QualifiedV4StreamingPack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            Ok(Self {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_verified_streaming_cpu(pack.read_graph_bytes(Role::Frontend)?)?,
                step: load_verified_streaming_cpu(pack.read_graph_bytes(Role::Step)?)?,
                e2e: StreamHead::Rnnt(Box::new(Head::load(pack, TranscriptStyle::E2e)?)),
                raw: StreamHead::Rnnt(Box::new(Head::load(pack, TranscriptStyle::Raw)?)),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::V4,
            })
        };
        load().map_err(|e| {
            model_error(
                format!("qualified v4 streaming pack {}", pack.identity()),
                e,
            )
        })
    }
    /// Explicitly load a distinct pinned CTC streaming profile. No RNNT fallback.
    pub fn load_ctc(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_ctc_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_ctc_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedV4CtcStreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_ctc_pack_with_runtime(&pack, mkl_runtime_dir)
    }
    /// Load the exact verified native CTC graph group and independent heads.
    pub fn from_ctc_pack(
        pack: &QualifiedV4CtcStreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        Self::from_ctc_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_ctc_pack_with_runtime(
        pack: &QualifiedV4CtcStreamingPack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<Self> {
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            Ok(Self {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_verified_ctc_streaming_cpu(pack.read_graph(CtcRole::Frontend)?)?,
                step: load_verified_ctc_streaming_cpu(pack.read_graph(CtcRole::Step)?)?,
                e2e: StreamHead::Ctc(CtcHead::load(pack, TranscriptStyle::E2e)?),
                raw: StreamHead::Ctc(CtcHead::load(pack, TranscriptStyle::Raw)?),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::Ctc,
            })
        };
        load().map_err(|e| {
            model_error(
                format!("qualified v4 CTC streaming pack {}", pack.identity()),
                e,
            )
        })
    }
}

impl MultilingualV2StreamingEngine {
    /// Explicitly load a verified conditioned streaming pack and pinned local MKL runtime.
    pub fn load(pack_dir: &Path, mkl_runtime_dir: &Path) -> Result<Self, GigasttError> {
        Self::load_with_runtime(pack_dir, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn load_with_runtime(
        pack_dir: &Path,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let pack = QualifiedMultilingualStreamingPack::load(pack_dir)
            .map_err(|e| model_error(pack_dir.display().to_string(), e))?;
        Self::from_pack_with_runtime(&pack, mkl_runtime_dir)
    }

    /// Construct only from the distinct qualified streaming descriptor, not a full-context pack.
    pub fn from_pack(
        pack: &QualifiedMultilingualStreamingPack,
        mkl_runtime_dir: &Path,
    ) -> Result<Self, GigasttError> {
        Self::from_pack_with_runtime(pack, Some(mkl_runtime_dir))
    }

    /// With `v4-portable`, an absent MKL directory selects the Rust frontend.
    pub fn from_pack_with_runtime(
        pack: &QualifiedMultilingualStreamingPack,
        mkl_runtime_dir: Option<&Path>,
    ) -> Result<Self, GigasttError> {
        let load = || -> AnyResult<V4StreamingEngine> {
            let frontend = V4Frontend::with_mkl_dir(mkl_runtime_dir)?;
            Ok(V4StreamingEngine {
                mel: Box::new(move |pcm| Ok(frontend.compute(pcm)?.values)),
                front: load_multilingual_streaming_cpu(pack.read_graph_bytes(Role::Frontend)?)?,
                step: load_multilingual_streaming_cpu(pack.read_graph_bytes(Role::Step)?)?,
                raw: StreamHead::Rnnt(Box::new(Head::load_multilingual(
                    pack,
                    TranscriptStyle::Raw,
                )?)),
                e2e: StreamHead::Rnnt(Box::new(Head::load_multilingual(
                    pack,
                    TranscriptStyle::E2e,
                )?)),
                request: Mutex::new(()),
                active: AtomicUsize::new(0),
                pack_identity: pack.identity().to_owned(),
                profile: StreamProfile::Multilingual,
            })
        };
        Ok(Self {
            shared: Arc::new(load().map_err(|e| {
                model_error(
                    format!(
                        "qualified Multilingual-v2 streaming pack {}",
                        pack.identity()
                    ),
                    e,
                )
            })?),
        })
    }
}
