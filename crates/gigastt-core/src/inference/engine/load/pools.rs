//! Assemble preloaded triplets, route requests and manage pool lifetime.
use super::*;

pub(crate) struct LoadOptions {
    pub(crate) pool_size: usize,
    pub(crate) min_size: usize,
    pub(crate) batch_pool_size: usize,
    pub(crate) encoder_intra_threads: usize,
    pub(crate) allow_cpu_fallback: bool,
    pub(crate) execution_provider: &'static str,
}

#[cfg(any(test, feature = "__internals"))]
impl LoadOptions {
    pub(crate) fn cpu(pool_size: usize, encoder_intra_threads: usize) -> Self {
        Self {
            pool_size,
            min_size: pool_size,
            batch_pool_size: 0,
            encoder_intra_threads,
            allow_cpu_fallback: true,
            execution_provider: "cpu",
        }
    }
}

pub(crate) struct LoadedParts {
    pub(crate) pool: SessionPool,
    pub(crate) batch_pool: Option<SessionPool>,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) variant: ModelVariant,
    pub(crate) int8: bool,
    pub(crate) ane_encoder: bool,
    pub(crate) execution_provider: &'static str,
    #[cfg(feature = "diarization-runtime")]
    pub(crate) speaker_encoder: Option<LazySpeakerEncoder>,
}

impl Engine {
    /// Assemble a loaded engine with optional text processing, biasing and VAD disabled.
    pub(crate) fn from_loaded_parts(parts: LoadedParts) -> Self {
        let features = if parts.int8 {
            FeatureExtractor::new()
        } else {
            FeatureExtractor::for_variant(parts.variant)
        };
        Self {
            speech_admission: None,
            pool: parts.pool,
            batch_pool: parts.batch_pool,
            tokenizer: parts.tokenizer,
            features,
            variant: parts.variant,
            punctuator: None,
            itn: false,
            biaser: None,
            vad: None,
            vad_config: crate::vad::VadConfig::default(),
            endpoint_mode: EndpointMode::Auto,
            endpoint_silence: crate::inference::EndpointSilence::default(),
            stream_max_window_samples: STREAM_MAX_WINDOW_SAMPLES,
            // Stable-prefix commits reduced slide-boundary WER from 10.6% to 2.1%
            // on 10 labelled Golos fixtures at the default 2.5 s window, with
            // no measurable change to TTFP or encoder cost.
            stream_stable_prefix: true,
            int8: parts.int8,
            ane_encoder: parts.ane_encoder,
            execution_provider: parts.execution_provider.into(),
            file_window_concurrency: 1,
            #[cfg(feature = "diarization-runtime")]
            speaker_encoder: parts.speaker_encoder,
        }
    }

    /// Split off the batch pool, leaving at least one interactive triplet.
    /// Size zero shares the interactive pool. Generic for model-free routing tests.
    pub(crate) fn split_pool<T: Send>(
        items: Vec<T>,
        batch_pool_size: usize,
    ) -> (Pool<T>, Option<Pool<T>>) {
        let (interactive, batch) = sizing::split_pool_items(items, batch_pool_size);
        (Pool::new(interactive), batch.map(Pool::new))
    }

    /// Probe one triplet with a second of silence to trigger lazy provider
    /// initialization and catch failures that surface only at prediction time.
    pub(crate) fn warmup_one(&self) -> Result<(), GigasttError> {
        self.warmup_one_on(&self.pool)
    }

    /// Warm a single triplet from a specific pool with ~1 s of silence.
    pub(crate) fn warmup_one_on(&self, pool: &SessionPool) -> Result<(), GigasttError> {
        let silence = vec![0.0f32; 16000]; // 1 s at 16 kHz
        let mut guard = pool
            .checkout_blocking()
            .map_err(|e| GigasttError::Inference {
                source: Box::new(e),
            })?;
        self.transcribe_samples(&silence, &mut guard)?;
        Ok(())
    }

    /// Warm up every pooled session triplet with a ~1 s silent inference
    /// so the first real request doesn't pay the EP compile /
    /// first-allocation cost.
    ///
    /// Sequential checkouts visit each pooled triplet exactly once because
    /// check-in returns items to the back of the FIFO queue.
    ///
    /// # Errors
    ///
    /// Returns [`GigasttError::Inference`] if a warmup inference fails — with
    /// the `coreml` feature this is unexpected, because [`Engine::load`]
    /// already probed the pool and fell back to the CPU EP if needed.
    pub fn warmup(&self) -> Result<(), GigasttError> {
        for _ in 0..self.pool.total() {
            self.warmup_one()?;
        }
        if let Some(ref batch) = self.batch_pool {
            for _ in 0..batch.total() {
                self.warmup_one_on(batch)?;
            }
        }
        Ok(())
    }

    /// The pool REST file transcription should use: the dedicated batch pool
    /// when one was split off, otherwise the interactive pool.
    pub fn pool_for_batch(&self) -> &SessionPool {
        self.batch_pool.as_ref().unwrap_or(&self.pool)
    }

    /// Close both the interactive and batch pools so every waiter wakes with
    /// `PoolError::Closed` during graceful shutdown.
    pub fn close_pools(&self) {
        self.pool.close();
        if let Some(ref batch) = self.batch_pool {
            batch.close();
        }
    }
}
