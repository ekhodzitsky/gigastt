use super::*;
#[derive(Clone, Copy)]
pub(crate) enum NativeTestMode {
    Success,
    StartFailure,
    PacketFailure,
}

pub(crate) struct TestNativeSession {
    style: TranscriptStyle,
    samples: usize,
    fail_packet: bool,
}

impl TestNativeSession {
    pub(crate) fn push_pcm(
        &mut self,
        pcm: &[f32],
        final_packet: bool,
    ) -> Result<V4StreamingPacket, GigasttError> {
        if self.fail_packet {
            return Err(GigasttError::Inference {
                source: "scripted packet failure".into(),
            });
        }
        self.samples += pcm.len();
        let delta = gigastt_core::inference::v4::V4StreamingDelta {
            text: String::new(),
            words: vec![],
            tokens: vec![],
        };
        let (raw, e2e) = match self.style {
            TranscriptStyle::Raw => (Some(delta), None),
            TranscriptStyle::E2e => (None, Some(delta)),
            _ => panic!("unsupported fixture style"),
        };
        Ok(V4StreamingPacket {
            raw,
            e2e,
            samples: self.samples,
            encoded_frames: 0,
            finished: final_packet,
        })
    }
}
impl NativeTestMode {
    pub(crate) fn start(self, style: TranscriptStyle) -> Result<TestNativeSession, GigasttError> {
        if matches!(self, Self::StartFailure) {
            return Err(GigasttError::Inference {
                source: "scripted session start failure".into(),
            });
        }
        Ok(TestNativeSession {
            style,
            samples: 0,
            fail_packet: matches!(self, Self::PacketFailure),
        })
    }
}
impl NativeV4Streaming {
    pub(crate) fn mock_for_metrics(mode: NativeTestMode) -> Self {
        Self {
            engine: NativeEngine::Mock(mode),
            default_context: V4StreamContext::Ms320,
            default_hint: None,
        }
    }
}
