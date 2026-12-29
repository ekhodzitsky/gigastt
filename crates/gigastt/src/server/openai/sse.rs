//! OpenAI-compatible transcript SSE events and the append-only assembler.

use axum::response::sse::Event;
use serde::Serialize;

/// OpenAI streaming event: incremental text.
#[derive(Debug, Serialize)]
pub struct OpenAITranscriptDelta {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub delta: String,
}

/// OpenAI streaming event: full transcript at end of stream.
#[derive(Debug, Serialize)]
pub struct OpenAITranscriptDone {
    #[serde(rename = "type")]
    pub event_type: &'static str,
    pub text: String,
}

/// SSE `data:` payload for a text delta.
pub fn sse_delta_payload(delta: &str) -> String {
    serde_json::to_string(&OpenAITranscriptDelta {
        event_type: "transcript.text.delta",
        delta: delta.to_string(),
    })
    .unwrap_or_else(|_| r#"{"type":"transcript.text.delta","delta":""}"#.into())
}

/// SSE `data:` payload for the terminal done event.
pub fn sse_done_payload(text: &str) -> String {
    serde_json::to_string(&OpenAITranscriptDone {
        event_type: "transcript.text.done",
        text: text.to_string(),
    })
    .unwrap_or_else(|_| r#"{"type":"transcript.text.done","text":""}"#.into())
}

/// Build an axum SSE event for a delta / done / `[DONE]` marker.
pub fn sse_event_data(data: impl Into<String>) -> Event {
    Event::default().data(data.into())
}

/// Tracks append-only OpenAI text for progressive streaming.
///
/// Gigastt partials rewrite the *current* utterance; finals close it.
/// Deltas are emitted only when the cumulative view is a prefix extension of
/// what was already sent (OpenAI deltas are append-only — never retract).
#[derive(Debug, Default)]
pub struct OpenAIStreamAssembler {
    text: String,
    /// Byte boundary after the last final, before any separator and live text.
    committed: usize,
}

impl OpenAIStreamAssembler {
    pub fn new() -> Self {
        Self::default()
    }

    /// Full transcript for the terminal `transcript.text.done` event.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Ingest one native segment; return an optional delta to send.
    pub fn push_segment(&mut self, text: &str, is_final: bool) -> Option<String> {
        let live = text.trim();
        let emitted = self.text[self.committed..].trim_start();
        let extension = live.starts_with(emitted) && live.len() > emitted.len();
        if !is_final && !extension {
            return None;
        }

        // A rewritten final corrects the terminal transcript without retracting deltas.
        let previous = self.text.len();
        self.text.truncate(self.committed);
        if !live.is_empty() {
            if self.committed != 0 {
                self.text.push(' ');
            }
            self.text.push_str(live);
        }
        if is_final {
            self.committed = self.text.len();
        }
        extension.then(|| self.text[previous..].to_owned())
    }
}

#[cfg(test)]
mod tests;
