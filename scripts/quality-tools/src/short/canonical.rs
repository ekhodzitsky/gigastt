//! Python-compatible ensure_ascii=True compact JSON for recorded approval hashes.
use anyhow::Result;
use serde_json::Value;
use std::fmt::Write;

pub(super) fn python_json(value: &Value) -> Result<Vec<u8>> {
    // serde_json's default object representation orders keys. All strings in
    // the approval schema must use Python's ensure_ascii=True UTF-16 escapes.
    let compact = serde_json::to_string(value)?;
    let mut result = String::new();
    for ch in compact.chars() {
        if (ch as u32) >= 0x7f {
            for code in ch.encode_utf16(&mut [0; 2]) {
                write!(result, "\\u{code:04x}")?;
            }
        } else {
            result.push(ch);
        }
    }
    Ok(result.into_bytes())
}
