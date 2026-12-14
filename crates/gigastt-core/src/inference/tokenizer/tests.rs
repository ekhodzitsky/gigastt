use super::*;
use std::io::Write;

fn create_test_vocab(content: &str) -> tempfile::NamedTempFile {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    write!(f, "{content}").unwrap();
    f
}

#[test]
fn test_load_vocab() {
    let f = create_test_vocab(".\t0\n,\t1\n▁в\t2\n<blk>\t3\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.vocab_size(), 4);
    assert_eq!(tok.blank_id(), 3);
}

#[test]
fn test_decode_basic() {
    let f = create_test_vocab(".\t0\n,\t1\n▁в\t2\n<blk>\t3\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.decode(&[2, 0]), "в.");
}

#[test]
fn test_decode_blank_skipped() {
    let f = create_test_vocab("а\t0\nб\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.decode(&[0, 2, 1]), "аб");
}

#[test]
fn test_decode_unk_skipped() {
    let f = create_test_vocab("<unk>\t0\nа\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.decode(&[0, 1]), "а");
}

#[test]
fn test_decode_word_boundary() {
    let f = create_test_vocab("▁привет\t0\n▁мир\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.decode(&[0, 1]), "привет мир");
}

#[test]
fn test_load_vocab_missing_file() {
    let result = Tokenizer::load(std::path::Path::new("/nonexistent/vocab.txt"));
    assert!(result.is_err());
}

#[test]
fn test_decode_empty() {
    let f = create_test_vocab("a\t0\n<blk>\t1\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.decode(&[]), "");
}

#[test]
fn test_token_text_out_of_range() {
    let f = create_test_vocab("a\t0\n<blk>\t1\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.token_text(999), "");
}

#[test]
fn test_token_text_unk_is_empty() {
    let f = create_test_vocab("<unk>\t0\na\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.token_text(0), "");
    assert_eq!(tok.token_text(2), "");
    assert_eq!(tok.token_text(1), "a");
}

#[test]
fn test_load_vocab_with_empty_lines_and_bare_integers() {
    let f = create_test_vocab("\n1025\na\t0\n\nb\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.vocab_size(), 3);
    assert_eq!(tok.token_text(0), "a");
    assert_eq!(tok.token_text(1), "b");
}

#[test]
fn test_load_vocab_no_whitespace_fallback() {
    let f = create_test_vocab("a\nb\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.vocab_size(), 3);
    assert_eq!(tok.token_text(0), "a");
}

#[test]
fn test_encode_phrase_char_vocab_longest_match() {
    // Char-style vocab plus a `▁`-prefixed boundary token. "аб" → [▁а? no].
    // Here "▁а", "б", "в" exist: "▁аб" greedily matches "▁а" then "б".
    let f = create_test_vocab("▁а\t0\nб\t1\nв\t2\n▁\t3\n<blk>\t4\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    let ids = tok.encode_phrase("аб").unwrap();
    assert_eq!(ids, vec![0, 1]);
    // Round-trips back to the phrase via decode.
    assert_eq!(tok.decode(&ids), "аб");
}

#[test]
fn test_encode_phrase_bpe_word_boundary() {
    // BPE-style vocab where whole words are single tokens.
    let f = create_test_vocab("▁привет\t0\n▁мир\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    let ids = tok.encode_phrase("привет мир").unwrap();
    assert_eq!(ids, vec![0, 1]);
    assert_eq!(tok.decode(&ids), "привет мир");
}

#[test]
fn test_encode_phrase_prefers_longest_token() {
    // "▁аб" must win over "▁а" + "б" when the longer piece exists.
    let f = create_test_vocab("▁а\t0\nб\t1\n▁аб\t2\n<blk>\t3\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert_eq!(tok.encode_phrase("аб").unwrap(), vec![2]);
}

#[test]
fn test_encode_phrase_unrepresentable_returns_none() {
    // 'я' is not in the vocab → the phrase can't be encoded.
    let f = create_test_vocab("▁а\t0\nб\t1\n<blk>\t2\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert!(tok.encode_phrase("яб").is_none());
}

#[test]
fn test_encode_phrase_empty_returns_none() {
    let f = create_test_vocab("▁а\t0\n<blk>\t1\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    assert!(tok.encode_phrase("   ").is_none());
    assert!(tok.encode_phrase("").is_none());
}

#[test]
fn test_load_vocab_non_numeric_after_whitespace_fallback() {
    let f = create_test_vocab("hello world abc\n<blk>\t1\n");
    let tok = Tokenizer::load(f.path()).unwrap();
    // "hello world abc" has whitespace but "abc" isn't a valid number, so whole line kept
    assert_eq!(tok.vocab_size(), 2);
    assert_eq!(tok.token_text(0), "hello world abc");
}
