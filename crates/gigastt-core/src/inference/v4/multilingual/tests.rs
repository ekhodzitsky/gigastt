use super::*;

#[test]
fn test_multilingual_hint_normalizes_and_preserves_alias_weight() {
    let parse = |tag: &str| tag.parse::<LanguageHint>().unwrap().as_vector();
    let check = |tag, expected: [f32; 32]| {
        assert_eq!(
            parse(tag).map(f32::to_bits),
            expected.map(f32::to_bits),
            "{tag}"
        );
    };
    assert_eq!(LanguageHint::default().as_vector(), parse(" Auto "));
    for (i, name) in LanguageHint::TAGS.iter().enumerate() {
        let mut expected = [0.0_f32; 32];
        expected[i] = 1.0;
        check(name, expected);
    }
    assert_eq!(parse("KZ"), parse("kk"));
    assert_eq!(parse(" RU-RU-en "), parse("ru-en"));
    // Repeated spellings collapse before trimming individual tags or resolving aliases.
    for (tag, slots) in [
        ("kk-kz-en", [0., 0., 1. / 3., 2. / 3.]),
        ("ru- ru-en", [0., 2. / 3., 1. / 3., 0.]),
        ("ru-ru-en", [0., 0.5, 0.5, 0.]),
        ("auto-ru", [0.5, 0.5, 0., 0.]),
    ] {
        let mut expected = [0.0_f32; 32];
        expected[..4].copy_from_slice(&slots);
        check(tag, expected);
    }
}

#[test]
fn test_multilingual_hint_rejects_unknown_and_untyped_formats() {
    let invalid_tags = ["", "-ru", "ru-", "ru--en", "zz", "en-US", "ру"];
    for invalid in invalid_tags.into_iter().chain(["[\"ru\"]", "{\"ru\":0.5}"]) {
        assert!(invalid.parse::<LanguageHint>().is_err(), "{invalid}");
    }
}
