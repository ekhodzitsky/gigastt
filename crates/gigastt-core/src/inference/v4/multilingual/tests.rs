use super::*;

#[test]
fn test_multilingual_hint_normalizes_and_preserves_alias_weight() {
    let parse = |tag: &str| {
        tag.parse::<LanguageHint>()
            .expect("known language hint")
            .as_vector()
    };
    assert_eq!(LanguageHint::default().as_vector(), parse(" Auto "));
    for (i, name) in LanguageHint::TAGS.iter().enumerate() {
        let vector = parse(name);
        assert_eq!(vector[i], 1.0);
        assert!(
            vector
                .into_iter()
                .enumerate()
                .all(|(j, n)| j == i || n.to_bits() == 0)
        );
    }
    assert_eq!(parse("KZ"), parse("kk"));
    assert_eq!(parse(" RU-RU-en "), parse("ru-en"));
    let vector = parse("kk-kz-en");
    assert_eq!(vector[2].to_bits(), (1.0f32 / 3.0).to_bits());
    assert_eq!(vector[3].to_bits(), (2.0f32 / 3.0).to_bits());
    assert_eq!(parse("auto-ru")[0], 0.5);
}

#[test]
fn test_multilingual_hint_rejects_unknown_and_untyped_formats() {
    for invalid in [
        "",
        "-ru",
        "ru-",
        "ru--en",
        "zz",
        "en-US",
        "[\"ru\"]",
        "{\"ru\":0.5}",
        "ру",
    ] {
        assert!(invalid.parse::<LanguageHint>().is_err(), "{invalid}");
    }
}
