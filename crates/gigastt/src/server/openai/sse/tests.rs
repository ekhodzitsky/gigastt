use super::OpenAIStreamAssembler;

#[test]
fn test_stream_rewrites_only_correct_the_final_transcript() {
    let mut stream = OpenAIStreamAssembler::new();
    for (text, is_final, delta, transcript) in [
        ("  да  ", true, Some("да"), "да"),
        ("  мой", false, Some(" мой"), "да мой"),
        ("наш", false, None, "да мой"),
        ("мой дом", false, Some(" дом"), "да мой дом"),
        ("наш дом", true, None, "да наш дом"),
        (" ", true, None, "да наш дом"),
        ("🚀", false, Some(" 🚀"), "да наш дом 🚀"),
        ("", true, None, "да наш дом"),
        ("ещё", true, Some(" ещё"), "да наш дом ещё"),
    ] {
        assert_eq!(stream.push_segment(text, is_final).as_deref(), delta);
        assert_eq!(stream.text(), transcript);
    }
}
