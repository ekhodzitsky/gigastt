use super::*;

#[test]
#[cfg(not(miri))]
#[ignore = "local exact Multilingual-v2 wave files; decode only, no sessions or inference"]
fn test_multilingual_public_route_pcm_matches_archived_oracle() {
    use super::super::super::oracle::digest;
    let manifest = std::env::var_os("GIGASTT_MULTILINGUAL_ORACLE").expect("oracle manifest");
    let source: serde_json::Value =
        serde_json::from_slice(&std::fs::read(manifest).unwrap()).unwrap();
    let checked = [
        "ru_short_ru_en",
        "en_short_en",
        "kk_kk",
        "ky_ky",
        "uz_uz",
        "ru_short_ru",
    ];
    for id in checked {
        let c = source["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["fixture"]["id"] == id)
            .unwrap();
        let f = &c["fixture"];
        let path = Path::new(f["source_wav"].as_str().unwrap());
        let raw = std::fs::read(path).unwrap();
        assert_eq!(digest(&raw), f["source_wav_sha256"].as_str().unwrap());
        let actual_file = Input::Path(path).full(None, None).unwrap();
        let actual_bytes = Input::Bytes(Bytes::from(raw)).full(None, None).unwrap();
        let bits = |data: Vec<f32>| {
            data.into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        };
        assert_eq!(actual_file.len(), f["samples"].as_u64().unwrap() as usize);
        let a = bits(actual_file);
        assert_eq!(a, bits(actual_bytes));
        assert_eq!(digest(&a), f["pcm_sha256"].as_str().unwrap(), "{id}");
    }
}
