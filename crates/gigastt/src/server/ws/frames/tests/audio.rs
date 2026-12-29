#[test]
fn test_odd_byte_closes_configure_and_survives_empty_frames() {
    let mut input = super::AudioInput::default();
    let peer = ([127, 0, 0, 1], 1234).into();
    for _ in 0..999 {
        assert!(input.decode(&[], peer).unwrap().is_none());
    }
    assert!(!input.started);
    assert!(input.decode(&[1], peer).unwrap().unwrap().is_empty());
    assert!(input.started);
    assert!(input.decode(&[], peer).unwrap().is_none());
    let sample = input.decode(&[0], peer).unwrap().unwrap();
    assert_eq!(sample, [1.0 / 32768.0]);
    assert!(input.decode(&[], peer).is_err());
}
