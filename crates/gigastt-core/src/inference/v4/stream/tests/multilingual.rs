use super::*;
use V4StreamContext::{Ms160, Ms320, Ms640};
use V4StreamingStyles::{Both, E2e, Raw};

pub(super) fn conditioning_reset_and_exact_cache_blank_geometry() {
    let profile = StreamProfile::Multilingual;
    let state = State::new(Both, profile, WordStartAttribution::AuthorAlignment).unwrap();
    let cache = &state.acoustic;
    assert_eq!(cache.front.len(), 4);
    assert_eq!(cache.layers.len(), 100);
    assert_eq!(state.raw.as_ref().unwrap().greedy().label, 2026);
    assert_eq!(state.e2e.as_ref().unwrap().greedy().label, 4026);
    let tensors = || cache.front.iter().chain(&cache.layers);
    let bytes: usize = tensors().map(|t| floats(t).len() * 4).sum();
    assert_eq!(bytes, 8_256_768);
    assert!(tensors().all(|t| floats(t).iter().all(|v| v.to_bits() == 0)));
    let legacy = State::new(
        Both,
        StreamProfile::V4,
        WordStartAttribution::AuthorAlignment,
    )
    .unwrap();
    assert_eq!(legacy.acoustic.layers.len(), 54);
    assert_eq!(legacy.raw.unwrap().greedy().label, 1024);
    assert_eq!(legacy.e2e.unwrap().greedy().label, 1024);
}

// Exercise the three-symbol multilingual head path without model data.
// Blank-only logits never emit lexical tokens.
fn install_blank_head(head: &mut StreamHead, blank: usize, faults: &Arc<Faults>) {
    let StreamHead::Rnnt(head) = head else {
        panic!("expected RNNT mock")
    };
    let f = faults.clone();
    head.predictor = Box::new(Mock(move |inputs: &[Tensor]| {
        f.at(3)?;
        assert_eq!(i64_value(&inputs[0]), blank);
        Ok(predictor_output([0.; 3]))
    }));
    let f = faults.clone();
    head.joiner = Box::new(Mock(move |inputs: &[Tensor]| {
        f.at(4)?;
        assert_eq!(inputs[0].shape().dims(), &[1, 1024, 8]);
        let mut values = vec![-10.; 8 * (blank + 1)];
        for row in values.chunks_exact_mut(blank + 1) {
            row[blank] = -0.1;
        }
        Ok(vec![f32_tensor(&[1, 8, 1, blank + 1], values).unwrap()])
    }));
}

fn conditioned_engine(
    faults: &Arc<Faults>,
    seen: Arc<Mutex<Vec<Vec<f32>>>>,
) -> MultilingualV2StreamingEngine {
    let mut shared = Arc::try_unwrap(mock_engine(faults.clone()))
        .unwrap_or_else(|_| panic!("mock no longer unique"));
    shared.profile = StreamProfile::Multilingual;
    let f = faults.clone();
    shared.front = Box::new(Mock(move |inputs: &[Tensor]| {
        f.at(1)?;
        assert_eq!(inputs.len(), 6);
        Ok(front_output(inputs, 1024, 1.))
    }));
    let f = faults.clone();
    shared.step = Box::new(Mock(move |inputs: &[Tensor]| {
        f.at(2)?;
        assert_eq!(inputs.len(), 106);
        assert_eq!(inputs[5].shape().dims(), [1, 32]);
        seen.lock().push(floats(&inputs[5]).to_vec());
        let physical = inputs[0].shape().dims()[1];
        Ok(step_output(inputs, 1024, vec![0.; 1024 * physical], 6))
    }));
    install_blank_head(&mut shared.raw, 2026, faults);
    install_blank_head(&mut shared.e2e, 4026, faults);
    MultilingualV2StreamingEngine {
        shared: Arc::new(shared),
    }
}

fn check_cache(s: &MultilingualV2StreamingSession, value: f32) {
    let layer = &s.inner.state.as_ref().unwrap().acoustic.layers[0];
    assert!(floats(layer).iter().all(|x| *x == value));
}

fn check_recovery(
    s: &mut MultilingualV2StreamingSession,
    faults: &Faults,
    en: LanguageHint,
    mix: LanguageHint,
) {
    assert_eq!(s.language_hint(), en);
    s.set_language(mix).unwrap();
    faults.set(2, 1);
    assert!(s.push_pcm(&[0.; 320], true, Some(&faults.cancel)).is_err());
    assert!(s.inner.state.is_none());
    assert!(s.flush(None).is_err());
    faults.set(0, 0);
    s.set_language(en).unwrap();
    let out = s.push_pcm(&[0.; 320], true, None).unwrap();
    assert_eq!(out.encoded_frames, 1);
}

pub(super) fn independent_hints_and_reset() {
    let faults = Arc::new(Faults::default());
    let vectors = Arc::new(Mutex::new(Vec::new()));
    let engine = conditioned_engine(&faults, vectors.clone());
    let en: LanguageHint = "en".parse().unwrap();
    let kk: LanguageHint = "kz".parse().unwrap();
    let mix: LanguageHint = "ru-en".parse().unwrap();
    let mut a = engine.start_session(Ms160, Raw, en).unwrap();
    let mut b = engine.start_session(Ms640, E2e, kk).unwrap();
    assert!(engine.start_session(Ms320, Both, mix).is_err());
    assert!(engine.shared.start_session(Ms320, Both).is_err());
    let partial = a.push_pcm(&[0.; 319], false, None).unwrap();
    assert_eq!(partial.encoded_frames, 0);
    assert!(vectors.lock().is_empty());
    let end = b.push_pcm(&[0.; 320], true, None).unwrap();
    assert_eq!(end.encoded_frames, 1);
    let block = a.push_pcm(&[0.; 2561], false, None).unwrap();
    assert_eq!(block.encoded_frames, 4);
    assert_eq!(vectors.lock().as_slice(), [kk.as_vector(), en.as_vector()]);
    check_cache(&a, 1.);
    assert!(b.flush(None).unwrap().finished);
    b.set_language(mix).unwrap();
    assert_eq!(b.language_hint(), mix);
    assert_eq!(b.inner.state.as_ref().unwrap().samples, 0);
    check_cache(&b, 0.);
    let end = b.push_pcm(&[0.; 320], true, None).unwrap();
    assert_eq!(end.encoded_frames, 1);
    assert_eq!(vectors.lock().last().unwrap(), &mix.as_vector());
    check_recovery(&mut a, &faults, en, mix);
    drop(a);
    drop(b);
    assert_eq!(engine.shared.active.load(Ordering::Acquire), 0);
}
