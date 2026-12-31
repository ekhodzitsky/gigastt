use super::*;

fn labels(delta: &V4StreamingDelta) -> Vec<(usize, usize)> {
    delta.tokens.iter().map(|t| (t.id, t.frame)).collect()
}

pub(super) fn collapse_across_packets_and_blank() {
    // class 2 is blank; the tie in row zero must select the first ID.
    let mut state = CtcState::default();
    let mut first = V4StreamingDelta::empty();
    state
        .collapse(&[-0.1, -0.1, -5., -0.2, -0.5, -5.], 3, &mut first)
        .unwrap();
    assert_eq!(first.ctc_labels, [0, 0]);
    assert_eq!(labels(&first), [(0, 0)]);
    assert_eq!(state.previous, Some(0));
    let mut second = V4StreamingDelta::empty();
    state.collapse(&[], 3, &mut second).unwrap();
    assert_eq!(state.previous, Some(0));
    state
        .collapse(
            &[
                -0.1, -3., -5., -4., -5., -0.1, -0.1, -5., -5., -4., -0.1, -5.,
            ],
            3,
            &mut second,
        )
        .unwrap();
    assert_eq!(second.ctc_labels, [0, 2, 0, 1]);
    assert_eq!(labels(&second), [(0, 4), (1, 5)]);
    assert_eq!(state.previous, Some(1));
    assert_eq!(state.frame_offset, 6);
    assert_eq!(second.tokens[0].confidence, f64::from(-0.1_f32).exp());
    let fresh = CtcState::default();
    assert_eq!(fresh.previous, None);
    assert_eq!(fresh.frame_offset, 0);
}

fn new_head(ch: &str) -> StreamHead {
    StreamHead::Ctc(CtcHead {
        vocabulary: vec![" ".into(), ch.into()],
        scorer: Box::new(Mock(|inputs: &[Tensor]| {
            let frames = inputs[0].shape().dims()[2];
            let mut values = vec![-10.; frames * 3];
            for (index, row) in values.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                row[if index == 1 { 2 } else { 1 }] = -0.1;
            }
            Ok(vec![f32_tensor(&[1, frames, 3], values).unwrap()])
        })),
    })
}

fn frames(packet: V4StreamingPacket) -> Vec<usize> {
    packet.raw.unwrap().tokens.iter().map(|t| t.frame).collect()
}

pub(super) fn streaming_state_reset_and_independent_heads() {
    let mut engine = mock_engine(Arc::new(Faults::default()));
    let inner = Arc::get_mut(&mut engine).unwrap();
    inner.profile = StreamProfile::Ctc;
    inner.raw = new_head("а");
    inner.e2e = new_head("А");
    let mut session = engine
        .start_session(V4StreamContext::Ms160, V4StreamingStyles::Both)
        .unwrap();
    let first = session.push_pcm(&vec![0.; 2720], false, None).unwrap();
    assert_eq!(first.encoded_frames, 4);
    assert_eq!(frames(first), [0, 2]);
    let state = session.state.as_ref().unwrap();
    assert_eq!(state.raw.as_ref().unwrap().frame_offset(), 4);
    let second = session.push_pcm(&vec![0.; 2560], false, None).unwrap();
    assert_eq!(second.encoded_frames, 8);
    assert_eq!(frames(second), [6]);
    let final_packet = session.flush(None).unwrap();
    assert_eq!(final_packet.raw.unwrap().text, "ааа");
    assert_eq!(final_packet.e2e.unwrap().text, "ААА");
    session.reset(V4StreamContext::Ms320).unwrap();
    let state = session.state.as_ref().unwrap();
    assert_eq!(state.raw.as_ref().unwrap().frame_offset(), 0);
    assert!(state.e2e.as_ref().unwrap().tokens.is_empty());
}
