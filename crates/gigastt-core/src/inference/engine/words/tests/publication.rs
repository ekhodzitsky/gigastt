use super::*;
use crate::inference::TranscriptSnapshot;

struct MappedWindows {
    regions: Vec<(usize, usize)>,
}
impl PcmWindows for MappedWindows {
    fn next_window(&mut self) -> Result<Option<PcmWindow<'_>>, GigasttError> {
        Ok(None)
    }
    fn remap_stable_before(&self) -> f64 {
        self.regions
            .iter()
            .map(|(start, end)| end - start)
            .sum::<usize>() as f64
            / 16000.0
    }
    fn remap_words(&self, words: &mut [WordInfo]) {
        for word in words {
            word.start = crate::vad::remap_compressed_seconds(word.start, &self.regions, 16000.0);
            word.end = crate::vad::remap_compressed_seconds(word.end, &self.regions, 16000.0);
        }
    }
}

fn sink(snapshot: &TranscriptSnapshot) -> impl Fn(WordUpdate) + '_ {
    let writer = std::cell::RefCell::new(crate::inference::state::SnapshotPublisher::default());
    move |update: WordUpdate| {
        writer.borrow_mut().publish(
            snapshot,
            update.retained,
            update.words,
            update.channel,
            123.0,
        )
    }
}

#[test]
fn test_publication_remaps_previously_clamped_vad_tail() {
    let snapshot = TranscriptSnapshot::default();
    let publish = sink(&snapshot);
    let ctl = DecodeControls {
        on_partial: Some(&publish),
        ..Default::default()
    };
    let mut source = MappedWindows {
        regions: vec![(0, 16000)],
    };
    let words = vec![
        WordInfo::new("first", 0.0, 0.5, 0.9, None),
        WordInfo::new("tail", 0.75, 1.1, 0.8, None),
    ];
    let mut transcript = WindowTranscript::default();
    transcript.words.extend(words);
    transcript.publish(&source, ctl, 0).unwrap();
    assert_eq!(snapshot.get().unwrap().words[1].end, 1.0);
    source.regions.push((32000, 48000));
    transcript
        .publish(&source, ctl, transcript.words.len())
        .unwrap();
    let mut expected = transcript.words;
    source.remap_words(&mut expected);
    assert_eq!(
        serde_json::to_value(snapshot.get().unwrap().words).unwrap(),
        serde_json::to_value(expected).unwrap()
    );
    assert_eq!(snapshot.get().unwrap().words[1].end, 2.1);
}

fn stitch(transcript: &mut WindowTranscript, n: usize, ctl: DecodeControls<'_>) -> usize {
    let start = n * 20 * 16000;
    let words = (0..24)
        .map(|offset| {
            let id = n * 20 + offset;
            WordInfo::new(format!("word{id}"), id as f64, id as f64 + 0.5, 0.9, None)
        })
        .collect();
    let old = transcript.words.clone();
    let retained = transcript.stitch(start..start + 24 * 16000, words, ctl);
    assert_eq!(
        serde_json::to_value(&old[..retained]).unwrap(),
        serde_json::to_value(&transcript.words[..retained]).unwrap()
    );
    retained
}

#[test]
fn test_publication_stitch_deltas_match_every_full_hypothesis() {
    for batch in [1, 3] {
        let snapshot = TranscriptSnapshot::default();
        let publish = sink(&snapshot);
        let ctl = DecodeControls {
            on_partial: Some(&publish),
            ..Default::default()
        };
        let source = MappedWindows {
            regions: vec![(0, 160_000_000)],
        };
        let mut transcript = WindowTranscript::default();
        for wave in 0..12 {
            let mut retained = transcript.words.len();
            for offset in 0..batch {
                retained = retained.min(stitch(&mut transcript, wave * batch + offset, ctl));
            }
            transcript.publish(&source, ctl, retained).unwrap();
            assert_eq!(
                serde_json::to_value(snapshot.get().unwrap().words).unwrap(),
                serde_json::to_value(&transcript.words).unwrap()
            );
        }
    }
}
