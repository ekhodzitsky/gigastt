use super::*;
use std::io::{Cursor, Error, ErrorKind};

#[test]
fn test_aac_transport_classification_preserves_bare_id3_m4a_and_rewind() {
    let pcm = vec![0.0; 4096];
    let tagged = syom::encode(&[&pcm], 48_000).unwrap();
    let raw = &tagged[id3v2_payload_at(&tagged).unwrap_or(0)..];
    let m4a = syom::encode_with(&[&pcm], 48_000, &syom::EncodeOptions::m4a()).unwrap();
    for (bytes, expected) in [
        (raw, Some(Transport::BareAdts)),
        (&m4a, Some(Transport::SeekableM4a)),
        (&b"garbage"[..], None),
    ] {
        assert_eq!(classify_slice(bytes), expected);
        let mut cursor = Cursor::new(bytes);
        assert_eq!(classify_file(&mut cursor).unwrap(), expected);
        assert_eq!(cursor.position(), 0);
        if expected.is_some() {
            let mut wrapped = vec![b'I', b'D', b'3', 4, 0, 0, 0, 0, 2, 44];
            wrapped.resize(310, 0);
            wrapped.extend_from_slice(bytes);
            assert_eq!(classify_slice(&wrapped), Some(Transport::Streaming));
            let mut cursor = Cursor::new(wrapped);
            assert_eq!(
                classify_file(&mut cursor).unwrap(),
                Some(Transport::Streaming)
            );
            assert_eq!(cursor.position(), 0);
        }
    }
}

#[test]
fn test_aac_transport_classification_keeps_isobmff_priority_for_ambiguous_prefix() {
    let bytes = [
        0xff, 0xf1, 0x4c, 0, b'f', b't', b'y', b'p', b'M', b'4', b'A', b' ',
    ];
    assert!(syom::sniff_is_adts(&bytes));
    assert!(syom::sniff_is_isobmff(&bytes));
    assert_eq!(classify_slice(&bytes), Some(Transport::SeekableM4a));
    assert_eq!(
        classify_file(&mut Cursor::new(bytes)).unwrap(),
        Some(Transport::SeekableM4a)
    );
}

struct Failing {
    cursor: Cursor<Vec<u8>>,
    fail_read: bool,
    fail_seek: usize,
    seeks: usize,
}
impl Read for Failing {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        if self.fail_read {
            return Err(Error::from(ErrorKind::PermissionDenied));
        }
        self.cursor.read(bytes)
    }
}
impl Seek for Failing {
    fn seek(&mut self, at: SeekFrom) -> std::io::Result<u64> {
        self.seeks += 1;
        if self.seeks == self.fail_seek {
            return Err(Error::from(ErrorKind::PermissionDenied));
        }
        self.cursor.seek(at)
    }
}
#[test]
fn test_aac_transport_classification_propagates_initial_read_seek_rewind_errors() {
    for (fail_read, fail_seek) in [(true, 0), (false, 1), (false, 2)] {
        let mut reader = Failing {
            cursor: Cursor::new(b"garbage".to_vec()),
            fail_read,
            fail_seek,
            seeks: 0,
        };
        assert_eq!(
            classify_file(&mut reader).unwrap_err().kind(),
            ErrorKind::PermissionDenied
        );
    }
}
