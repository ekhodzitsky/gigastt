//! Generated ADTS frames and fault-injecting readers.
use super::*;

fn bare(bytes: Vec<u8>) -> Vec<u8> {
    let at = if bytes.starts_with(b"ID3") {
        10 + bytes[6..10]
            .iter()
            .fold(0usize, |n, b| (n << 7) | usize::from(*b))
            + if bytes[5] & 0x10 != 0 { 10 } else { 0 }
    } else {
        0
    };
    let bytes = bytes[at..].to_vec();
    assert!(syom::sniff_is_adts(&bytes));
    bytes
}

pub(super) fn fixture(rate: u32, channels: usize, profile: u8) -> Vec<u8> {
    let pcm: Vec<Vec<f32>> = (0..channels)
        .map(|ch| {
            (0..rate * 2 + 13)
                .map(|i| (i as f32 * (0.03 + ch as f32 * 0.01)).sin() * 0.1)
                .collect()
        })
        .collect();
    let options =
        syom::EncodeOptions::adts().with_bitrate_bps(48_000.min(rate * channels as u32 * 4));
    let options = match profile {
        1 => options.with_he(true),
        2 => options.with_he_v2(true).with_bitrate_bps(32_000),
        _ => options,
    };
    let bytes = bare(syom::encode_with(&pcm, rate, &options).unwrap());
    if profile != 0 {
        assert_eq!((bytes[2] >> 2) & 15, 6, "HE core must be 24 kHz");
    }
    bytes
}

pub(super) fn boundaries(bytes: &[u8]) -> Vec<usize> {
    let mut result = vec![0];
    let mut at = 0;
    while at < bytes.len() {
        assert!(syom::sniff_is_adts(&bytes[at..]));
        at += (usize::from(bytes[at + 3] & 3) << 11)
            | (usize::from(bytes[at + 4]) << 3)
            | (usize::from(bytes[at + 5]) >> 5);
        assert!(at <= bytes.len());
        result.push(at);
    }
    result
}

pub(super) struct Chunked {
    bytes: Cursor<Vec<u8>>,
    chunk: usize,
    fail: bool,
    pub(super) interrupt: bool,
    pub(super) dropped: Arc<AtomicBool>,
    pub(super) reads: Arc<AtomicUsize>,
}

impl Chunked {
    pub(super) fn new(bytes: Vec<u8>, chunk: usize, fail: bool) -> Self {
        Self {
            bytes: Cursor::new(bytes),
            chunk,
            fail,
            interrupt: false,
            dropped: Arc::new(AtomicBool::new(false)),
            reads: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Read for Chunked {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if self.interrupt {
            self.interrupt = false;
            return Err(Error::from(ErrorKind::Interrupted));
        }
        if self.fail && self.bytes.position() as usize == self.bytes.get_ref().len() {
            return Err(Error::from(ErrorKind::PermissionDenied));
        }
        let n = out.len().min(self.chunk);
        self.bytes.read(&mut out[..n])
    }
}

impl Drop for Chunked {
    fn drop(&mut self) {
        self.dropped.store(true, Ordering::Relaxed);
    }
}

pub(super) fn header_size(header: &mut [u8], len: usize) {
    header[3] = (header[3] & !3) | ((len >> 11) as u8 & 3);
    header[4] = (len >> 3) as u8;
    header[5] = (header[5] & 31) | (((len & 7) as u8) << 5);
}

pub(super) fn crc_frame(raw: &[u8]) -> Vec<u8> {
    let end = boundaries(raw)[1];
    let payload = &raw[7..end];
    assert_eq!(payload[0] >> 5, 0);
    assert!(payload.len() * 8 >= 195);
    let mut header = raw[..7].to_vec();
    header[1] &= !1;
    header_size(&mut header, end + 2);
    // This authored mono encoder fixture starts with an SCE exceeding 192 body bits.
    // ADTS protects the 56 header bits and 192 SCE body bits after the 3-bit element ID.
    let bits = (0..56)
        .map(|i| (header[i / 8] >> (7 - i % 8)) & 1)
        .chain((3..195).map(|i| (payload[i / 8] >> (7 - i % 8)) & 1));
    let mut crc = 0xffffu16;
    for bit in bits {
        let feedback = (crc >> 15) ^ u16::from(bit);
        crc <<= 1;
        if feedback != 0 {
            crc ^= 0x8005;
        }
    }
    header.extend_from_slice(&crc.to_be_bytes());
    header.extend_from_slice(payload);
    header
}

pub(super) fn four_blocks(raw: &[u8]) -> Vec<u8> {
    let mut header = raw[..7].to_vec();
    header[6] = (header[6] & !3) | 3;
    let payload = &raw[7..boundaries(raw)[1]];
    header_size(&mut header, 7 + payload.len() * 4);
    for _ in 0..4 {
        header.extend_from_slice(payload);
    }
    header
}
