//! Container-only fixture rewrites; encoded Opus packets never change.
use anyhow::{Context, Result, ensure};

const EBML: &[u8] = &[0x1a, 0x45, 0xdf, 0xa3];
const SEGMENT: &[u8] = &[0x18, 0x53, 0x80, 0x67];
const CLUSTER: &[u8] = &[0x1f, 0x43, 0xb6, 0x75];
const OPUS_HEAD: &[u8] = b"OpusHead";

fn vint_width(byte: u8, maximum: usize) -> Result<usize> {
    let width = byte.leading_zeros() as usize + 1;
    ensure!(width <= maximum, "invalid EBML variable-length integer");
    Ok(width)
}

fn read_id(data: &[u8], offset: usize) -> Result<(&[u8], usize)> {
    let width = vint_width(*data.get(offset).context("missing EBML ID")?, 4)?;
    let end = offset
        .checked_add(width)
        .context("EBML ID offset overflow")?;
    Ok((data.get(offset..end).context("truncated EBML ID")?, end))
}

fn read_size(data: &[u8], offset: usize) -> Result<(Option<usize>, usize)> {
    let first = *data.get(offset).context("missing EBML size")?;
    let width = vint_width(first, 8)?;
    let end = offset
        .checked_add(width)
        .context("EBML size offset overflow")?;
    let bytes = data.get(offset..end).context("truncated EBML size")?;
    let mut value = u64::from(first & (0xffu8 >> width.min(7)));
    if width == 8 {
        value = 0;
    }
    for &byte in &bytes[1..] {
        value = (value << 8) | u64::from(byte);
    }
    let unknown = value == (1u64 << (7 * width)) - 1;
    let size = if unknown {
        None
    } else {
        Some(usize::try_from(value)?)
    };
    Ok((size, end))
}

fn element_end(data: &[u8], start: usize, size: usize) -> Result<usize> {
    let end = start
        .checked_add(size)
        .context("EBML element size overflow")?;
    ensure!(end <= data.len(), "truncated EBML element");
    Ok(end)
}

fn segment_start(data: &[u8]) -> Result<usize> {
    let (id, next) = read_id(data, 0)?;
    ensure!(id == EBML, "expected EBML header");
    let (size, header) = read_size(data, next)?;
    let end = element_end(data, header, size.context("unknown-size EBML header")?)?;
    let (id, next) = read_id(data, end)?;
    let (size, start) = read_size(data, next)?;
    ensure!(
        id == SEGMENT && size.is_none(),
        "expected an unknown-size Segment from -live 1"
    );
    Ok(start)
}

/// Replace known-size immediate Cluster lengths by one-byte unknown sizes.
pub fn rewrite_live_clusters(data: &[u8]) -> Result<(Vec<u8>, usize)> {
    let mut offset = segment_start(data)?;
    let mut result = data[..offset].to_vec();
    let mut count = 0;
    while offset < data.len() {
        let (id, next) = read_id(data, offset)?;
        let (size, start) = read_size(data, next)?;
        let end = match size {
            Some(size) => element_end(data, start, size)?,
            None => data.len(),
        };
        if id == CLUSTER && size.is_some() {
            result.extend_from_slice(id);
            result.push(0xff);
            result.extend_from_slice(&data[start..end]);
            count += 1;
        } else {
            result.extend_from_slice(&data[offset..end]);
        }
        offset = end;
    }
    Ok((result, count))
}

/// Ogg uses a non-reflected CRC with polynomial 0x04C11DB7 and seed zero.
pub fn ogg_crc(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in bytes {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            let top = crc & 0x80000000 != 0;
            crc <<= 1;
            if top {
                crc ^= 0x04c11db7;
            }
        }
    }
    crc
}

#[derive(Clone, Copy)]
struct Page {
    start: usize,
    body: usize,
    end: usize,
}

fn page(data: &[u8], start: usize) -> Result<Page> {
    let header_end = start.checked_add(27).context("Ogg header overflow")?;
    let header = data
        .get(start..header_end)
        .context("truncated Ogg page header")?;
    ensure!(
        &header[..4] == b"OggS" && header[4] == 0,
        "invalid Ogg page header"
    );
    let body = header_end
        .checked_add(usize::from(header[26]))
        .context("Ogg segment table overflow")?;
    let lacing = data
        .get(header_end..body)
        .context("truncated Ogg segment table")?;
    let size: usize = lacing.iter().map(|&byte| usize::from(byte)).sum();
    let end = body.checked_add(size).context("Ogg page overflow")?;
    ensure!(end <= data.len(), "truncated Ogg page body");
    Ok(Page { start, body, end })
}

fn head_page(data: &[u8]) -> Result<Page> {
    let mut offset = 0;
    let mut found = None;
    while offset < data.len() {
        let page = page(data, offset)?;
        let body = &data[page.body..page.end];
        if body.starts_with(OPUS_HEAD) && found.is_none() {
            ensure!(body.len() >= 19, "truncated OpusHead");
            found = Some(page);
        }
        offset = page.end;
    }
    found.context("OpusHead not found")
}

/// Patch only the OpusHead capture-rate field and recompute its Ogg page CRC.
pub fn patch_ogg_input_rate(data: &[u8]) -> Result<Vec<u8>> {
    let page = head_page(data)?;
    let mut result = data.to_vec();
    let crc_offset = page.start + 22;
    let original_crc = u32::from_le_bytes(result[crc_offset..crc_offset + 4].try_into()?);
    result[crc_offset..crc_offset + 4].fill(0);
    ensure!(
        ogg_crc(&result[page.start..page.end]) == original_crc,
        "invalid OpusHead page CRC"
    );
    let rate_offset = page.body + 12;
    result[rate_offset..rate_offset + 4].copy_from_slice(&16000u32.to_le_bytes());
    let crc = ogg_crc(&result[page.start..page.end]);
    result[crc_offset..crc_offset + 4].copy_from_slice(&crc.to_le_bytes());
    Ok(result)
}

/// Replace the unique 48 kHz Matroska SamplingFrequency tag, not packet bytes.
pub fn patch_webm_sampling_frequency(data: &[u8]) -> Result<Vec<u8>> {
    let mut needle = [0u8; 10];
    needle[..2].copy_from_slice(&[0xb5, 0x88]);
    needle[2..].copy_from_slice(&48000.0f64.to_be_bytes());
    let matches: Vec<_> = data
        .windows(needle.len())
        .enumerate()
        .filter_map(|(offset, window)| (window == needle).then_some(offset))
        .collect();
    ensure!(
        matches.len() == 1,
        "expected one 48 kHz SamplingFrequency, found {}",
        matches.len()
    );
    let mut result = data.to_vec();
    let start = matches[0] + 2;
    result[start..start + 8].copy_from_slice(&16000.0f64.to_be_bytes());
    Ok(result)
}
