//! Narrow FFI boundary for the qualified tokenizer wrapper symbols.
use crate::{
    digest,
    oracle::{EDGE_IDS, oracle, oracle_ids},
    sha,
};
use anyhow::{Context, Result, ensure};
use libloading::os::unix::{Library as Handle, RTLD_LOCAL, RTLD_NOW};
use serde_json::{Value, json};
use std::{
    fs,
    path::{Path, PathBuf},
};

type Vocab = extern "C" fn() -> u32;
type Length = extern "C" fn(u32) -> i32;
type Byte = extern "C" fn(u32, u32) -> i32;
type Run = extern "C" fn(u32, u32, u32) -> i32;

pub struct Library {
    pub path: PathBuf,
    pub address: u64,
    vocab: Vocab,
    output_len: Length,
    output_byte: Byte,
    run: Run,
    edge_len: Length,
    edge_byte: Byte,
    _handle: Handle,
}

fn mapped_file(address: usize) -> Result<PathBuf> {
    let maps = fs::read_to_string("/proc/self/maps")?;
    for row in maps.lines() {
        let mut rest = row;
        let mut fields = Vec::with_capacity(5);
        for _ in 0..5 {
            rest = rest.trim_start();
            let Some((field, remaining)) = rest.split_once(char::is_whitespace) else {
                break;
            };
            fields.push(field);
            rest = remaining;
        }
        if fields.len() != 5 {
            continue;
        }
        let Some((start, stop)) = fields[0].split_once('-') else {
            continue;
        };
        let start = usize::from_str_radix(start, 16)?;
        let stop = usize::from_str_radix(stop, 16)?;
        let file = rest.trim();
        if start <= address && address < stop && fields[1].contains('x') && !file.is_empty() {
            return Ok(Path::new(file).canonicalize()?);
        }
    }
    anyhow::bail!("function address not in an executable file mapping")
}

fn bind<T: Copy>(handle: &Handle, path: &Path, name: &str) -> Result<(T, u64)> {
    // SAFETY: callers bind only fixed extern-C signatures exported by the
    // hash-checked tokenizer wrapper. The owning Library keeps its handle alive.
    let symbol = unsafe { handle.get::<T>(name.as_bytes())? };
    let address = symbol.clone().into_raw() as usize;
    ensure!(
        address != 0 && mapped_file(address)? == path,
        "symbol from wrong dynamic module"
    );
    Ok((*symbol, address as u64))
}

impl Library {
    pub fn open(path: &Path, expected_hash: &str) -> Result<Self> {
        let path = path.canonicalize()?;
        ensure!(sha(&path)? == expected_hash, "library identity changed");
        // SAFETY: the candidate/base bytes are verified against the exact
        // qualified build receipt before loading; RTLD_LOCAL isolates symbols.
        let handle = unsafe { Handle::open(Some(&path), RTLD_NOW | RTLD_LOCAL)? };
        let (vocab, _) = bind::<Vocab>(&handle, &path, "crossover_vocab")?;
        let (output_len, _) = bind::<Length>(&handle, &path, "crossover_output_len")?;
        let (output_byte, _) = bind::<Byte>(&handle, &path, "crossover_output_byte")?;
        let (run, address) = bind::<Run>(&handle, &path, "crossover_run")?;
        let (edge_len, _) = bind::<Length>(&handle, &path, "crossover_edge_len")?;
        let (edge_byte, _) = bind::<Byte>(&handle, &path, "crossover_edge_byte")?;
        Ok(Self {
            path,
            address,
            vocab,
            output_len,
            output_byte,
            run,
            edge_len,
            edge_byte,
            _handle: handle,
        })
    }

    pub fn run(&self, length: u32, batches: u32, extra: u32) -> i32 {
        (self.run)(length, batches, extra)
    }

    pub fn verify(&self) -> Result<Value> {
        ensure!((self.vocab)() == 37, "unexpected synthetic vocabulary");
        let mut outputs = json!({});
        for length in crate::paired::LENGTHS {
            let expected = oracle(length);
            outputs[length.to_string()] =
                verify_output(length, &expected, self.output_len, self.output_byte)?;
            for extra in [0, 4, 12, 32] {
                ensure!(
                    self.run(length, 96, extra)
                        == (96u32 + 96u32.checked_div(extra).unwrap_or(0)) as i32,
                    "wrong exact decode call count"
                );
            }
        }
        for (case, ids) in EDGE_IDS.into_iter().enumerate() {
            outputs[format!("edge-{case}")] =
                verify_output(case as u32, &oracle_ids(ids), self.edge_len, self.edge_byte)?;
        }
        ensure!(
            [
                self.run(0, 4, 0),
                self.run(64, 0, 0),
                self.run(64, 4097, 0),
                self.run(64, 4, 3),
                (self.output_len)(0),
                (self.edge_len)(EDGE_IDS.len() as u32)
            ] == [-1; 6],
            "invalid-work rejection failed"
        );
        Ok(outputs)
    }
}

fn verify_output(case: u32, expected: &[u8], length: Length, byte: Byte) -> Result<Value> {
    ensure!(
        length(case) == expected.len() as i32,
        "wrong decode output length"
    );
    let mut got = Vec::with_capacity(expected.len());
    for index in 0..expected.len() {
        got.push(u8::try_from(byte(case, index as u32)).context("invalid decode output byte")?);
    }
    ensure!(
        got == expected && byte(case, got.len() as u32) == -1,
        "wrong decode output"
    );
    Ok(json!({"bytes":got.len(),"sha256":digest(&got)}))
}
