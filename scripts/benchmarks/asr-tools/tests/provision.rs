//! Exact pinned model provisioning, no model downloads required.

mod common;
use anyhow::Result;
use common::config;
use gigastt_asr_tools::{Config, HEADS, assets, hash_bytes, resolve_path};
use serde_json::json;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

struct Fixture {
    _temp: tempfile::TempDir,
    cache: PathBuf,
    config: Config,
    contents: BTreeMap<(String, String), Vec<u8>>,
}

impl Fixture {
    fn new() -> Self {
        let _temp = tempfile::tempdir().unwrap();
        let cache = _temp.path().join("models with spaces");
        let mut config = config();
        let mut contents = BTreeMap::new();
        for head in HEADS {
            for (name, pin) in config.assets["models"][head].as_object_mut().unwrap() {
                let data = format!("fixture for {head}/{name}").into_bytes();
                *pin = json!(hash_bytes(&data));
                contents.insert((head.to_owned(), name.clone()), data);
            }
        }
        assert_eq!(contents.len(), 8);
        Self {
            _temp,
            cache,
            config,
            contents,
        }
    }

    fn fill(&self, head: Option<&str>) {
        for ((variant, name), data) in &self.contents {
            if head.is_some_and(|head| head != variant) {
                continue;
            }
            let path = self.cache.join(variant).join(name);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            if !path.exists() {
                fs::write(path, data).unwrap();
            }
        }
    }

    fn expected(&self, head: &str) -> Vec<String> {
        let directory = resolve_path(&self.cache).unwrap().join(head);
        [
            "cargo",
            "run",
            "--locked",
            "-p",
            "gigastt",
            "--",
            "download",
            "--model-variant",
            head,
            "--model-dir",
            directory.to_str().unwrap(),
            "--skip-diarization",
        ]
        .iter()
        .map(|arg| (*arg).to_owned())
        .collect()
    }

    fn collect(
        &self,
        path: &Path,
        mut callback: impl FnMut(&[&str]) -> Result<()>,
    ) -> (Vec<Vec<String>>, Result<()>) {
        let mut calls = Vec::new();
        let result = assets::provision_with(&self.config, path, |args| {
            calls.push(args.iter().map(|arg| (*arg).to_owned()).collect());
            callback(args)
        });
        (calls, result)
    }
}

#[test]
fn test_skip_downloader_on_exact_cache_hit() {
    let f = Fixture::new();
    f.fill(None);
    let (calls, result) = f.collect(&f.cache, |_| panic!("unexpected download"));
    assert!(calls.is_empty());
    assert!(result.is_ok());
}

#[test]
fn test_cold_and_partial_cache_use_existing_downloader() {
    for cached in [None, Some("rnnt")] {
        let f = Fixture::new();
        if cached.is_some() {
            f.fill(cached);
        }
        let (calls, result) = f.collect(&f.cache, |args| {
            f.fill(Some(args[8]));
            Ok(())
        });
        assert!(result.is_ok());
        assert_eq!(calls, HEADS.map(|head| f.expected(head)));
        for ((head, name), data) in &f.contents {
            assert_eq!(&fs::read(f.cache.join(head).join(name)).unwrap(), data);
        }
    }
}

#[test]
fn test_every_corrupt_member_rejected_after_downloader_skips() {
    let f = Fixture::new();
    f.fill(None);
    for ((head, name), data) in &f.contents {
        let path = f.cache.join(head).join(name);
        fs::write(&path, b"corrupt").unwrap();
        let (calls, result) = f.collect(&f.cache, |args| {
            f.fill(Some(args[8]));
            Ok(())
        });
        assert_eq!(calls, HEADS.map(|head| f.expected(head)));
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains(&format!("unpinned model: {head}/{name}"))
        );
        assert_eq!(fs::read(&path).unwrap(), b"corrupt");
        fs::write(&path, data).unwrap();
    }
}

#[test]
fn test_success_without_files_fails() {
    let f = Fixture::new();
    let (calls, result) = f.collect(&f.cache, |_| Ok(()));
    assert_eq!(calls, HEADS.map(|head| f.expected(head)));
    assert!(result.unwrap_err().to_string().contains("missing model"));
}

#[test]
fn test_downloader_failure_stops() {
    let f = Fixture::new();
    let (calls, result) = f.collect(&f.cache, |_| anyhow::bail!("download failed 17"));
    assert_eq!(calls, [f.expected("rnnt")]);
    assert!(result.unwrap_err().to_string().contains("17"));
}

#[cfg(unix)]
#[test]
fn test_relative_cache_reaches_downloader_as_absolute() {
    let f = Fixture::new();
    let absolute = std::path::absolute(&f.cache).unwrap();
    let relative = (0..std::env::current_dir().unwrap().components().count())
        .fold(PathBuf::new(), |path, _| path.join(".."))
        .join(absolute.strip_prefix("/").unwrap());
    let (calls, result) = f.collect(&relative, |args| {
        f.fill(Some(args[8]));
        Ok(())
    });
    assert!(result.is_ok());
    assert_eq!(calls, HEADS.map(|head| f.expected(head)));
}

#[test]
fn test_present_and_dangling_manifest_retain_legacy_validation() {
    let f = Fixture::new();
    f.fill(None);
    let manifest = f.cache.join("e2e_rnnt/manifest.toml");
    for dangling in [false, true] {
        if dangling {
            #[cfg(unix)]
            std::os::unix::fs::symlink("missing.toml", &manifest).unwrap();
            #[cfg(not(unix))]
            continue;
        } else {
            fs::write(&manifest, "schema_version = 1\n").unwrap();
        }
        let (calls, result) = f.collect(&f.cache, |args| {
            if args[8] == "e2e_rnnt" {
                anyhow::bail!("download failed 17");
            }
            Ok(())
        });
        assert_eq!(calls, HEADS.map(|head| f.expected(head)));
        assert!(result.is_err());
        fs::remove_file(&manifest).unwrap();
    }
}

#[test]
fn test_model_mismatch_precedes_audio_and_missing_config_fails() {
    let f = Fixture::new();
    let source = f.cache.join("rnnt");
    fs::create_dir_all(&source).unwrap();
    let name = f.config.assets["models"]["rnnt"]
        .as_object()
        .unwrap()
        .keys()
        .next()
        .unwrap();
    fs::write(source.join(name), b"corrupt").unwrap();
    let models = f._temp.path().join("staged");
    let audio = f._temp.path().join("audio");
    fs::create_dir(&models).unwrap();
    assert!(
        assets::prepare_assets(&f.config, &models, &audio, Some(&f.cache))
            .unwrap_err()
            .to_string()
            .contains("unpinned model")
    );
    assert!(!audio.exists());
    assert!(
        assets::prepare_assets(&f.config, &models, &audio, None)
            .unwrap_err()
            .to_string()
            .contains("GIGASTT_ASR_MODELS")
    );
}

#[test]
fn test_actual_pinned_pcm_workload_matches_python_wave_hash() {
    let config = config();
    let temp = tempfile::tempdir().unwrap();
    let audio = temp.path().join("audio");
    assets::prepare_audio(&config, &audio).unwrap();
    let computed = assets::audio_hashes(&audio).unwrap();
    assert_eq!(computed, assets::pinned_audio_hashes(&config).unwrap());
    assert_eq!(
        computed["long.wav"],
        "ff3ba8e50ac9dbb897bb851be4469bc123976600950d8ea298fe1c7bdfcbb256"
    );
}
