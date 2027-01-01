#[test]
#[ignore = "requires pinned WeSpeaker model; run with --release --ignored --exact"]
#[allow(clippy::assertions_on_constants, reason = "Release-only probe")]
fn test_speaker_quality_and_latency_against_cpu_oracle() {
    assert!(!cfg!(debug_assertions), "latency guard requires --release");
    for name in ["POLYVOICE_SESSION_POOL_SIZE", "POLYVOICE_INTRA_THREADS"] {
        assert!(
            std::env::var_os(name).is_none(),
            "unset {name} for the reference CPU budget"
        );
    }
    let reference_threads = std::thread::available_parallelism()
        .map(|n| (n.get() / SPEAKER_POOL_SIZE).max(1))
        .unwrap_or(1);
    let model = pinned_model();
    let started = Instant::now();
    let encoder = Arc::new(load_speaker_encoder(&model, SPEAKER_POOL_SIZE).unwrap());
    let load_seconds = started.elapsed().as_secs_f64();
    let oracle = CpuOracle::new(&model, reference_threads);
    let clips = golos_clips();
    assert_frozen_embeddings(encoder.as_ref(), &clips);
    assert_embeddings(encoder.as_ref(), &oracle, &clips);
    // Compare whole offline turns and streaming labels, not just vector shape.
    let samples: Vec<_> = clips
        .iter()
        .flat_map(|c| c.iter().copied().chain(vec![0.0; 8000]))
        .collect();
    let reference = reference_turns(&samples, &oracle);
    let actual = run_offline(&encoder, &samples).unwrap();
    assert_turns(&reference, &actual);
    let mut actual_stream = open_streaming(&encoder).unwrap();
    let mut reference_stream = reference_stream(oracle);
    assert_streaming(&samples, &mut actual_stream, &mut reference_stream);
    // A second oracle avoids borrowing it back out of StreamingPipeline.
    let oracle = CpuOracle::new(&model, reference_threads);
    let times = latency::time_pairs(encoder.as_ref(), &oracle, &clips);
    latency::controls(&model, &oracle, &clips);
    latency::check_latency(times, clips.len(), load_seconds, reference_threads);
}

#[cfg(target_os = "linux")]
fn resource_backend(backend: &str, model: &Path) -> Box<dyn Embedder> {
    match backend {
        "production" => Box::new(load_speaker_encoder(model, SPEAKER_POOL_SIZE).unwrap()),
        "legacy-tract" => Box::new(latency::legacy_encoder(model)),
        _ => panic!("unknown resource backend"),
    }
}

/// Run each backend in its own process so retained allocations do not bias RSS.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires WeSpeaker; set GIGASTT_SPEAKER_RESOURCE_BACKEND=production or legacy-tract"]
#[allow(clippy::assertions_on_constants, reason = "Release-only probe")]
fn test_speaker_resource_probe() {
    assert!(!cfg!(debug_assertions), "resource probe requires --release");
    let backend = std::env::var("GIGASTT_SPEAKER_RESOURCE_BACKEND").unwrap();
    let model = PathBuf::from(crate::model::default_model_dir()).join("wespeaker_resnet34.onnx");
    let started = Instant::now();
    let encoder = resource_backend(&backend, &model);
    let load_seconds = started.elapsed().as_secs_f64();
    let fixture =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../gigastt/tests/fixtures/golos_00.wav");
    let samples = crate::inference::audio::decode_audio_file(fixture.to_str().unwrap()).unwrap();
    for _ in 0..9 {
        let embedding = encoder.embed(&samples[..48000]).unwrap();
        assert_eq!(embedding.len(), SPEAKER_EMBEDDING_DIM);
        assert!(embedding.iter().all(|v| v.is_finite()));
        std::hint::black_box(embedding);
    }
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let kib = |name: &str| -> u64 {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .unwrap()
            .split_whitespace()
            .next()
            .unwrap()
            .parse()
            .unwrap()
    };
    eprintln!(
        "speaker resources {}",
        serde_json::json!({
            "backend": backend, "load_seconds": load_seconds,
            "rss_kib": kib("VmRSS:"), "peak_rss_kib": kib("VmHWM:"),
            "pool_size": SPEAKER_POOL_SIZE,
        })
    );
}
