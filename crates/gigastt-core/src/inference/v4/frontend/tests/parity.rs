//! Differential checks for the opt-in native frontend test.
use super::*;
use crate::inference::v4::tests::{digest, fixture_path, number, verified, verified_json};
use serde_json::{Value, json};
use std::{fs, io::Write};

fn floats(case: &Value, key: &str) -> Vec<f32> {
    let path = Path::new(case[format!("{key}_path")].as_str().unwrap());
    let raw = verified(path, case[format!("{key}_sha256")].as_str().unwrap());
    let (chunks, remainder) = raw.as_chunks::<4>();
    assert!(remainder.is_empty());
    chunks.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bits(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn stages(features: &V4Features) -> [(&'static str, &[f32]); 5] {
    let trace = &features.trace;
    [
        ("windowed", &trace.windowed),
        ("spectrum", &trace.spectrum),
        ("power", &trace.power),
        ("mel", &trace.mel),
        ("log", &features.values),
    ]
}

fn save(dir: &Path, features: &V4Features) {
    fs::create_dir(dir).unwrap();
    for (name, data) in stages(features) {
        let file = dir.join(format!("{name}.f32le"));
        let mut file = fs::File::create_new(file).unwrap();
        file.write_all(&bits(data)).unwrap();
    }
}

fn matches_asset(data: &[f32], path: &str, protocol: &Value) -> bool {
    let hash = protocol["assets"][path].as_str().unwrap();
    bits(data) == verified(Path::new(path), hash)
}

fn archived(id: &str, actual: &V4Features, protocol: &Value) -> Option<bool> {
    let control = protocol["archived_spectra"].get(id)?;
    let mut equal = true;
    // Verify every asset even after an earlier mismatch.
    for (name, data) in stages(actual).into_iter().skip(1) {
        equal &= matches_asset(data, control[name].as_str().unwrap(), protocol);
    }
    Some(equal)
}

fn compare(actual: &V4Features, case: &Value) -> (Value, bool) {
    let grid = actual.grid;
    let reference = floats(case, "features");
    let geometry = actual.values.len() == reference.len()
        && grid.mel_frames() == number(&case["mel_frames"])
        && grid.valid_mel_frames() == number(&case["valid_mel_frames"])
        && grid.encoder_frames() == number(&case["physical_encoded_frames_source_formula"])
        && grid.valid_encoder_frames() == number(&case["encoded_frames"])
        && (grid.frame_shift_seconds() - case["frame_shift_seconds"].as_f64().unwrap()).abs()
            <= 1e-9
        && (0..grid.mel_frames()).all(|k| grid.mel_frame_start_sample(k) == Some(k * 160));
    let floor = f32::from_bits(u32::try_from(number(&case["floor_bits"])).unwrap());
    let mut max_abs = 0.0_f64;
    let mut active_max = 0.0_f64;
    let mut active_sum = 0.0_f64;
    let mut active = 0_usize;
    for (&a, &r) in actual.values.iter().zip(&reference) {
        let diff = (f64::from(a) - f64::from(r)).abs();
        max_abs = max_abs.max(diff);
        if (f64::from(r) - f64::from(floor)).abs() > 0.05 {
            active += 1;
            active_max = active_max.max(diff);
            active_sum += diff;
        }
    }
    let active_mean = active_sum / active.max(1) as f64;
    let numeric = geometry
        && active == number(&case["active_bins"])
        && max_abs < 1e-3
        && active_max < 1e-3
        && active_mean < 1e-5;
    let metrics = json!({"id":case["id"],"geometry":geometry,"max_abs":max_abs,"active_max":active_max,"active_mean":active_mean,"active_bins":active});
    (metrics, numeric)
}

fn check_case(frontend: &V4Frontend, case: &Value, protocol: &Value, out: &Path) -> (Value, usize) {
    let id = case["id"].as_str().unwrap();
    let samples = floats(case, "pcm");
    assert_eq!(samples.len(), number(&case["samples"]));
    let actual = frontend.compute_padded(&samples, number(&case["logical_samples"]));
    if case["status"] == "expected_author_error" {
        let row = json!({"id":id,"expected_error":true,"pass":actual.is_err()});
        return (row, 0);
    }
    let actual = actual.unwrap();
    save(&out.join(id), &actual);
    let (mut result, numeric) = compare(&actual, case);
    let spectrum = protocol["standalone_spectra"][id].as_str().unwrap();
    let equal = matches_asset(&actual.trace.spectrum, spectrum, protocol);
    let frames = actual.grid.mel_frames();
    // Verify DFTI left the exact windowed input untouched, including silence and padding.
    let expected: Vec<f32> = (0..frames)
        .flat_map(|f| (0..WINDOW).map(move |i| (f, i)))
        .map(|(f, i)| samples[f * HOP + i] * frontend.window[i])
        .collect();
    let unchanged = bits(&actual.trace.windowed) == bits(&expected);
    let control = archived(id, &actual, protocol);
    result["archived_spectrum_post_bits_equal"] = json!(control);
    result["standalone_spectrum_bits_equal_descriptive"] = json!(equal);
    result["out_of_place_input_unchanged"] = json!(unchanged);
    result["pass"] = json!(numeric && unchanged && control != Some(false));
    (result, frames)
}

fn check_fixtures(frontend: &V4Frontend, root: &Path, out: &Path) {
    let manifest = verified_json(
        &root.join("reference/feature-fixtures.json"),
        "4a6fd78a5a2d89aab8a2dbf3524947e564101a831c67ba7fe8159396bb6021d6",
    );
    let protocol = verified_json(
        &root.join("isolated-mkl-loader-vml-closure/protocol.json"),
        "e27b02134abb75bddf441f927df27e0c8dad9ff0a733e0da7d02307d22818338",
    );
    assert_eq!(
        digest(COEFFICIENTS),
        "15c9da5c673fcfe5f6fa5dbfd28b8e19b658c14f15fd4c7ff656405764a417c0"
    );
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 21);
    let mut results = Vec::new();
    let mut transforms = 0usize;
    let mut controls = 0usize;
    for case in cases {
        let (row, frames) = check_case(frontend, case, &protocol, out);
        transforms += frames;
        controls += usize::from(row["archived_spectrum_post_bits_equal"].is_boolean());
        results.push(row);
    }
    assert_eq!(controls, 3);
    assert_eq!(transforms, 6865);
    let report = serde_json::to_string(&results).unwrap();
    println!("V4_MKL_FRONTEND_PARITY {report}");
    assert!(results.iter().all(|r| r["pass"] == true));
}

fn check_reuse(frontend: &V4Frontend, pack: &QualifiedV4Pack, runtime_dir: &Path) {
    let second = V4Frontend::from_pack(pack, runtime_dir).unwrap();
    assert!(matches!((&frontend.runtime, &second.runtime),
        (Fourier::Mkl(a), Fourier::Mkl(b)) if std::ptr::eq(*a, *b)));
    let alternate = fixture_path(
        "GIGASTT_V4_MKL_ALTERNATE_RUNTIME_DIR",
        "distinct verified runtime directory",
    );
    let error = V4Frontend::from_pack(pack, &alternate)
        .err()
        .expect("alternate runtime must fail");
    assert!(format!("{error:#}").contains("different MKL runtime"));
    // Two one-frame silence calls share the runtime mutex across threads,
    // separate from the 18 oracle batches.
    let (a, b) = std::thread::scope(|s| {
        let a = s.spawn(|| frontend.compute(&[0.0; 320]).unwrap().values);
        let b = s.spawn(|| second.compute(&[0.0; 320]).unwrap().values);
        (a.join().unwrap(), b.join().unwrap())
    });
    assert_eq!(a, b);
    assert!(a.iter().all(|&x| x == 1e-9_f32.ln()));
    println!("V4_MKL_REUSE_AND_TWO_CONCURRENT_SILENCE_CALLS PASS");
}

pub(super) fn run() {
    let root = fixture_path("GIGASTT_V4_REFERENCE_DIR", "local oracle root");
    let output = fixture_path("GIGASTT_V4_MKL_OUTPUT_DIR", "new private output directory");
    fs::create_dir(&output).unwrap();
    let pack_dir = fixture_path("GIGASTT_QUALIFIED_V4_PACK_DIR", "local verified pack");
    let runtime_dir = fixture_path("GIGASTT_V4_MKL_RUNTIME_DIR", "exact local MKL runtime");
    let path = fixture_path("GIGASTT_V4_MKL_FAKE_LIB", "local same-symbol test control");
    assert_eq!(
        digest(&fs::read(&path).unwrap()),
        "6395c0220d8da9e9b7772331d528f851e8140e1665fe42c32e7553ab61f737bc"
    );
    let fake = mkl::FakeSymbolControl::open(&path);
    fake.check(1);
    let pack = QualifiedV4Pack::load(&pack_dir).unwrap();
    let frontend = V4Frontend::from_pack(&pack, &runtime_dir).unwrap();
    check_fixtures(&frontend, &root, &output);
    check_reuse(&frontend, &pack, &runtime_dir);
    fake.check(2);
    println!("V4_MKL_BASE_FAKE_UNCHANGED PASS");
}
