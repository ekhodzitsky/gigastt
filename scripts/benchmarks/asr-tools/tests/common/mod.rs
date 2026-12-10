//! Shared synthetic paired reports using the exact pinned workload.

use gigastt_asr_tools::{
    CASES, Config, HEADS, SIDES, assets::pinned_audio_hashes, digest, read_json, repository_root,
};
use serde_json::{Map, Value, json};

pub fn config() -> Config {
    Config::load(&repository_root().unwrap()).unwrap()
}

#[allow(dead_code)]
pub fn report(config: &Config) -> Value {
    let cases: Map<String, Value> = CASES
        .iter()
        .map(|name| {
            let workload = &config.assets["workload"][name];
            (
                (*name).to_owned(),
                json!({"seconds":0.2,"iterations":workload["iterations"],
            "duration":workload["duration"],"text":"привет мир"}),
            )
        })
        .collect();
    let sample = json!({"cpu_affinity":"0-1","load_seconds":1.0,"first_seconds":0.4,"rss_kib":400000,
        "peak_rss_kib":500000,"first_text":"привет мир","provider":"cpu","pool_size":1,"threads":2,"cases":cases});
    let heads: Map<String, Value> = HEADS
        .iter()
        .map(|head| {
            (
                (*head).to_owned(),
                json!({"base":vec![sample.clone();7],"candidate":vec![sample.clone();7]}),
            )
        })
        .collect();
    json!({"cpu_affinity":[0,1],"inputs_verified":true,"audio_sha256":pinned_audio_hashes(config).unwrap(),
        "harness_sha256":"e".repeat(64),"protocol":1,"assets":config.assets,
        "revisions":{"base":"a".repeat(40),"candidate":"b".repeat(40)},
        "binary_sha256":{"base":"c".repeat(64),"candidate":"d".repeat(64)},"heads":heads})
}

#[allow(dead_code)]
pub fn reviewed_report(config: &Config) -> Value {
    let mut result = report(config);
    let reviews = read_json(&config.review_file).unwrap();
    let review = &reviews["reviews"][0];
    result["protocol"] = json!(2);
    result["reviewed_text_sha256"] = json!(digest(&config.review_file).unwrap());
    result["revisions"]["base"] = review["base_revision"].clone();
    let head = review["head"].as_str().unwrap();
    let case = review["case"].as_str().unwrap();
    for side in SIDES {
        for sample in result["heads"][head][side].as_array_mut().unwrap() {
            sample["cases"][case]["text"] = review[format!("{side}_text")].clone();
        }
    }
    result
}
