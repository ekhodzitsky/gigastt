//! Native and historical release marker coverage.
use super::*;

#[test]
fn test_native_marker_enables_later_v4_release() {
    let fixture = Fixture::new();
    fixture.write(
        "scripts/models/model-pack-tools/src/bin/release-v4-models.rs",
        "fn main() {}",
    );
    fixture.write("crates/gigastt/Cargo.toml", "[features]\nv4-mkl=[]\n");
    fixture.write_version("2.24.1", None);
    fixture.git(&["tag", "v2.24.1"]);
    assert_success(&fixture.release("v2.24.1", false));
    assert_eq!(fixture.outputs()["v4_enabled"], "true");
    assert_eq!(fixture.outputs()["combined_v4"], "false");
}
