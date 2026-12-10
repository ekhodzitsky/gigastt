from harness import measure_short_notes


def test_archived_encoded_files_use_codec_directories():
    records = [
        "benchmark/short_notes/encoded/golos_00.telegram.ogg",
        "benchmark/short_notes/encoded/golos_00.browser.webm",
    ]
    for path in records:
        resolved = measure_short_notes.archived_file({"path": path})
        assert resolved.is_file()
        assert resolved.parent.name in {"telegram", "browser"}
