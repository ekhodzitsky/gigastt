# Python research tools

These scripts stay in Python because they work with Python-native ML engines,
model conversion, datasets or the research analysis that consumes those
frameworks' output. They are not part of the released Rust runtime.

- `prepare_*`, `extract_*`: corpus acquisition and pinned sample selection.
- `convert_*`, `export_*`, `finetune_*`: model preparation and ML experiments.
- `benchmark_*`, `measure_*`, `ready_asr_*`: cross-ASR evaluations.
- `audit_*`, `compare_*`, `verify_*`, `wer_unicode.py`: research scoring and
  evidence checks coupled to those pipelines.
- `test_*`: research integration regressions.

Run commands from the repository root unless a tool documents otherwise.
Dataset/model payloads remain outside the repository; keep only published
manifests, licensed fixtures, and reproducible measurement evidence.
Historical reports retain their original file paths and source hashes.
See [Python scope](../../docs/python-maintenance.md).
