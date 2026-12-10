# Python research tools

These scripts stay in Python because they work with Python-native ML engines,
model conversion, datasets or the research analysis that consumes those
frameworks' output. They are not part of the released Rust runtime.

- `corpora/russian/`: Russian and general-purpose corpus acquisition.
- `corpora/multilingual/`: multilingual, conversational and telephony corpora.
- `models/`: conversion, export, training and quantization experiments.
- `evaluations/`: cross-ASR and model measurement runners.
- `analysis/`: scoring, audits and evidence validation.
- `tests/`: research integration regressions.

From the repository root, run tools as modules, for example
`python -m benchmark.research.corpora.russian.prepare_fleurs --help`.
From `benchmark/`, use `python -m research.corpora.russian.prepare_fleurs --help`.
The package adapters preserve the reviewed historical imports.
Dataset/model payloads remain outside the repository; keep only published
manifests, licensed fixtures, and reproducible measurement evidence.
Historical reports retain their original file paths and source hashes.
See [Python scope](../../docs/python-maintenance.md).
