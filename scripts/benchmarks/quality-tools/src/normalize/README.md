# Frozen normalization tables

The tables were extracted from the accepted Python benchmark scorer in
`benchmark/harness/common.py`. Numeric words, exclusions, ordinal suffixes and
anglicisms must not change to improve a WER result. Unicode ranges reproduce
Python 3.14 character predicates
(Unicode 16.0.0). The parity fixture in tests/normalization.json
was captured from the same scorer. The Rust implementation is independent of
Python at runtime.
