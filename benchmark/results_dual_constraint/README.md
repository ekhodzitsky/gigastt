# Dual-constraint freeze / post / stretch results

Product path: **lean INT8 ORT** (no permanent F32 pack).

| File | Role |
|------|------|
| `freeze.json` / `post.json` | Dual-constraint competitive on **`rnnt`** (quality default) |
| `stretch_ml_ctc.json` | Stretch RTF **0.015–0.020** on **`ml_ctc`** (speed SKU) |
| `compare_freeze_post.json` | rnnt freeze vs post deltas |

## Replay

Check the recorded freeze and post measurements from the current checkout.

```sh
cargo run --quiet --locked --manifest-path benchmark/gates/Cargo.toml --bin dual-constraint-gate -- \
  --freeze benchmark/results_dual_constraint/freeze.json \
  --post benchmark/results_dual_constraint/post.json
```

## Historical collection protocol

The [collector](https://github.com/ekhodzitsky/gigastt/blob/5d06395bd8fc4c36301c8351dbe8412bb24d5453/benchmark/tools/src/bin/dual-constraint-bench.rs)
belongs to the completed comparison. Run the commands below in a separate
checkout of `5d06395bd8fc4c36301c8351dbe8412bb24d5453` with the binary under
test and its model files available. Keep new outputs separate from the originals.

```sh
# Competitive (rnnt, default quality head)
cargo run --quiet --release --locked --manifest-path benchmark/tools/Cargo.toml --bin dual-constraint-bench -- \
  --binary ./target/release/gigastt --batches 3 \
  --model-variant rnnt --output post.json

# Stretch (ml_ctc speed head — encoder-only, ~1.5× RTF)
cargo run --quiet --release --locked --manifest-path benchmark/tools/Cargo.toml --bin dual-constraint-bench -- \
  --binary ./target/release/gigastt --batches 9 \
  --model-variant ml_ctc --output stretch_ml_ctc.json
```

- **batches:** competitive uses 3; stretch multi-run uses ≥7 for BEST
- **RSS sample:** after short fixtures, before long40
- **Competitive (rnnt):** long40 BEST ≤ **0.030**, dual-constraint vs freeze
- **Stretch (ml_ctc):** long40 BEST in **[0.015, 0.020]**
- **Primary:** BEST is the stretch/competitive scalar; MEAN must not regress vs freeze on competitive path

## What moved between the freeze and post snapshots

Point-in-time comparison: both snapshots were captured on 2026-08-10 (see
`date_utc` in each JSON); this is a freeze-vs-post delta, not a running tally.

1. Sparse HTK mel filterbank
2. Full-core auto encoder threads (`logical_cpus / pool_slots`)
3. Dual-constraint harness + gate
