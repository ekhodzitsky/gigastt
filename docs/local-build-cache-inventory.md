# Local Cargo build-cache inventory

A large Cargo target directory can contain a uniquely retained executable,
benchmark evidence, or a result still used by another worktree. Its location,
age, name, or size alone does not establish ownership or disposability.
The model cache and Cargo's registry, Git and compiler/toolchain directories
have different ownership; this inventory does not manage them.

The Linux-only **read-only** helper `build-cache-inventory` is archived at
[revision 5d06395b](https://github.com/ekhodzitsky/gigastt/tree/5d06395bd8fc4c36301c8351dbe8412bb24d5453/scripts/maintenance/cache-tools).
It examines a bounded, explicitly selected set of local build targets. It has
no deletion, apply, auto-discovery, move, cleanup, build or network mode.
A candidate is only an item for manual review, never a deletion authorization.

## Explicit local evidence

Create a manifest **outside the repository**. Do not commit the populated
manifest, private paths, raw receipts, process observations or the resulting
local report. This is an illustrative schema; substitute actual absolute
normalized paths, a registered worktree revision, and matching SHA-256 values
of existing local evidence files:

```json
{
  "schema": 1,
  "external_roots": ["/path/to/local/build-targets"],
  "targets": [
    {
      "directory": "/path/to/local/build-targets/example",
      "owners": [
        {
          "worktree": "/path/to/registered/worktree",
          "revision": "0000000000000000000000000000000000000000"
        }
      ],
      "phase": "completed",
      "consumer_state": "none_known",
      "ownership_receipt": {
        "path": "/path/to/private/ownership-receipt.json",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
      },
      "proof_receipts": [
        {
          "path": "/path/to/private/qualification-receipt.json",
          "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
        }
      ],
      "restore_receipt": {
        "path": "/path/to/private/reproduction-plan.json",
        "sha256": "0000000000000000000000000000000000000000000000000000000000000000"
      },
      "retained_paths": ["/path/to/private/retained-binary"]
    }
  ]
}
```

Use an empty owner list or `phase: "unknown"` when ownership/completion is not
established; use `phase: "active"` for work still in use. Declare
`consumer_state` as `active`, `unknown`, or `none_known` based on actual
local coordination, not directory age. A missing ownership or restore receipt
is represented by JSON `null`; absent proof receipts by an empty list.
Supply all retained paths, including evidence or artifacts referred to by
other targets; each declared retained path must resolve to an existing
accessible, canonical file or directory. Ownership and restore/qualification receipts should identify
the exact target, revision, build command and dependencies, retained outputs
and reproducible restoration. The helper verifies receipt byte identities;
it cannot authenticate an operator's semantic assertions inside a receipt.

Choose only direct children of explicitly declared, dedicated external
build-target roots, or the exact `target` child of a registered owner
worktree. The checked-out project must identify itself as `gigastt-core`;
Git worktree registrations and their current revisions are inspected, with
locked, missing, prunable or otherwise unusable registrations protected.
The Cargo `CACHEDIR.TAG` signature is necessary but not sufficient.
The helper does not search arbitrary cache trees, model/evidence directories
or other repositories.

## Run the archived inventory

Use Linux with Git, Bash, tar, Rust 1.101 and the locked Cargo dependencies
already cached. Run as the owner of the build directories, without elevated
privileges. You need read access to the live checkout, manifest, receipts
and selected targets. Use a private writable temporary directory outside
the checkout and all inventory roots. If your clone lacks the pinned commit,
obtain its history from the trusted repository before running offline.

Start a fresh Bash session in the live gigastt checkout. Export the historical `scripts`
workspace so Cargo sees its original manifests and lockfile. The archive is
only the source of the helper. Pass the live repository to `--repo` so Git
can inspect its current worktree registrations.

```bash
set -euo pipefail
umask 077
repo=$(git rev-parse --show-toplevel)
revision=5d06395bd8fc4c36301c8351dbe8412bb24d5453
manifest=/path/to/private/inventory.json
archive=$(mktemp -d "${TMPDIR:-/tmp}/gigastt-inventory.XXXXXXXX")
git -C "$repo" archive "$revision" scripts | tar -x -C "$archive"
cd "$archive"
export CARGO_TARGET_DIR="$PWD/target"
tool=scripts/maintenance/cache-tools/Cargo.toml
cargo test --locked --offline --manifest-path "$tool"
cargo run --quiet --locked --offline --manifest-path "$tool" \
  --bin build-cache-inventory -- --repo "$repo" --manifest "$manifest"
```

The default JSON is a sanitized summary: target ordinals, counts, reason codes
and numerical filesystem measurements, not private paths, receipt hashes or
process arguments. It is still host information and should not be published
without review. In the same session, use explicit local detail only when
preparing a private maintenance decision.

```bash
cargo run --quiet --locked --offline --manifest-path "$tool" \
  --bin build-cache-inventory -- --repo "$repo" --manifest "$manifest" --local-details \
  > /path/to/private/target-inventory.json
```

Exit status zero means a report was produced, even if every entry is ineligible.
Invalid input or an unavailable repository returns status two.

The helper does not create report files; the explicit local redirect above is
owned by the caller. The local report includes declared paths, receipt
references and observed target-root device/inode identities, never receipt file
contents or process command lines/environment variables.

Reports distinguish `candidate_for_manual_review` from `ineligible` with
reason codes. All ambiguity is handled conservatively: multiple owners,
duplicate/aliased/overlapping targets, stale or missing registrations,
unverified evidence, retained references inside targets (including across
target records), symlinks, mount boundaries, nested repository markers or special files, externally linked inodes,
noncanonical paths, active consumers, and incomplete scans prevent a candidate
label. An unrelated target is not traversed.

Allocated bytes are **observed unique inode blocks** (`st_blocks × 512`),
including directory blocks, deduplicated within a target. `target_scan_complete:
false` means a partial count, not a total. Filesystem available bytes come from
`statvfs` for the calling user; different targets can share one filesystem.
They must not be summed as reclaimed space. Compression, copy-on-write,
mount changes after the snapshot, external links and retained references
prevent a deletion-size promise.

The process observation is a bounded Linux snapshot of same-user-owned
`/proc` directory cwd, executable and open descriptor links; it never reads
`cmdline` or `environ`. Inode locks are checked using `/proc/locks`. The bounded
`/proc/self/mountinfo` snapshot excludes target-root or nested mountpoints
(including same-device bind mounts and escaped path names); no target
traversal occurs if the mount snapshot is unavailable.
Missing/permission-limited/transient observations, budget exhaustion or
unreadable locks are explicitly uncertain. A positive observation prevents
a candidate. The absence of an observed process or lock is **not an idle
proof**: other users, non-dumpable processes, PID namespaces, memory mappings,
future consumers and external processes are not comprehensively observable. A process with a cwd
in the owner tree is conservatively treated as a possible consumer. This is
not a filesystem-atomic or race-free snapshot.

By default a report permits up to 16 explicit targets, 50,000 total directory
entries, depth 32, 1,024 numeric process IDs and 256 descriptors per process.
The manifest is limited to 256 KiB, each receipt to 16 MiB and total receipt
reads to 64 MiB. Both lock and mountinfo reads are capped at 1 MiB. Git
commands have a 10-second timeout and reject captured output over 1 MiB
(after capture, not a streaming memory bound). The entry, process and
descriptor budgets can be explicitly
increased using `--max-entries`, `--max-processes` and
`--max-fds-per-process`; hard maxima are enforced. An exceeded budget yields
uncertainty, never inferred absence.

## Separate maintenance decision

If actual maintenance is later authorized, preserve privately the exact
manifest bytes and report SHA-256, repository/worktree revision and target
root device/inode; identify the **specific** regenerable subpaths, their
measured sizes and owner; independently recheck their latest identity,
live consumers/locks, shared links and retained-proof/restore references.
Record approval, actual removed scope, preserved receipts/binaries,
before/after allocated and available bytes, and any discrepancy. Do not infer
authorization to remove an entire target from this report. Never remove source,
models, corpora, evidence, toolchain/registry caches, other projects or
unclassified paths. The inventory has no execution mechanism for such a
decision.
