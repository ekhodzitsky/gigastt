# Verifying gigastt releases

Published releases provide checksums and build provenance. Detached minisign
signatures are also provided when signing is configured. Verify the assets
actually attached to the chosen release; a Git tag alone does not publish them.

## 1. SHA-256 checksums (every release)

`SHA256SUMS.txt` lists the expected digest for every `*.tar.gz` and
`*.deb`. This protects against corruption in flight but **not** against a
compromised GitHub release (an attacker with release access could publish
matching checksums alongside tampered binaries).

```sh
gh release download v2.22.0 -R ekhodzitsky/gigastt \
    -p 'gigastt-*.tar.gz' -p 'SHA256SUMS.txt'
# SHA256SUMS.txt also lists the .deb packages — filter to what you downloaded
# (on GNU coreutils, `sha256sum -c --ignore-missing SHA256SUMS.txt` works too)
grep '\.tar\.gz$' SHA256SUMS.txt | shasum -a 256 -c -
```

## 2. minisign signatures

When the maintainer's minisign key is loaded in CI, every tarball and `.deb`
package + `SHA256SUMS.txt` + SBOM gets a detached `.minisig` signature. This
protects against a compromised release (the attacker would also need
the minisign private key).

For older legacy-only releases, signing is optional when the CI secret is absent. Unsigned legacy releases still require
all binary, checksum and SBOM asset categories. When signing is enabled, upload
also requires a signature for every tarball, Debian package, checksum manifest
and SBOM; an incomplete signature set stops publication.

Public key (save as `gigastt.pub`; the two-line `untrusted comment:`
header is part of the file format — keep it verbatim):

```
untrusted comment: minisign public key C1A4D4B7428907DA
RWTaB4lCt9SkwerVa5kINWK8Jh/I96jUQDybbvmcpQr0g3lvGnymrXfm
```

Verify with [minisign](https://jedisct1.github.io/minisign/) or
[rsign2](https://github.com/jedisct1/rsign2):

```sh
gh release download v2.22.0 -R ekhodzitsky/gigastt \
    -p '*.tar.gz' -p '*.tar.gz.minisig'
minisign -Vm gigastt-2.22.0-aarch64-apple-darwin.tar.gz -p gigastt.pub
```

### Combined FP32 v4 model and application delivery

A combined release is prepared only for a reviewed application tag that contains both the
exact model catalogue and the sanitized, complete benchmark receipt. The manual Release
workflow requires explicit combined publication authorization. Its existing exact-main-CI
performance and quality checks still apply. Older tagged source follows the legacy
release path. The first application tag for combined v4 delivery (v2.23.0) requires the
exact receipt and complete draft; it cannot silently take the ordinary path.
Subsequent v4-aware application releases retain the optional Linux GNU
capability and packaged model-free check while reusing the previous immutable
model release, without requiring another large model upload or benchmark.
An explicitly requested later combined delivery must have new valid
current-tag catalogue and benchmark receipts.

Before publication, the maintainer stages exactly the RNNT archive and all seven
supplemental volumes plus their four unique indices in a single **draft** release.
A read-only-in-operation validation job verifies asset IDs, sizes and hashes,
installs every bundle one at a time with the checked-in strict installers, and
rechecks the draft. Its token needs Contents write solely because GitHub lists
draft releases only to callers with push access; the job makes GET/download
requests only, disables persisted checkout credentials, and receives no signing
secret. The combined
publication step requires the production minisign secret, signs and verifies every model
archive/index, the catalogue, public benchmark receipt and model checksum manifest under
the public key above. It uploads the exact signed model and complete application assets
to that same draft without replacement, rechecks the exact asset inventory, and only
then publishes. Do not modify or publish the draft from other clients during the workflow;
the hosting service does not offer an atomic multi-asset transaction. A failure leaves
the release unpublished by this workflow; an interrupted partial draft must be inspected
and corrected explicitly before another authorized attempt. There is no unsigned fallback
for combined releases.

The signed v2.23.0 release provides the combined model-side verification
files at these versioned release URLs:

- [V4-MODEL-CATALOGUE.json](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-MODEL-CATALOGUE.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-MODEL-CATALOGUE.json.minisig) (tag-scoped immutable model bundle pins).
- [V4-BENCHMARK-RECEIPT.json](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-BENCHMARK-RECEIPT.json) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-BENCHMARK-RECEIPT.json.minisig) (public aggregate request accounting and exact evidence identities, not raw audio/transcripts or a quality-pass assertion).
- [V4-MODEL-SHA256SUMS.txt](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-MODEL-SHA256SUMS.txt) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/V4-MODEL-SHA256SUMS.txt.minisig) (archive/index, catalogue and benchmark receipt digests).
- [Optional-v4 Linux GNU x86-64 application archive](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz) · [signature](https://github.com/ekhodzitsky/gigastt/releases/download/v2.23.0/gigastt-2.23.0-x86_64-unknown-linux-gnu.tar.gz.minisig).
- Detached minisign signatures for every model archive/index; exact names and
  links are in the [RNNT](v4-rnnt-delivery.md#verify-and-install) and
  [supplemental pack](v4-supplemental-delivery.md#verify-and-install-including-offline)
  guides.

These assets are available in the signed
[v2.23.0 release](https://github.com/ekhodzitsky/gigastt/releases/tag/v2.23.0).
Download the desired archives, indices and detached signatures from that release. Obtain the already trusted key above
(or its [identical checked-in file](../models/gigastt-release-minisign.pub))
independently of the downloaded assets. In the download directory, with the
signature files alongside their payloads, verify the model metadata first:

```sh
minisign -Vm V4-MODEL-CATALOGUE.json -p gigastt.pub
minisign -Vm V4-BENCHMARK-RECEIPT.json -p gigastt.pub
minisign -Vm V4-MODEL-SHA256SUMS.txt -p gigastt.pub
```

Verify each chosen archive/index and its detached signature separately,
compare its SHA-256 to the signed model checksum manifest, and then run the
strict installer with the matching trusted digest. Verify the application
archive and its signature against the existing signed application checksum
manifest, which is separate from the model checksum manifest.

Verify the chosen release's model checksum manifest and each downloaded asset against
the already trusted public key, then follow the
[explicit FP32 sideload instructions](v4-supplemental-delivery.md). Model payload
signatures bind the prebuilt qualified artifacts; the SLSA build attestation below
continues to describe binaries built by the application release workflow, not an
unperformed model export.

The Linux x86-64 GNU CPU application binary contains the optional v4 capability
and its frontend coefficient MIT notice. It still defaults to the legacy v3 INT8
RNNT profile. No MKL libraries or new model weights are embedded in the application
binary, offline legacy installer or Debian binary package; the qualified external
runtime remains a separate explicit sideload. Other target binaries, embedding
tarballs and containers do not acquire the v4 capability. The combined release waits
for application and model publication before existing container publication starts.
For older legacy releases, registry delivery remains independent of application
success; its job starts after the application job is terminal. Containers retain
their existing legacy/default behavior and do not bundle MKL.

## 3. SLSA build provenance

Every artefact carries an in-toto attestation signed by Sigstore via
GitHub's `attest-build-provenance` action. This proves the binary was
built by the `release.yml` workflow on a specific commit in
`ekhodzitsky/gigastt` — no special public key required.

```sh
gh attestation verify gigastt-2.22.0-aarch64-apple-darwin.tar.gz \
    --repo ekhodzitsky/gigastt
```

## What to use when

| Threat | SHA256 | minisign | SLSA provenance |
|---|---|---|---|
| Mirror / in-flight tampering | ✅ | ✅ | ✅ |
| Compromised GitHub release | ❌ | ✅ | ⚠ only if attacker doesn't also control CI |
| Compromised maintainer CI token | ❌ | Depends on signing-key access | ❌ |
| Bit-for-bit reproducible rebuild proof | ❌ | ❌ | ❌ |

An attestation establishes recorded build provenance, not a bit-for-bit
reproducible build or a code audit; see [GitHub's attestation documentation](https://docs.github.com/en/actions/concepts/security/artifact-attestations).
Signature and provenance checks have different trust assumptions. If both signing
credentials and the build workflow are accessible from one compromised CI
environment, they are not independent protections.

## Release source selection

A manual Release dispatch first resolves an existing
`vMAJOR.MINOR.PATCH` tag, optionally with a SemVer prerelease suffix such as
`-rc.1`. Build metadata (`+suffix`) is rejected because it cannot be used in a
Docker tag. The tag version must match the workspace and every workspace
package's effective version. Missing tags and mismatches stop all publishing
jobs.
GitHub Releases for tags with a prerelease suffix are marked as prereleases.

The release workflow requires a tag that provides the `production` feature.
The CycloneDX SBOM covers Rust packages compiled for the Linux x86-64 CLI
and its Debian package, including build dependencies. Other targets, FFI
libraries and container system packages have different dependency sets.

Every binary build, SBOM and container context uses the same resolved commit,
even when manual dispatch selects a different workflow ref. Container revision
labels identify that commit. The SLSA predicate records both the invoking
workflow's ref/commit and the resolved release tag/commit, so the workflow
revision is not mistaken for the artifact source. The existing attestation
[action supports custom predicates](https://github.com/actions/attest-build-provenance/blob/v4/action.yml).

Maintainers must select a reviewed revision with successful full main CI before
dispatching. The workflow validates the tag/source version and separately enforces
the exact-source performance/quality prerequisite. It is not a dry run: successful
Release jobs publish GitHub assets and GHCR images. A tag push does not launch it.
Local resolver regressions use temporary Git repositories and never publish.
Do not dispatch historical tags as part of history maintenance or replace
previously signed release assets.
