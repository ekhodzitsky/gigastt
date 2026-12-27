#!/usr/bin/env python3
"""Download OpenSTT public_youtube700_val validation set and prepare a manifest.

Dataset provenance:
  - Name: OpenSTT (Russian Open Speech To Text)
  - Authors: Alexander Veysov, Anna Slizhikova, Diliara Nurtdinova, Dmitry Voronin
    (snakers4)
  - Repository: https://github.com/snakers4/open_stt
  - Paper: Slizhikova et al., "Russian Open Speech To Text (STT/ASR) Dataset"
  - License: CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/)
    Commercial usage is available after agreement with the dataset authors.

This script downloads the official public_youtube700_val validation subset, which
contains ~7 300 manually-annotated YouTube utterances (~4.5 hours).

Primary source (direct Azure Open Datasets links):
  - Archive: https://azureopendatastorage.blob.core.windows.net/openstt/ru_open_stt_opus/archives/public_youtube700_val.tar.gz
  - Manifest: https://azureopendatastorage.blob.core.windows.net/openstt/ru_open_stt_opus/manifests/public_youtube700_val.csv
  - Unpacked files: https://azureopendatastorage.blob.core.windows.net/openstt/ru_open_stt_opus_unpacked/

The audio is normalized to 16 kHz mono PCM16 WAV. A deterministic 1000-sample
slice is selected with random.seed(42) and written to
benchmark/manifests/russian/openstt_youtube.json.
"""

from functools import partial

if __package__:
    from . import prepare_openstt_calls as shared
else:
    import prepare_openstt_calls as shared

SUBSET = "public_youtube700_val"
YOUTUBE = shared.Source(SUBSET, "openstt_youtube", f"gigastt-prepare-{SUBSET}", f"{SUBSET}_")
OPENSTT_ARCHIVE_URL = YOUTUBE.archive_url
OPENSTT_MANIFEST_URL = YOUTUBE.manifest_url
OPENSTT_UNPACKED_BASE_URL = shared.OPENSTT_UNPACKED_BASE_URL
SAMPLE_RATE = shared.SAMPLE_RATE
SEED = shared.SEED
SLICE_SIZE = shared.SLICE_SIZE

home_dir = shared.home_dir
default_benchmark_manifest_dir = shared.default_benchmark_manifest_dir
_is_normalized_wav = shared._is_normalized_wav
_copy_normalized_wav = shared._copy_normalized_wav
convert_to_wav = shared.convert_to_wav
load_manifest_csv = shared.load_manifest_csv
download_url = partial(shared.download_url, source=YOUTUBE)
_download_one_unpacked = partial(shared._download_one_unpacked, source=YOUTUBE)
_download_unpacked = partial(shared._download_unpacked, source=YOUTUBE)
build_sample = partial(shared.build_sample, source=YOUTUBE)
parse_args = partial(shared.parse_args, YOUTUBE)
main = partial(shared.main, YOUTUBE)


if __name__ == "__main__":
    main()
