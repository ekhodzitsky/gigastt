# AAC transport regression fixtures

Derived from the existing repository speech fixture
`crates/gigastt/tests/fixtures/golos_00.wav`; no new recording was introduced.
The `speech.m4a`, `speech.mka`, and `mp3.mp4` audio files are transcoded
or remuxed derivatives of that Golos recording, attributed to SberDevices
(Alexander Denisenko, Angelina Kovalenko, Fedor Minkin, Nikolay Karpov).
Source: [Golos Russian speech corpus](https://github.com/sberdevices/golos).
The recording and these derivatives retain the
[Sber Public License](https://github.com/sberdevices/golos/blob/master/license/en_us.pdf)
(Attribution / NonCommercial / ShareAlike), not the repository source code's MIT
license. See also [the benchmark data license notice](../../../../../benchmark/DATA_LICENSE);
its existing terms are unchanged.

Generated with FFmpeg 7.0.2-static (johnvansickle.com, GCC 8, native AAC and
libmp3lame encoders). The tests consume the files without requiring FFmpeg.

From the repository root:

```sh
ffmpeg -i crates/gigastt/tests/fixtures/golos_00.wav -ar 48000 -ac 1 -c:a aac -b:a 64k speech.m4a
ffmpeg -i speech.m4a -c:a copy -f matroska speech.mka
ffmpeg -i crates/gigastt/tests/fixtures/golos_00.wav -c:a libmp3lame -f mp4 mp3.mp4
```

The Matroska fixture was muxed with FFmpeg's random segment identifier; a
regeneration need not have the same container hash. Decoded content is the test
input. Exact committed SHA-256 hashes:

- `golos_00.wav`: `500d2e88a1634ee766fec46f83cb903f3a1c276b2cedb36f11db800a1c4c14d0`
- `mp3.mp4`: `4c59b4c1960be5ddc20eda48c0720c2c35b215281c1ee68cf91db0eb3287e282`
- `speech.m4a`: `e7f0f3ee0300ca9951e22ca79a4ee0a22619eba37b56f208d4f644cd24781f13`
- `speech.mka`: `e3d95cb170cdad51991b4b9111a104a35122ff98c98b137f6dab5b70fdf79946`

## Fractional movie-clock regression

The independent `fractional-44100.m4a` fixture contains only a synthetic tone.
FFmpeg 7.0.2-static was used with its native AAC encoder:

```sh
ffmpeg -f lavfi -i 'sine=frequency=440:sample_rate=44100:duration=0.12345' -c:a aac -b:a 64k -fflags +bitexact -flags:a +bitexact -map_metadata -1 fractional-44100.m4a
```

The MP4 edit list presents 123 ticks at a 1000 Hz movie timescale, starting
at media sample 1024. FFprobe reports 5424 samples at 44100 Hz (rounded down
from 5424.3 samples). The committed bytes SHA-256 is
`6a391094cbbc0911065a26787ad2ca8905de2bbd7fc3a4fb4bcb30ca392e3fd5`.
