# Synthetic Opus channel fixtures

The two `tone_*.ogg` files are original mathematical test signals generated
for this repository and distributed under its license. They use no recordings
or third-party samples. The routing tests load the committed files directly.

Both inputs contain two seconds of stereo audio at 48 kHz. The left channel
is a 440 Hz sine wave. The right channel either matches it throughout or
switches to 880 Hz after 1.5 seconds. The late change exercises split-channel
detection beyond the initial dual-mono prefix.

Regenerate from this directory with Bash, FFmpeg 8.1.1 and libopus 1.6.1.
The reference build used macOS arm64.

```bash
make_tone() {
  ffmpeg -v error -f lavfi \
    -i "aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*if(lt(t\,1.5)\,440\,$1)*t):s=48000:d=2" \
    -bitexact -c:a libopus -application lowdelay -b:a 32k -vbr off -apply_phase_inv 0 -f ogg -
}
make_tone 440 > tone_dual_mono.ogg
make_tone 880 > tone_late_stereo.ogg
shasum -a 256 tone_*.ogg
```

```text
de2336f0d43c04cf8e116bf08111073cc9faffabc248aee9b6acb2666feea27c  tone_dual_mono.ogg
7b7a9eb58575c759db066939cc7f91766f76465391e9625a828668ed77264ef9  tone_late_stereo.ogg
```

With that build, decoding to signed 16-bit PCM yields 96,000 frames per file.
The dual-mono channels match exactly. The other pair first differs near
1.498 seconds because Opus can spread the change across frame boundaries.
