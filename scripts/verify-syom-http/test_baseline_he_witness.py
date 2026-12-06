import unittest
from fractions import Fraction
from baseline_he_witness import scan_adts, block_chunks, resample_counts, within_one_sample

def frame(payload=b"x", *, rate_idx=6, channel=2, raw_blocks=0):
    length=7+len(payload)
    return bytes([0xff,0xf1,0x40 | (rate_idx<<2) | (channel>>2),
        ((channel & 3)<<6)|(length>>11), (length>>3)&255, ((length&7)<<5)|31,
        0xfc|raw_blocks])+payload

class Geometry(unittest.TestCase):
    def test_valid(self):
        d=frame()*97
        g=scan_adts(d)
        self.assertEqual(g["native_samples"],99328)
        self.assertEqual(g["bytes_consumed"],len(d))
    def test_core_rate(self):
        with self.assertRaises(ValueError): scan_adts(frame(rate_idx=3))
    def test_raw_blocks(self):
        with self.assertRaises(ValueError): scan_adts(frame(raw_blocks=1))
    def test_crc(self):
        f=bytearray(frame()); f[1]&=0xfe
        with self.assertRaises(ValueError): scan_adts(f)
    def test_profile(self):
        f=bytearray(frame()); f[2] |= 0x80
        with self.assertRaises(ValueError): scan_adts(f)
    def test_channel_changed(self):
        with self.assertRaises(ValueError): scan_adts(frame(channel=1)+frame(channel=2))
    def test_trailing_bytes(self):
        with self.assertRaises(ValueError): scan_adts(frame()+b"tail")
    def test_truncated(self):
        with self.assertRaises(ValueError): scan_adts(frame()[:-1])
    def test_empty(self):
        for d in [b"",frame(payload=b"")]:
            with self.assertRaises(ValueError): scan_adts(d)
    def test_residues_and_staging_boundaries(self):
        for packets in range(1,200):
            n=packets*1024
            expected=(n-2)*2//3
            calc=resample_counts(block_chunks(packets))
            self.assertEqual(calc["output_samples"],expected)
            self.assertEqual(sum(calc["chunks"]),n)
            self.assertEqual(calc["closed_form_samples"],expected)
    def test_all_sample_residues(self):
        for n in range(48000,48006):
            for chunks in [[n,3072], [n,3073], [n,3074]]:
                expected=(sum(chunks)-2)*2//3
                self.assertEqual(resample_counts(chunks)["output_samples"],expected)
    def test_one_sample_bound(self):
        for expected in [10, 66217, 66900]:
            for delta in [-2,-1,0,1,2]:
                self.assertEqual(within_one_sample(expected+delta,expected),abs(delta)<=1)
            self.assertFalse(within_one_sample(expected+Fraction(10001,10000),expected))

if __name__ == "__main__":
    unittest.main()
