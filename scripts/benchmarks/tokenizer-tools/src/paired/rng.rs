//! CPython's integer-seeded MT19937 and getrandbits-based randrange.
const STATE: usize = 624;

pub struct PythonRandom {
    mt: [u32; STATE],
    index: usize,
}

impl PythonRandom {
    /// CPython uses little-endian 32-bit seed words and init_by_array.
    pub fn new(seed: u64) -> Self {
        let mut random = Self {
            mt: [0; STATE],
            index: STATE,
        };
        random.init(19650218);
        let words = [seed as u32, (seed >> 32) as u32];
        let len = if words[1] == 0 { 1 } else { 2 };
        random.mix(&words[..len]);
        random
    }

    fn init(&mut self, seed: u32) {
        self.mt[0] = seed;
        for i in 1..STATE {
            let prev = self.mt[i - 1];
            self.mt[i] = (prev ^ (prev >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
    }

    fn mix(&mut self, words: &[u32]) {
        let mut i = 1;
        let mut j = 0;
        for _ in 0..STATE.max(words.len()) {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525))
                .wrapping_add(words[j])
                .wrapping_add(j as u32);
            i = self.next_index(i);
            j = (j + 1) % words.len();
        }
        for _ in 0..STATE - 1 {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941))
                .wrapping_sub(i as u32);
            i = self.next_index(i);
        }
        self.mt[0] = 0x80000000;
    }

    fn next_index(&mut self, index: usize) -> usize {
        if index + 1 == STATE {
            self.mt[0] = self.mt[STATE - 1];
            1
        } else {
            index + 1
        }
    }

    fn twist(&mut self) {
        for i in 0..STATE {
            let y = (self.mt[i] & 0x80000000) | (self.mt[(i + 1) % STATE] & 0x7fffffff);
            self.mt[i] =
                self.mt[(i + 397) % STATE] ^ (y >> 1) ^ if y & 1 == 0 { 0 } else { 0x9908b0df };
        }
        self.index = 0;
    }

    fn u32(&mut self) -> u32 {
        if self.index >= STATE {
            self.twist();
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        y
    }

    /// Python's randrange(144) draws 8 high bits and rejects 144..255.
    pub fn block(&mut self) -> usize {
        loop {
            let value = (self.u32() >> 24) as usize;
            if value < 144 {
                return value;
            }
        }
    }
}
