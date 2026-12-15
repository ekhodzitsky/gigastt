//! Real FFT specialised for the pinned 320-sample v4 analysis window.

// Use packed complex pairs and fixed radix stages. Reordering FP32 operations
// changes low-energy values after the logarithm, so keep the rounding points.

pub(super) mod fft32;
pub(super) mod fft5;
type Z = [f32; 2];

fn phase(k: usize) -> Z {
    let i = k % 320;
    if i.is_multiple_of(80) {
        return [[1., 0.], [0., -1.], [-1., 0.], [0., 1.]][i / 80];
    }
    let (s, c) = (-std::f64::consts::TAU * (i as f64) / 320.).sin_cos();
    [c as f32, s as f32]
}
fn rotate([x, y]: Z, [c, s]: Z) -> Z {
    [x.mul_add(c, -y * s), y.mul_add(c, x * s)]
}

fn complex(input: &[f32; 320], table: &[Z; 320]) -> [Z; 160] {
    let mut rows: [[Z; 32]; 5] = std::array::from_fn(|r| {
        std::array::from_fn(|j| [input[j * 10 + r * 2], input[j * 10 + r * 2 + 1]])
    });
    for row in &mut rows {
        fft32::fft32(row);
    }
    let mut spectrum = [[0.; 2]; 160];
    for k in 0..32 {
        let mut x = std::array::from_fn(|r| rotate(rows[r][k], table[2 * r * k]));
        fft5::fft5(&mut x);
        for j in 0..5 {
            spectrum[k + 32 * j] = x[j];
        }
    }
    spectrum
}
pub(super) fn fft(input: &[f32; 320]) -> [Z; 161] {
    static TABLE: std::sync::OnceLock<[Z; 320]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| std::array::from_fn(phase));
    let z = complex(input, table);
    let [x, y] = z[0];
    let mut out = [[0.; 2]; 161];
    out[0] = [x + y, 0.];
    out[160] = [x - y, 0.];
    for k in 1..160 {
        let [a, b] = z[k];
        let [u, t] = z[160 - k];
        let [c, d] = table[k];
        let s = (1. + d) * 0.5;
        let c = c * 0.5;
        out[k] = [
            u + s.mul_add(a - u, c * (b + t)),
            -t + s.mul_add(b + t, -c * (a - u)),
        ];
    }
    out
}
