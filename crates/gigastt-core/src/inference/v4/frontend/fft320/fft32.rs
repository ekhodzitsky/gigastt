type Pair = [f32; 2];

fn plus([a, b]: Pair, [c, d]: Pair) -> Pair {
    [a + c, b + d]
}
fn minus([a, b]: Pair, [c, d]: Pair) -> Pair {
    [a - c, b - d]
}

fn fft4([a, b, c, d]: [Pair; 4]) -> [Pair; 4] {
    let even = plus(a, c);
    let odd = plus(b, d);
    let e = minus(a, c);
    let [u, v] = minus(b, d);
    let o = [v, -u];
    [plus(even, odd), plus(e, o), minus(even, odd), minus(e, o)]
}

// exp(-i*pi*j/16), rounded once from double precision.
fn rotate([a, b]: Pair, j: usize) -> Pair {
    const COS: [f32; 9] = [
        1.,
        0.980_785_25,
        0.923_879_5,
        0.831_469_6,
        std::f32::consts::FRAC_1_SQRT_2,
        0.555_570_24,
        0.382_683_43,
        0.195_090_32,
        0.,
    ];
    let k = j % 8;
    let (c, s) = (COS[k], COS[8 - k]);
    let (c, d) = match j / 8 {
        0 => (c, -s),
        1 => (-s, -c),
        _ => (-c, s),
    };
    [a.mul_add(c, -b * d), b.mul_add(c, a * d)]
}

fn fft8(x: &[Pair; 32], r: usize) -> [Pair; 8] {
    let even = fft4(std::array::from_fn(|i| x[r + 8 * i]));
    let odd = fft4(std::array::from_fn(|i| x[r + 4 + 8 * i]));
    let mut out = [[0.; 2]; 8];
    for i in 0..4 {
        let v = rotate(odd[i], 4 * i);
        out[i] = plus(even[i], v);
        out[i + 4] = minus(even[i], v);
    }
    out
}

pub(in super::super) fn fft32(x: &mut [[f32; 2]; 32]) {
    let rows: [_; 4] = std::array::from_fn(|r| fft8(x, r));
    for k in 0..8 {
        let col = fft4(std::array::from_fn(|r| rotate(rows[r][k], r * k)));
        for i in 0..4 {
            x[k + 8 * i] = col[i];
        }
    }
}
