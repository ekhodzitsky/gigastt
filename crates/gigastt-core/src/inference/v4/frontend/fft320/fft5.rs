pub(in super::super) fn fft5(x: &mut [[f32; 2]; 5]) {
    const C: f32 = 0.309_017;
    const D: f32 = -0.809_017;
    const S: f32 = 0.951_056_54;
    const T: f32 = 0.587_785_24;
    let [x0, x1, x2, x3, x4] = *x;
    for i in 0..2 {
        let j = 1 - i;
        let a = x1[i] + x4[i];
        let b = x2[i] + x3[i];
        let c = x1[j] - x4[j];
        let d = x2[j] - x3[j];
        let e = x0[i] + C.mul_add(a, D * b);
        let f = x0[i] + C.mul_add(b, D * a);
        let g = S.mul_add(c, T * d);
        let h = T.mul_add(c, -S * d);
        x[0][i] = x0[i] + (a + b);
        x[1 + 3 * i][i] = e + g;
        x[4 - 3 * i][i] = e - g;
        x[2 + i][i] = f + h;
        x[3 - i][i] = f - h;
    }
}
