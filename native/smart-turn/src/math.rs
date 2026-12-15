//! Accelerate CPU kernels. Inputs to BLAS are centered integer values in
//! float32. Expand only the current matrix from the embedded INT8 weights.
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        layout: i32,
        ta: i32,
        tb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn erff(x: f32) -> f32;
}

pub fn product(a: &[f32], b: &[f32], k: usize, transpose_b: bool) -> Vec<f32> {
    // All shapes are fixed by the pinned model and independent of PCM length.
    assert_eq!((a.len() % k, b.len() % k), (0, 0));
    let (m, n) = (a.len() / k, b.len() / k);
    let mut out = vec![0.; m * n];
    let (m, n, k) = (m as i32, n as i32, k as i32);
    let (tb, ldb) = if transpose_b { (112, k) } else { (111, n) };
    // SAFETY: contiguous buffers above have m*k, k*n and m*n elements.
    unsafe {
        cblas_sgemm(
            101,
            111,
            tb,
            m,
            n,
            k,
            1.,
            a.as_ptr(),
            k,
            b.as_ptr(),
            ldb,
            0.,
            out.as_mut_ptr(),
            n,
        )
    }
    out
}

#[derive(Clone, Copy)]
pub struct Range {
    pub scale: f32,
    pub zero: f32,
}
impl Range {
    // The integer returned here is relative to the tensor's zero point.
    pub fn code(self, x: f32) -> f32 {
        (x / self.scale)
            .round_ties_even()
            .clamp(-self.zero, 255. - self.zero)
    }
    pub fn quantize(self, x: &mut [f32]) {
        for v in x {
            *v = self.code(*v);
        }
    }
}

pub fn gelu(x: &mut [f32]) {
    for v in x {
        *v *= 0.5 * (1. + unsafe { erff(*v / std::f32::consts::SQRT_2) });
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in x.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    for v in x {
        *v /= sum;
    }
}

pub struct Norm {
    pub gain: Vec<f32>,
    pub bias: Vec<f32>,
}
impl Norm {
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let n = self.gain.len();
        let mut out = x.to_vec();
        // The reduction order is part of the quantized model. Interleave
        // independent rows instead of reducing the columns in SIMD order.
        if out.len() == n {
            self.normalize::<1>(&mut out);
        } else {
            for group in out.chunks_exact_mut(n * 8) {
                self.normalize::<8>(group);
            }
            assert_eq!(out.len() % (n * 8), 0);
        }
        out
    }

    #[inline(always)]
    fn normalize<const N: usize>(&self, rows: &mut [f32]) {
        let n = self.gain.len();
        let mut means = [0_f32; N];
        let mut variances = [0_f32; N];
        for j in 0..n {
            for i in 0..N {
                let v = rows[i * n + j];
                let d = v - means[i];
                means[i] += d / (j + 1) as f32;
                variances[i] = d.mul_add(v - means[i], variances[i]);
            }
        }
        for (i, row) in rows.chunks_exact_mut(n).enumerate() {
            let std = (variances[i] / n as f32 + 1e-5).sqrt();
            for ((v, g), b) in row.iter_mut().zip(&self.gain).zip(&self.bias) {
                *v = ((*v - means[i]) / std).mul_add(*g, *b);
            }
        }
    }
}

/// Compressed maps for GELU followed immediately by quantization.
/// Channel offsets absorb each output bias without changing rounding.
pub struct Activation {
    pub offsets: Vec<usize>,
    pub codes: &'static [u8],
}

pub struct Dense {
    pub bytes: &'static [u8],
    pub scales: Vec<f32>,
    pub bias: Vec<f32>,
    pub integer_bias: bool,
}

impl Dense {
    // x already holds centered codes. MatMul adds bias after requantizing.
    // Conv/Gemm instead have an INT32 bias in the accumulator's units.
    pub fn run(&self, x: &[f32], input: Range, output: Range) -> Vec<f32> {
        self.multiply(x, input, output, None)
    }

    pub fn multiply(
        &self,
        x: &[f32],
        input: Range,
        output: Range,
        activation: Option<(&Activation, Range)>,
    ) -> Vec<f32> {
        let n = self.scales.len();
        let w: Vec<f32> = self.bytes.iter().map(|&v| v as i8 as f32).collect();
        let mut y = product(x, &w, w.len() / n, false);
        let scale: Vec<_> = self
            .scales
            .iter()
            .map(|s| s * input.scale / output.scale)
            .collect();
        if let Some((lut, next)) = activation {
            if self.integer_bias {
                for row in y.chunks_exact_mut(n) {
                    for ((v, &b), &s) in row.iter_mut().zip(&self.bias).zip(&scale) {
                        let code = (((*v + b) * s).round_ties_even() + output.zero).clamp(0., 255.)
                            as usize;
                        *v = lut.codes[code] as f32 - next.zero;
                    }
                }
            } else {
                // Fixed 1536-wide projection. Quantize independent lanes
                // before the per-channel byte lookups.
                assert!(n.is_multiple_of(8));
                for row in y.chunks_exact_mut(n) {
                    for ((tile, scales), columns) in row
                        .chunks_exact_mut(8)
                        .zip(scale.chunks_exact(8))
                        .zip(lut.offsets.chunks_exact(8))
                    {
                        let mut ids = [0_u32; 8];
                        for j in 0..8 {
                            ids[j] = ((tile[j] * scales[j]).round_ties_even() + output.zero)
                                .clamp(0., 255.) as u32;
                        }
                        for j in 0..8 {
                            tile[j] = lut.codes[columns[j] + ids[j] as usize] as f32 - next.zero;
                        }
                    }
                }
            }
            return y;
        }
        for row in y.chunks_exact_mut(n) {
            for ((v, s), &b) in row.iter_mut().zip(&scale).zip(&self.bias) {
                let z = if self.integer_bias { *v + b } else { *v };
                *v = (z * s)
                    .round_ties_even()
                    .clamp(-output.zero, 255. - output.zero)
                    * output.scale;
                if !self.integer_bias {
                    *v += b;
                }
            }
        }
        y
    }
}
