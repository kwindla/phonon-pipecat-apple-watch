//! Whisper features for the Pipecat 16 kHz, eight second window.
//! Emit time-major rows so the first convolution can use contiguous frames.
use rustfft::{Fft, FftPlanner, num_complex::Complex};
use std::f64::consts::TAU;
use std::sync::{Arc, OnceLock};

pub const SAMPLES: usize = 128000;

fn filters() -> Vec<Vec<(usize, f64)>> {
    // Triangular filters at uniformly spaced Slaney mel coordinates.
    let step = 6.4_f64.ln() / 27.;
    let max = 15. + 8.0_f64.ln() / step;
    let hz = |i: usize| {
        let mel = max * i as f64 / 81.;
        if mel < 15. {
            mel * 200. / 3.
        } else {
            1000. * ((mel - 15.) * step).exp()
        }
    };
    (0..80)
        .map(|i| {
            let (a, b, c) = (hz(i), hz(i + 1), hz(i + 2));
            (0..=200)
                .filter_map(|k| {
                    let f = (k * 40) as f64;
                    let w = ((f - a) / (b - a)).min((c - f) / (c - b));
                    (w > 0.).then_some((k, w * 2. / (c - a)))
                })
                .collect()
        })
        .collect()
}

// Match the reference's contiguous float32 mean and variance reductions.
// The fixed 128000-sample input and every split are multiples of eight.
fn pairwise(values: &[f32], map: impl Fn(f32) -> f32 + Copy) -> f32 {
    debug_assert!(values.len().is_multiple_of(8));
    if values.len() > 128 {
        let (left, right) = values.split_at((values.len() / 2) & !7);
        return pairwise(left, map) + pairwise(right, map);
    }
    let mut sums = [0_f32; 8];
    for row in values.chunks_exact(8) {
        for i in 0..8 {
            sums[i] += map(row[i]);
        }
    }
    let [a, b, c, d, e, f, g, h] = sums;
    ((a + b) + (c + d)) + ((e + f) + (g + h))
}

fn moments(x: &[f32]) -> (f32, f32) {
    let mean = pairwise(x, |v| v) / SAMPLES as f32;
    let var = pairwise(x, |v| (v - mean) * (v - mean)) / SAMPLES as f32;
    (mean, var)
}

#[test]
fn reference_float32_reduction() {
    // Contiguous float32 input, Pipecat's NumPy 2.5.5 reference.
    let mut x = vec![0_f32; SAMPLES];
    for (i, v) in x.iter_mut().enumerate().skip(55774) {
        *v = (((i * 23459 + 43520) % 65536) as f32 - 32768.) / 32768.;
    }
    let (mean, var) = moments(&x);
    assert_eq!((mean.to_bits(), var.to_bits()), (0x379a30a4, 0x3e409986));
}

pub fn extract(pcm: &[i16]) -> Vec<f32> {
    let tail = &pcm[pcm.len().saturating_sub(SAMPLES)..];
    let mut x = vec![0_f32; SAMPLES];
    for (dst, &s) in x[SAMPLES - tail.len()..].iter_mut().zip(tail) {
        *dst = s as f32 / 32768.;
    }
    let (mean, var) = moments(&x);
    let std = (var + 1e-7).sqrt();
    for v in &mut x {
        *v = (*v - mean) / std;
    }

    struct Plan {
        fft: Arc<dyn Fft<f64>>,
        hann: [f64; 400],
        bank: Vec<Vec<(usize, f64)>>,
    }
    static PLAN: OnceLock<Plan> = OnceLock::new();
    let Plan { fft, hann, bank } = PLAN.get_or_init(|| Plan {
        fft: FftPlanner::<f64>::new().plan_fft_forward(400),
        hann: std::array::from_fn(|i| 0.5 - 0.5 * (TAU * i as f64 / 400.).cos()),
        bank: filters(),
    });
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut frame = vec![Complex::default(); 400];
    let pad = SAMPLES - tail.len();
    let mut out = Vec::with_capacity(800 * 80);
    let mut peak = -10_f64;
    for t in 0..800 {
        // Left padding becomes a constant (often nonzero) after normalization.
        // Compute that spectrum once, including frame zero's reflected edge.
        if t > 0 && pad > 200 && t * 160 + 200 <= pad {
            out.extend_from_within(..80);
            continue;
        }
        for (j, s) in frame.iter_mut().enumerate() {
            let k = (t * 160 + j).abs_diff(200);
            let p = if k >= SAMPLES { 2 * SAMPLES - 2 - k } else { k };
            *s = Complex::new(x[p] as f64 * hann[j], 0.);
        }
        fft.process_with_scratch(&mut frame, &mut scratch);
        for filter in bank {
            let power = filter
                .iter()
                .map(|&(i, w)| w * frame[i].norm_sqr())
                .sum::<f64>();
            let db = power.max(1e-10).log10();
            peak = peak.max(db);
            out.push(db);
        }
    }
    out.into_iter()
        .map(|v| ((v.max(peak - 8.) + 4.) / 4.) as f32)
        .collect()
}
