//! Fixed-graph Smart Turn v3.2. No graph parser, microphone or network at runtime.
mod features;
mod math;
use math::{Activation, Dense, Norm, Range, gelu, product, softmax};
use std::sync::OnceLock;
use std::time::Instant;

// Durations are exclusive, in nanoseconds. Only the diagnostic entry point
// enables these stage timers. No process-wide mutable profiling state.
#[derive(Default)]
struct Timer {
    elapsed: [u64; 5],
    last: Option<Instant>,
}
impl Timer {
    fn mark(&mut self, index: usize) {
        if let Some(t) = self.last {
            let now = Instant::now();
            self.elapsed[index] += now.duration_since(t).as_nanos() as u64;
            self.last = Some(now);
        }
    }
}

const WIDTH: usize = 384;
const STEPS: usize = 400;
const HEAD: usize = 64;

// Only trusted build-time data is accepted. pack.py pins the exact upstream graph.
static PACK: &[u8; 9651920] = include_bytes!("../../../.build/rust-turn/smart-turn.bin");
struct Reader(&'static [u8]);
impl Reader {
    fn take(&mut self, n: usize) -> &'static [u8] {
        let (x, rest) = self.0.split_at(n);
        self.0 = rest;
        x
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        self.take(n * 4)
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
    fn lookup(&mut self, n: usize) -> Activation {
        let count = u16::from_le_bytes(self.take(2).try_into().unwrap()) as usize;
        let offsets = self
            .take(n * 2)
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes(p.try_into().unwrap()) as usize * 256)
            .collect();
        Activation {
            offsets,
            codes: self.take(count * 256),
        }
    }
    fn norm(&mut self, n: usize) -> Norm {
        Norm {
            gain: self.floats(n),
            bias: self.floats(n),
        }
    }
    fn dense(&mut self, k: usize, n: usize, integer_bias: bool) -> Dense {
        Dense {
            bytes: self.take(k * n),
            scales: self.floats(n),
            bias: self.floats(n),
            integer_bias,
        }
    }
}

struct Block {
    attention: Norm,
    ff: Norm,
    key: Dense,
    query: Dense,
    value: Dense,
    project: Dense,
    up: Dense,
    down: Dense,
}

fn add(x: &mut [f32], residual: &[f32]) {
    assert_eq!(x.len(), residual.len());
    for (v, b) in x.iter_mut().zip(residual) {
        *v += b;
    }
}

impl Block {
    fn read(r: &mut Reader) -> Self {
        Self {
            attention: r.norm(WIDTH),
            ff: r.norm(WIDTH),
            key: r.dense(WIDTH, WIDTH, false),
            query: r.dense(WIDTH, WIDTH, false),
            value: r.dense(WIDTH, WIDTH, false),
            project: r.dense(WIDTH, WIDTH, false),
            up: r.dense(WIDTH, 1536, false),
            down: r.dense(1536, WIDTH, false),
        }
    }

    fn run(&self, x: &mut [f32], q: &[Range], lut: &Activation, clock: &mut Timer) {
        let mut state = self.attention.apply(x);
        q[0].quantize(&mut state);
        let keys = self.key.run(&state, q[0], q[1]);
        let queries = self.query.run(&state, q[0], q[2]);
        let values = self.value.run(&state, q[0], q[3]);
        drop(state);
        let mut context = vec![0.; STEPS * WIDTH];
        // One head at a time bounds the score matrix at 400 x 400.
        // Match ONNX Runtime 1.32 QLinearSoftmax. It floors the reciprocal
        // output scale before rounding probabilities. The common exponent
        // offset keeps the 400-term float sum within the runtime's range.
        let peak = (f32::MAX / STEPS as f32).ln() as f64 - 5.;
        let exponent: [f32; 256] =
            std::array::from_fn(|d| (peak - d as f64 * q[7].scale as f64).exp() as f32);
        let codes = q[8].scale.recip().floor() as f64;
        // Reuse the packed query, key and value across all heads. Keep
        // scratch local to this invocation so concurrent sessions are safe.
        let mut query = Vec::with_capacity(STEPS * HEAD);
        let mut key = Vec::with_capacity(STEPS * HEAD);
        let mut value = Vec::with_capacity(STEPS * HEAD);
        for offset in (0..WIDTH).step_by(HEAD) {
            let head = |h: &mut Vec<f32>, a: &[f32], factor: f32, range: Range| {
                h.clear();
                for row in a.chunks_exact(WIDTH) {
                    h.extend(
                        row[offset..offset + HEAD]
                            .iter()
                            .map(|v| range.code(v * factor)),
                    );
                }
            };
            let factor = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
            head(&mut query, &queries, factor, q[5]);
            head(&mut key, &keys, factor, q[6]);
            head(&mut value, &values, 1., q[4]);
            let mut scores = product(&query, &key, HEAD, true);
            let scale = q[5].scale * q[6].scale / q[7].scale;
            // Interleave four independent softmax sums. Keep the exact
            // left-to-right accumulation order within each row, including
            // the double-precision division at the final rounding step.
            const { assert!(STEPS.is_multiple_of(4)) };
            for block in scores.chunks_exact_mut(STEPS * 4) {
                let mut maxima = [f32::NEG_INFINITY; 4];
                for (row, max) in block.chunks_exact_mut(STEPS).zip(maxima.iter_mut()) {
                    for v in row.iter_mut() {
                        *v = (*v * scale)
                            .round_ties_even()
                            .clamp(-q[7].zero, 255. - q[7].zero);
                        *max = max.max(*v);
                    }
                }
                let mut sums = [0_f32; 4];
                for i in 0..STEPS {
                    for lane in 0..4 {
                        let v = &mut block[lane * STEPS + i];
                        *v = exponent[(maxima[lane] - *v) as usize];
                        sums[lane] += *v;
                    }
                }
                for (row, sum) in block.chunks_exact_mut(STEPS).zip(sums) {
                    for v in row.iter_mut() {
                        *v = (*v as f64 * codes / sum as f64).round_ties_even().min(255.) as f32;
                    }
                }
            }
            let result = product(&scores, &value, STEPS, false);
            let scale = q[8].scale * q[4].scale;
            for (dst, src) in context
                .chunks_exact_mut(WIDTH)
                .zip(result.chunks_exact(HEAD))
            {
                for (v, &s) in dst[offset..offset + HEAD].iter_mut().zip(src) {
                    *v = q[9].code(s * scale);
                }
            }
        }
        drop((keys, queries, values, query, key, value));
        add(x, &self.project.run(&context, q[10], q[11]));
        drop(context);
        clock.mark(2);
        let mut state = self.ff.apply(x);
        q[12].quantize(&mut state);
        let up = self.up.multiply(&state, q[12], q[13], Some((lut, q[14])));
        add(x, &self.down.run(&up, q[14], q[15]));
        clock.mark(3);
    }
}

struct Model {
    ranges: Vec<Range>,
    conv1: Dense,
    conv2: Dense,
    activation: Vec<f32>,
    positions: Vec<f32>,
    blocks: [Block; 4],
    norm: Norm,
    pool: Dense,
    score: Dense,
    classifier_norm: Norm,
    hidden: Dense,
    second: Dense,
    logit: Dense,
    conv_lut: Activation,
    ff_luts: [Activation; 4],
}

fn convolve(
    x: Vec<f32>,
    width: usize,
    stride: usize,
    layer: &Dense,
    input: Range,
    output: Range,
    activation: Option<(&Activation, Range)>,
) -> Vec<f32> {
    let length = x.len() / width;
    let mut columns = vec![0.; 3 * x.len() / stride];
    for (i, row) in columns.chunks_exact_mut(3 * width).enumerate() {
        let center = i * stride;
        let lo = center.saturating_sub(1) * width;
        let hi = (center + 2).min(length) * width;
        let start = if center == 0 { width } else { 0 };
        row[start..start + hi - lo].copy_from_slice(&x[lo..hi]);
    }
    layer.multiply(&columns, input, output, activation)
}

impl Model {
    fn new() -> Self {
        let mut r = Reader(PACK);
        assert_eq!(r.take(4), b"ST32");
        let ranges = r
            .floats(78 * 2)
            .chunks_exact(2)
            .map(|v| Range {
                scale: v[0],
                zero: v[1],
            })
            .collect();
        let m = Self {
            ranges,
            conv1: r.dense(3 * 80, WIDTH, true),
            conv2: r.dense(3 * WIDTH, WIDTH, true),
            activation: r.floats(256),
            positions: r.floats(STEPS * WIDTH),
            blocks: std::array::from_fn(|_| Block::read(&mut r)),
            norm: r.norm(WIDTH),
            pool: r.dense(WIDTH, 256, false),
            score: r.dense(256, 1, false),
            classifier_norm: r.norm(256),
            hidden: r.dense(WIDTH, 256, true),
            second: r.dense(256, 64, true),
            logit: r.dense(64, 1, true),
            conv_lut: r.lookup(1),
            ff_luts: std::array::from_fn(|_| r.lookup(1536)),
        };
        // The attention reshape preserves its input range exactly.
        for q in m.ranges[4..68].chunks_exact(16) {
            assert_eq!((q[9].scale, q[9].zero), (q[10].scale, q[10].zero));
        }
        assert!(r.0.is_empty());
        m
    }
    fn predict(&self, mut mel: Vec<f32>, clock: &mut Timer) -> f32 {
        let q = &self.ranges;
        q[0].quantize(&mut mel);
        let first = convolve(
            mel,
            80,
            1,
            &self.conv1,
            q[0],
            q[1],
            Some((&self.conv_lut, q[2])),
        );
        let mut x = convolve(first, WIDTH, 2, &self.conv2, q[2], q[3], None);
        for v in &mut x {
            *v = self.activation[(q[3].code(*v) + q[3].zero) as usize];
        }
        add(&mut x, &self.positions);
        clock.mark(1);
        for ((block, ranges), lut) in self
            .blocks
            .iter()
            .zip(q[4..68].chunks_exact(16))
            .zip(&self.ff_luts)
        {
            block.run(&mut x, ranges, lut, clock);
        }
        let mut x = self.norm.apply(&x);
        q[68].quantize(&mut x);
        let mut hidden = self.pool.run(&x, q[68], q[69]);
        for v in &mut hidden {
            *v = q[70].code(v.tanh());
        }
        let mut weights = self.score.run(&hidden, q[70], q[71]);
        softmax(&mut weights);
        let mut pooled = vec![0.; WIDTH];
        for (row, weight) in x.chunks_exact(WIDTH).zip(weights) {
            for (p, v) in pooled.iter_mut().zip(row) {
                *p += v * q[68].scale * weight;
            }
        }
        q[72].quantize(&mut pooled);
        let mut a = self
            .classifier_norm
            .apply(&self.hidden.run(&pooled, q[72], q[73]));
        gelu(&mut a);
        q[74].quantize(&mut a);
        let mut b = self.second.run(&a, q[74], q[75]);
        gelu(&mut b);
        q[76].quantize(&mut b);
        let logit = self.logit.run(&b, q[76], q[77])[0];
        1. / (1. + (-logit).exp())
    }
}

pub fn predict(pcm: &[i16]) -> Option<f32> {
    timed_prediction(pcm, &mut Timer::default())
}

fn timed_prediction(pcm: &[i16], clock: &mut Timer) -> Option<f32> {
    if pcm.is_empty() {
        return None;
    }
    static MODEL: OnceLock<Model> = OnceLock::new();
    let model = MODEL.get_or_init(Model::new);
    let mel = features::extract(pcm);
    clock.mark(0);
    let score = model.predict(mel, clock);
    clock.mark(4);
    score.is_finite().then_some(score)
}

/// # Safety
/// Pass a readable, aligned slice of count mono PCM16 samples at 16 kHz.
/// The caller owns it for this synchronous call. Never call on an audio thread.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_smart_turn(pcm: *const i16, count: usize) -> f32 {
    if pcm.is_null() || !pcm.is_aligned() || count == 0 || count > features::SAMPLES {
        return -1.;
    }
    predict(unsafe { std::slice::from_raw_parts(pcm, count) }).unwrap_or(-1.)
}

/// # Safety
/// Same PCM requirements as phonon_smart_turn. The caller must also provide
/// five writable, aligned u64 values disjoint from the input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_smart_turn_timed(
    pcm: *const i16,
    count: usize,
    stages: *mut u64,
) -> f32 {
    if pcm.is_null()
        || !pcm.is_aligned()
        || count == 0
        || count > features::SAMPLES
        || stages.is_null()
        || !stages.is_aligned()
    {
        return -1.;
    }
    let mut clock = Timer {
        last: Some(Instant::now()),
        ..Default::default()
    };
    let score = timed_prediction(
        unsafe { std::slice::from_raw_parts(pcm, count) },
        &mut clock,
    );
    unsafe {
        stages.cast::<[u64; 5]>().write(clock.elapsed);
    }
    score.unwrap_or(-1.)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_tables_match_original_kernel() {
        let m = Model::new();
        for (b, lut) in m.ff_luts.iter().enumerate() {
            let q = &m.ranges[4 + 16 * b..];
            for (channel, &bias) in m.blocks[b].up.bias.iter().enumerate() {
                for i in 0..256 {
                    let mut x = [(i as f32 - q[13].zero) * q[13].scale + bias];
                    gelu(&mut x);
                    assert_eq!(
                        q[14].code(x[0]) + q[14].zero,
                        lut.codes[lut.offsets[channel] + i] as f32
                    );
                }
            }
        }
        for i in 0..256 {
            let mut x = [(i as f32 - m.ranges[1].zero) * m.ranges[1].scale];
            gelu(&mut x);
            assert_eq!(
                m.ranges[2].code(x[0]) + m.ranges[2].zero,
                m.conv_lut.codes[i] as f32
            );
        }
    }

    #[test]
    fn reject_empty_and_oversized_ffi_input() {
        assert!(predict(&[]).is_none());
        let large = vec![0_i16; features::SAMPLES + 1];
        unsafe {
            assert_eq!(phonon_smart_turn(std::ptr::null(), 10), -1.);
            assert_eq!(phonon_smart_turn(large.as_ptr(), 0), -1.);
            assert_eq!(phonon_smart_turn(large.as_ptr(), large.len()), -1.);
        }
    }

    #[test]
    fn feature_window_ends_at_most_recent_sample() {
        let mut x = vec![0; features::SAMPLES];
        let samples = [-1024, 22, 67, 30, 49];
        x[features::SAMPLES - samples.len()..].copy_from_slice(&samples);
        let short = features::extract(&samples);
        assert_eq!(short, features::extract(&x));
        x.insert(0, i16::MAX);
        assert_eq!(short, features::extract(&x));
        assert_eq!(short.len(), 800 * 80);
    }

    #[test]
    fn quantization_saturates_and_rounds_ties_to_even() {
        let q = Range {
            scale: 0.25,
            zero: 50.,
        };
        assert_eq!(q.code(0.125), 0.);
        assert_eq!(q.code(0.375), 2.);
        assert_eq!(q.code(-0.375), -2.);
        assert_eq!(q.code(1000.), 205.);
        assert_eq!(q.code(-1000.), -50.);
    }

    #[test]
    fn repeated_utterance_has_no_carry_over() {
        let sample = vec![0_i16; 16000];
        let a = predict(&sample).unwrap();
        let _ = predict(&[100, -200, 300]).unwrap();
        assert_eq!(a, predict(&sample).unwrap());
        // Silence itself can score highly, so require VAD before calling.
        assert!((0.98..0.99).contains(&a));
    }
}
