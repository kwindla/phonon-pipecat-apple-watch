//! The 16 kHz Silero VAD CPU graph. One recurrent state per microphone stream.
//! No filesystem, allocator or shared mutable model state in the hot path.
use std::sync::OnceLock;

pub const FRAME: usize = 512;
#[repr(align(4))]
struct Aligned([u8; 1238532]);
static WEIGHTS: Aligned = Aligned(*include_bytes!("../../../.build/silero/silero16.bin"));

#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemv(
        layout: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        incx: i32,
        beta: f32,
        y: *mut f32,
        incy: i32,
    );
}

struct Linear {
    weights: &'static [f32],
    bias: &'static [f32],
}

impl Linear {
    fn project(&self, x: &[f32], y: &mut [f32]) {
        assert_eq!(self.weights.len(), x.len() * y.len());
        let n = x.len() as i32;
        // SAFETY: fixed, row-major [y.len(), x.len()] matrix; positive
        // unit strides. Rust slices keep output distinct from both inputs.
        unsafe {
            cblas_sgemv(
                101,
                111,
                y.len() as i32,
                n,
                1.,
                self.weights.as_ptr(),
                n,
                x.as_ptr(),
                1,
                0.,
                y.as_mut_ptr(),
                1,
            );
        }
        for (v, b) in y.iter_mut().zip(self.bias) {
            *v += b;
        }
    }

    // 3-tap zero-padded Conv1d. Activations are time-major; the trained
    // weight layout expects adjacent samples for each input channel.
    fn conv(&self, x: &[f32], y: &mut [f32], stride: usize) {
        let cout = self.bias.len();
        let cin = self.weights.len() / cout / 3;
        let frames = x.len() / cin;
        assert_eq!(y.len(), frames.div_ceil(stride) * cout);
        let mut column = [0.; 129 * 3];
        for (i, row) in y.chunks_exact_mut(cout).enumerate() {
            let t = i * stride;
            for c in 0..cin {
                column[3 * c] = if t == 0 { 0. } else { x[(t - 1) * cin + c] };
                column[3 * c + 1] = x[t * cin + c];
                column[3 * c + 2] = if t + 1 == frames {
                    0.
                } else {
                    x[(t + 1) * cin + c]
                };
            }
            self.project(&column[..3 * cin], row);
            for v in row {
                *v = v.max(0.);
            }
        }
    }
}

struct Model {
    basis: Linear,
    encoder: [Linear; 4],
    input: Linear,
    recurrent: Linear,
    classifier: Linear,
}

fn model() -> &'static Model {
    static MODEL: OnceLock<Model> = OnceLock::new();
    MODEL.get_or_init(|| {
        // SAFETY: Aligned provides f32 alignment; bytes are static, never
        // mutated and packed by pack.py as finite little-endian f32 values.
        #[cfg(not(target_endian = "little"))]
        compile_error!("Requires little-endian storage");
        let weights = unsafe {
            std::slice::from_raw_parts(WEIGHTS.0.as_ptr().cast::<f32>(), WEIGHTS.0.len() / 4)
        };
        let mut left = weights;
        let mut take = |n| {
            let (data, rest) = left.split_at(n);
            left = rest;
            data
        };
        let basis = Linear {
            weights: take(258 * 256),
            bias: &[],
        };
        let mut linear = |width, out| Linear {
            weights: take(width * out),
            bias: take(out),
        };
        let encoder = [
            linear(129 * 3, 128),
            linear(128 * 3, 64),
            linear(64 * 3, 64),
            linear(64 * 3, 128),
        ];
        let result = Model {
            basis,
            encoder,
            input: linear(128, 512),
            recurrent: linear(128, 512),
            classifier: linear(128, 1),
        };
        assert!(left.is_empty());
        result
    })
}

fn sigmoid(v: f32) -> f32 {
    1. / (1. + (-v).exp())
}

pub struct Silero {
    context: [f32; 64],
    h: [f32; 128],
    c: [f32; 128],
}

impl Default for Silero {
    fn default() -> Self {
        Self {
            context: [0.; 64],
            h: [0.; 128],
            c: [0.; 128],
        }
    }
}

impl Silero {
    pub fn reset(&mut self) {
        *self = Self::default();
    }
    pub fn predict(&mut self, pcm: &[i16; FRAME]) -> f32 {
        let m = model();
        let mut x = [0.; 640];
        x[..64].copy_from_slice(&self.context);
        for (v, &sample) in x[64..576].iter_mut().zip(pcm) {
            *v = sample as f32 / 32768.;
        }
        self.context.copy_from_slice(&x[512..576]);
        // ONNX reflect padding excludes the last sample at the boundary.
        for i in 0..64 {
            x[576 + i] = x[574 - i];
        }
        let mut spectrum = [0.; 4 * 129];
        for (t, row) in spectrum.chunks_exact_mut(129).enumerate() {
            let mut z = [0.; 258];
            m.basis.project(&x[128 * t..128 * t + 256], &mut z);
            for i in 0..129 {
                row[i] = (z[i] * z[i] + z[129 + i] * z[129 + i]).sqrt();
            }
        }
        let mut a = [0.; 4 * 128];
        let mut b = [0.; 2 * 64];
        let mut c = [0.; 64];
        let mut d = [0.; 128];
        m.encoder[0].conv(&spectrum, &mut a, 1);
        m.encoder[1].conv(&a, &mut b, 2);
        m.encoder[2].conv(&b, &mut c, 2);
        m.encoder[3].conv(&c, &mut d, 1);
        let mut gates = [0.; 512];
        let mut state = [0.; 512];
        m.input.project(&d, &mut gates);
        m.recurrent.project(&self.h, &mut state);
        for (g, s) in gates.iter_mut().zip(state) {
            *g += s;
        }
        // The raw trained matrices are in PyTorch i,f,g,o order, before
        // ONNX's slice/concat reordering to i,o,f,c.
        for i in 0..128 {
            self.c[i] =
                sigmoid(gates[128 + i]) * self.c[i] + sigmoid(gates[i]) * gates[256 + i].tanh();
            self.h[i] = sigmoid(gates[384 + i]) * self.c[i].tanh();
            d[i] = self.h[i].max(0.);
        }
        let mut y = [0.];
        m.classifier.project(&d, &mut y);
        sigmoid(y[0])
    }
}

pub mod gate;
use gate::{CallVad, ResultRow};

pub enum Stream {
    Raw(Box<Silero>),
    Call(Box<CallVad>),
}

#[unsafe(no_mangle)]
pub extern "C" fn phonon_vad_create(call_mode: bool) -> *mut Stream {
    let stream = if call_mode {
        Stream::Call(Box::default())
    } else {
        Stream::Raw(Box::default())
    };
    Box::into_raw(Box::new(stream))
}

/// # Safety
/// Pass an exclusive live handle from phonon_vad_create.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_vad_reset(stream: *mut Stream) {
    if let Some(s) = unsafe { stream.as_mut() } {
        match s {
            Stream::Call(g) => **g = CallVad::default(),
            Stream::Raw(m) => m.reset(),
        }
    }
}

/// # Safety
/// Caller holds a live, exclusively owned stream for the duration of this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_vad_quiet_samples(stream: *const Stream) -> u32 {
    match unsafe { stream.as_ref() } {
        Some(Stream::Call(m)) => m.quiet_samples,
        _ => 0,
    }
}

/// # Safety
/// Pass a live, exclusively owned handle once, or null.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_vad_destroy(stream: *mut Stream) {
    if !stream.is_null() {
        drop(unsafe { Box::from_raw(stream) });
    }
}

/// # Safety
/// Requires an exclusive live stream, count readable mono i16 samples,
/// and writable, nonoverlapping storage for the result. All are caller-owned.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_vad_process(
    stream: *mut Stream,
    pcm: *const i16,
    count: usize,
    out: *mut ResultRow,
) -> bool {
    if stream.is_null() || pcm.is_null() || !pcm.is_aligned() || out.is_null() || !out.is_aligned()
    {
        return false;
    }
    let row = match unsafe { &mut *stream } {
        Stream::Raw(m) if count == FRAME => {
            let p = m.predict(unsafe { &*pcm.cast::<[i16; FRAME]>() });
            ResultRow {
                scores: [p, 0., 0.],
                count: 1,
                ..ResultRow::default()
            }
        }
        Stream::Call(m) if count == gate::BATCH => {
            m.process(unsafe { &*pcm.cast::<[i16; gate::BATCH]>() })
        }
        _ => return false,
    };
    if !row.scores.iter().all(|p| (0.0..=1.).contains(p)) || !row.volume.is_finite() {
        return false;
    }
    unsafe {
        out.write(row);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_contexts_and_reset() {
        let mut a = Silero::default();
        let mut b = Silero::default();
        let samples = std::array::from_fn(|i| ((i as f32 * 0.12).sin() * 17000.) as i16);
        let first = a.predict(&samples);
        let second = a.predict(&samples);
        assert_ne!(first, second);
        assert_eq!(first, b.predict(&samples));
        a.reset();
        assert_eq!(first, a.predict(&samples));
        assert_eq!(second, b.predict(&samples));
    }

    #[test]
    fn reblocking_and_quiet_reset() {
        let mut call = CallVad::default();
        let mut resets = 0;
        for i in 0..52 {
            let row = call.process(&[0; gate::BATCH]);
            assert_eq!(row.count, 2 + i % 2);
            assert_eq!(row.volume, 0.);
            assert_eq!(row.state, 0);
            resets += row.resets;
        }
        assert_eq!(resets, 2);
    }

    #[test]
    fn malformed_frame_does_not_advance_state() {
        let h = phonon_vad_create(true);
        let mut row = ResultRow::default();
        let audio = [i16::MIN; gate::BATCH];
        unsafe {
            assert!(!phonon_vad_process(h, audio.as_ptr(), FRAME, &mut row));
            assert!(!phonon_vad_process(
                h,
                std::ptr::null(),
                gate::BATCH,
                &mut row
            ));
            assert!(phonon_vad_process(h, audio.as_ptr(), gate::BATCH, &mut row));
            assert_eq!(row.count, 2);
            let scores = row.scores;
            phonon_vad_reset(h);
            assert!(phonon_vad_process(h, audio.as_ptr(), gate::BATCH, &mut row));
            assert_eq!(row.scores, scores);
            phonon_vad_destroy(h);
        }
    }
}
