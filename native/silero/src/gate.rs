//! Pipecat 1.18 CallSilero policy for Smart Turn. Use 80 ms batches to
//! match per-batch gain, reblocking and when state changes become visible.
use super::{FRAME, Silero};
pub const BATCH: usize = 1280;
const WINDOW: usize = 6400;
const QUIET: u32 = 0;
const STARTING: u32 = 1;
const SPEAKING: u32 = 2;
const STOPPING: u32 = 3;

#[derive(Default, Clone, Copy)]
#[repr(C)]
pub struct ResultRow {
    pub scores: [f32; 3],
    pub count: u32,
    pub state: u32,
    pub resets: u32,
    pub volume: f64,
}

pub struct CallVad {
    neural: Silero,
    loudness: [i16; WINDOW],
    fill: usize,
    volume: f64,
    pending: [i16; FRAME],
    used: usize,
    state: u32,
    streak: u32,
    low: u32,
    age: u32,
    pub quiet_samples: u32,
}

impl Default for CallVad {
    fn default() -> Self {
        Self {
            neural: Silero::default(),
            loudness: [0; WINDOW],
            fill: 0,
            volume: 0.,
            pending: [0; FRAME],
            used: 0,
            state: QUIET,
            streak: 0,
            low: 0,
            age: 0,
            quiet_samples: 0,
        }
    }
}

// 16 kHz K-weighting with the BS.1770 shelving and high-pass sections.
// Pipecat re-filters the latest 400 ms as one independent block per update.
fn loudness(samples: &[i16; WINDOW]) -> f64 {
    let (mut a, mut b, mut c, mut d) = (0., 0., 0., 0.);
    let mut energy = 0.;
    for &s in samples {
        let x = s as f64 / 32768.;
        let shelf = 1.4432952234913587 * x + a;
        a = -1.8315753812604594 * x + 1.1015337691069942 * shelf + b;
        b = 0.6816587574119699 * x - 0.3949123687498637 * shelf;
        let y = shelf + c;
        c = -2. * shelf + 1.9702895280044335 * y + d;
        d = shelf - 0.9705104905358434 * y;
        energy += y * y;
    }
    let lufs = -0.691 + 10. * (energy / WINDOW as f64).log10();
    if lufs < -70. {
        0.
    } else {
        // loudness 0.2 reports the midpoint of the occupied 0.1 LU bin.
        let level = ((lufs * 10.).floor() + 0.5) / 10.;
        ((level + 110.) / 100.).clamp(0., 1.)
    }
}

impl CallVad {
    fn frame(&mut self, result: &mut ResultRow) {
        let p = self.neural.predict(&self.pending);
        result.scores[result.count as usize] = p;
        result.count += 1;
        self.age = self.age.saturating_add(1);
        self.low = if p < 0.1 {
            self.low.saturating_add(1)
        } else {
            0
        };
        if self.age >= 63 && self.state == QUIET && self.low >= 5 {
            self.neural.reset();
            self.age = 0;
            result.resets += 1;
        }
        self.loudness.copy_within(FRAME.., 0);
        self.loudness[WINDOW - FRAME..].copy_from_slice(&self.pending);
        self.fill = (self.fill + FRAME).min(WINDOW);
        if self.fill == WINDOW {
            self.volume += 0.2 * (loudness(&self.loudness) - self.volume);
        }
        let speech = p >= 0.7 && self.volume >= 0.35;
        // Count evaluated frames only. The incomplete reblocking tail has
        // no VAD decision and cannot contribute to the model's quiet window.
        self.quiet_samples = if speech {
            0
        } else {
            self.quiet_samples.saturating_add(FRAME as u32)
        };
        (self.state, self.streak) = match (self.state, speech) {
            (QUIET, true) => (STARTING, 1),
            (STARTING, true) => (STARTING, self.streak + 1),
            (STARTING, false) => (QUIET, 0),
            (SPEAKING, false) => (STOPPING, 1),
            (STOPPING, false) => (STOPPING, self.streak + 1),
            (STOPPING, true) => (SPEAKING, 0),
            _ => (self.state, 0),
        };
    }

    pub fn process(&mut self, batch: &[i16; BATCH]) -> ResultRow {
        let mut row = ResultRow::default();
        let peak = batch.iter().map(|v| v.unsigned_abs() as i32).max().unwrap();
        let gain = (30000 / peak.max(1)).clamp(1, 16);
        for &s in batch {
            self.pending[self.used] = (s as i32 * gain) as i16;
            self.used += 1;
            if self.used == FRAME {
                self.frame(&mut row);
                self.used = 0;
            }
        }
        // Pipecat commits start/stop only after draining all whole frames
        // from the caller's batch. round(0.2 / 0.032) == 6 for both.
        if self.streak >= 6 {
            self.state = if self.state == STARTING {
                SPEAKING
            } else {
                QUIET
            };
            self.streak = 0;
        }
        row.state = self.state;
        row.volume = self.volume;
        row
    }
}
