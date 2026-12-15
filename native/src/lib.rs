//! Keep just the selected voice primed. One request at a time, with a synchronous
//! PCM consumer that can cancel by returning false. No playback on Rust threads.
use ptts::checkpoint::{Checkpoint, ResolveOptions};
use ptts::preprocess::Lang;
use ptts::synth::{DeviceKind, Quant, Session, SpeechOptions};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::{Mutex, Once};
use std::time::Instant;

#[repr(C)]
#[derive(Default)]
pub struct Metrics {
    load_ms: f64,
    first_ms: f64,
    synthesis_ms: f64,
    audio_seconds: f64,
    voice_ms: f64,
    onset_ms: f64,
    cached: i32,
}
type Consumer = unsafe extern "C" fn(*mut c_void, *const f32, usize) -> bool;
type Failure = Box<dyn std::error::Error>;
static INIT: Once = Once::new();
static CACHE: Mutex<Option<(String, String, Session)>> = Mutex::new(None);

fn prime(dir: &str, voice: &str) -> Result<Session, Failure> {
    INIT.call_once(|| xn::set_num_threads(1));
    let checkpoint = Checkpoint::locate(
        dir,
        ResolveOptions {
            quant: Quant::Q80,
            weights: None,
        },
    )?;
    let mut builder = checkpoint
        .builder(Lang::En)
        .device(DeviceKind::Cpu)
        .temperature(0.3)
        .seed(4242424242424242);
    if !voice.is_empty() {
        builder = builder.condition("voice_name", voice);
    }
    let mut tts = builder.build()?;
    checkpoint.register_voices(&mut tts);
    Ok(tts.session_default(&SpeechOptions::default())?)
}

fn render(
    dir: &str,
    voice: &str,
    text: &str,
    output: &str,
    feed: Consumer,
    ctx: *mut c_void,
) -> Result<Metrics, Failure> {
    let start = Instant::now();
    let mut cache = CACHE
        .lock()
        .map_err(|_| "Restart the app to reset the model")?;
    let warm = matches!(cache.as_ref(),Some((d,v,_)) if d==dir && v==voice);
    if !warm {
        cache.take();
        *cache = Some((dir.to_owned(), voice.to_owned(), prime(dir, voice)?));
    }
    let session = &cache.as_ref().unwrap().2;
    let sr = session.sample_rate();
    if sr != 24000 {
        return Err("Expected 24 kHz PCM".into());
    }
    let loaded = Instant::now();
    let mut m = Metrics {
        load_ms: loaded.duration_since(start).as_secs_f64() * 1000.,
        cached: warm as i32,
        ..Default::default()
    };
    // An empty internal request primes the session without speaking.
    if text.is_empty() {
        return Ok(m);
    }
    if !output.is_empty() {
        return Err("File output is disabled".into());
    }
    let mut frames = 0;
    for chunk in session.stream(text)? {
        let chunk = chunk?;
        if chunk.is_empty() {
            continue;
        }
        let ready = loaded.elapsed().as_secs_f64() * 1000.;
        if frames == 0 {
            m.first_ms = ready;
        }
        if frames + chunk.len() > 30 * sr as usize {
            return Err("Use a shorter phrase".into());
        }
        if !chunk.iter().all(|v| v.is_finite()) {
            return Err("Invalid PCM".into());
        }
        if !unsafe { feed(ctx, chunk.as_ptr(), chunk.len()) } {
            return Err("Stopped".into());
        }
        // First 10 ms window above -40 dBFS RMS is a signal proxy, not an acoustic measurement.
        if m.voice_ms == 0. {
            if let Some(i) = chunk
                .chunks_exact(240)
                .position(|w| w.iter().map(|x| x * x).sum::<f32>() > 0.024)
            {
                m.voice_ms = ready;
                m.onset_ms = (frames + i * 240) as f64 / 24.;
            }
        }
        frames += chunk.len();
    }
    m.synthesis_ms = loaded.elapsed().as_secs_f64() * 1000.;
    m.audio_seconds = frames as f64 / sr as f64;
    if frames == 0 {
        return Err("No PCM generated".into());
    }
    // Signal detection is diagnostic. A quiet utterance may already be playing.
    if m.voice_ms == 0. {
        m.voice_ms = -1.;
        m.onset_ms = -1.;
    }
    Ok(m)
}

/// # Safety
/// Four valid strings, a writable metrics pointer and a synchronous callback whose
/// context lives until the call returns. The PCM slice expires on callback return.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_render(
    dir: *const c_char,
    voice: *const c_char,
    text: *const c_char,
    output: *const c_char,
    metrics: *mut Metrics,
    feed: Consumer,
    ctx: *mut c_void,
) -> *mut c_char {
    if [dir, voice, text, output].iter().any(|p| p.is_null())
        || metrics.is_null()
        || !metrics.is_aligned()
    {
        return CString::new("Invalid render arguments").unwrap().into_raw();
    }
    let result = std::panic::catch_unwind(|| {
        let [dir, voice, text, output] =
            [dir, voice, text, output].map(|p| unsafe { CStr::from_ptr(p) }.to_string_lossy());
        render(&dir, &voice, &text, &output, feed, ctx).map_err(|e| e.to_string())
    })
    .unwrap_or_else(|_| Err("Phonon internal error".into()));
    match result {
        Ok(value) => {
            unsafe { *metrics = value };
            std::ptr::null_mut()
        }
        Err(msg) => CString::new(msg.replace('\0', " ")).unwrap().into_raw(),
    }
}
/// # Safety
/// Pass an error returned by phonon_render exactly once.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn phonon_free(error: *mut c_char) {
    if !error.is_null() {
        drop(unsafe { CString::from_raw(error) });
    }
}
