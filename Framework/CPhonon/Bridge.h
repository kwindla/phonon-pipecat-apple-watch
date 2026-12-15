#import <objc/runtime.h>
#import <AVFAudio/AVFAudio.h>
#include <mach/mach_time.h>
#include <stdatomic.h>
#include <os/lock.h>

typedef struct {
    double load_ms, first_ms, synthesis_ms, audio_seconds, voice_ms, onset_ms;
    int32_t cached;
} Metrics;
char *phonon_render(const char *dir, const char *voice, const char *text,
                    const char *output, Metrics *metrics,
                    bool (*feed)(void *, const float *, size_t), void *ctx);
void phonon_free(char *error);
#include <mach/mach.h>
// Apple's physical footprint excludes many clean shared pages counted in RSS.
static inline double peak_footprint_mib(void) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    kern_return_t status = task_info(mach_task_self(), TASK_VM_INFO,
                                     (task_info_t)&info, &count);
    if (status != KERN_SUCCESS || count < TASK_VM_INFO_REV3_COUNT) return 0;
    return info.ledger_phys_footprint_peak / 1048576.0;
}

// Single writer, single audio reader. The 30s limit matches the Rust guard.
// A linear queue avoids wraparound and blocking the decoder on an audio callback.
typedef struct {
    _Atomic uint32_t written, readPos, starved, boundary;
    _Atomic bool done, cancelled, committed, workerFinished, rejectedOnCancel, overflow, routePending;
    uint64_t start, dispatched, firstCallback, ready[512], firstRender, firstHost, lastRender;
    uint32_t offsets[512], count, firstOffset;
    // Written only by the source callback. Read after engine.stop().
    double expectedSample;
    uint32_t callbacks, missingTimes, discontinuities, minBlock, maxBlock;
    bool previousTimeValid, boostSpeaker, loudSpeech;
    // Used by the producer and pre-playback route setup only. Never by speech_pull.
    bool resolveGain;
    os_unfair_lock gainLock;
    float pcm[];
} SpeechQueue;

static inline SpeechQueue *speech_init(void *p) {
    SpeechQueue *q = p;
    q->gainLock = (os_unfair_lock)OS_UNFAIR_LOCK_INIT;
    q->start = mach_absolute_time();
    return q;
}
static inline double elapsed_ms(SpeechQueue *q, uint64_t t) {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return t ? (double)((int64_t)t - (int64_t)q->start) * info.numer / info.denom / 1e6 : -1;
}
static inline void speech_finish_worker(SpeechQueue *q) { atomic_store(&q->workerFinished,true); }
static inline bool speech_worker_finished(SpeechQueue *q) { return atomic_load(&q->workerFinished); }
static inline double speech_since(uint64_t start) {
    mach_timebase_info_data_t info;
    mach_timebase_info(&info);
    return (mach_absolute_time()-start)*((double)info.numer/info.denom/1e6);
}
static inline void speech_commit(SpeechQueue *q) {
    q->start = mach_absolute_time();
    atomic_store(&q->committed,true);
}
static inline bool speech_committed(SpeechQueue *q) { return atomic_load(&q->committed); }
static inline double speech_ms(SpeechQueue *q) { return elapsed_ms(q,mach_absolute_time()); }
static inline double ready_ms(SpeechQueue *q,int i) { return elapsed_ms(q,q->ready[i]); }
static inline uint32_t offset_frames(SpeechQueue *q,int i) { return q->offsets[i]; }
static inline void speech_cancel(SpeechQueue *q) { atomic_store(&q->cancelled,true); }
static inline uint32_t queued_frames(SpeechQueue *q) { return atomic_load(&q->written); }
// Acquire the published prefix. The producer only appends beyond this range.
static inline bool speech_copy_slice(SpeechQueue *q, float *out, uint32_t start, uint32_t count) {
    if (atomic_load(&q->routePending)) return false;
    uint32_t limit = atomic_load_explicit(&q->written, memory_order_acquire);
    if (!count || start > limit || count > limit - start ||
        atomic_load(&q->cancelled) || atomic_load(&q->overflow)) return false;
    memcpy(out, q->pcm + start, sizeof(float) * count);
    return true;
}
// The first chunk's timestamp is immutable after publication. Read just
// that field, without copying the rest of the still-active queue.
static inline uint64_t speech_first_pcm_host(SpeechQueue *q) {
    return atomic_load_explicit(&q->written, memory_order_acquire) ? q->ready[0] : 0;
}
// firstHost and firstRender become immutable before the first readPos publish.
static inline uint64_t speech_first_playout_host(SpeechQueue *q) {
    if (!atomic_load_explicit(&q->readPos, memory_order_acquire)) return 0;
    return q->firstHost ? q->firstHost : q->firstRender;
}
static inline uint32_t read_frames(SpeechQueue *q) { return atomic_load(&q->readPos); }
static inline uint32_t empty_frames(SpeechQueue *q) { return atomic_load(&q->starved); }
static inline void speech_skip(SpeechQueue *q) { atomic_store(&q->done,true); }
static inline bool speech_done(SpeechQueue *q) { return atomic_load(&q->done); }

static inline bool speech_rejected(SpeechQueue *q) { return atomic_load(&q->rejectedOnCancel); }
static inline bool speech_overflow(SpeechQueue *q) { return atomic_load(&q->overflow); }
// Set before launching the producer. No level processing on the render thread.
static inline void speech_enable_boost(SpeechQueue *q) { q->boostSpeaker = true; }
static inline float speech_boost_sample(float sample) {
    // 2x gain below the knee. Smoothly approach 0.89 without clipping peaks.
    if (!isfinite(sample)) return 0;
    float x = 2.0f * fabsf(sample);
    if (x <= 0.60f) return 2.0f * sample;
    return copysignf(0.89f - (0.29f * 0.29f) / (x - 0.31f), sample);
}
// Phonon Chat selects this mode only for the active Watch speaker.
// 12 dB below the knee, continuous slope, <0.94 full scale at peaks.
static inline void speech_hold_for_route(SpeechQueue *q, bool hold) {
    atomic_store(&q->routePending, hold);
}
// Set before the producer starts. No renderer may read until the route is resolved.
static inline void speech_prepare_gain(SpeechQueue *q) {
    q->resolveGain = true;
    speech_hold_for_route(q,true);
}
static inline float speech_loud_sample(float sample) {
    if (!isfinite(sample)) return 0;
    float x = 4.0f * fabsf(sample);
    if (x <= 0.57f) return 4.0f * sample;
    return copysignf(0.94f - (0.37f * 0.37f) / (x - 0.20f), sample);
}
// Called once before connecting the audio source. Process the already generated
// prefix under the producer lock. Future chunks are transformed as they arrive.
static inline void speech_enable_loud_speech(SpeechQueue *q) {
    if (q->resolveGain && !atomic_load(&q->routePending)) return;
    os_unfair_lock_lock(&q->gainLock);
    if (!q->loudSpeech) {
        uint32_t n = atomic_load(&q->written);
        for (uint32_t i=0; i<n; ++i) q->pcm[i] = speech_loud_sample(q->pcm[i]);
        q->loudSpeech = true;
    }
    os_unfair_lock_unlock(&q->gainLock);
}
static inline bool speech_feed(void *ctx, const float *samples, size_t n) {
    SpeechQueue *q = ctx;
    uint32_t w = atomic_load(&q->written);
    if (atomic_load(&q->cancelled)) {
        atomic_store(&q->rejectedOnCancel,true);
        return false;
    }
    if (!n) return true;
    if (n > 720000 - w) {
        atomic_store(&q->overflow,true);
        return false;
    }
    if (q->count < 512) {
        q->offsets[q->count] = w;
        q->ready[q->count++] = mach_absolute_time();
    }
    if (q->resolveGain) os_unfair_lock_lock(&q->gainLock);
    if (q->loudSpeech) {
        for (size_t i=0; i<n; ++i) q->pcm[w+i] = speech_loud_sample(samples[i]);
    } else if (q->boostSpeaker) {
        for (size_t i=0; i<n; ++i) q->pcm[w+i] = speech_boost_sample(samples[i]);
    } else {
        memcpy(q->pcm+w,samples,n*sizeof(float));
    }
    atomic_store(&q->written,w+n);
    if (q->resolveGain) os_unfair_lock_unlock(&q->gainLock);
    return true;
}

static inline char *synthesize(SpeechQueue *q,const char *dir,const char *voice,
                              const char *text,const char *output,Metrics *metrics) {
    q->dispatched = mach_absolute_time();
    char *err=phonon_render(dir,voice,text,output,metrics,speech_feed,q);
    atomic_store(&q->done,true);
    return err;
}

// Immutable slots, populated before connecting the graph. The render thread
// alone advances the index. A segment can begin partway through a render block.
enum { SpeechTurnLimit = 4 };
typedef struct {
    SpeechQueue *slots[SpeechTurnLimit];
    uint32_t count, index, lead;
} SpeechTurn;

static inline uint32_t speech_pull(SpeechTurn *turn, uint64_t host, uint32_t frames, float *out) {
    uint32_t filled = 0;
    while (filled < frames && turn->index < turn->count) {
        SpeechQueue *q = turn->slots[turn->index];
        if (atomic_load(&q->cancelled) || atomic_load(&q->routePending)) break;
        uint32_t r = atomic_load(&q->readPos);
        bool done = atomic_load(&q->done);
        uint32_t w = atomic_load(&q->written);
        if (!q->firstCallback) q->firstCallback = mach_absolute_time();
        if (done && r == w) {
            turn->index++;
            continue;
        }
        if (r == w || (!r && !done && w < turn->lead)) {
            if (r) atomic_fetch_add(&q->starved,frames-filled);
            else if (turn->index) atomic_fetch_add(&q->boundary,frames-filled);
            break;
        }
        uint32_t n = MIN(frames-filled, w-r);
        if (!r) {
            q->firstRender = mach_absolute_time();
            q->firstHost = host;
            q->firstOffset = filled;
        }
        q->lastRender = mach_absolute_time();
        memcpy(out+filled,q->pcm+r,sizeof(float)*n);
        filled += n;
        atomic_store(&q->readPos,r+n);
    }
    if (filled < frames) memset(out+filled,0,(frames-filled)*sizeof(float));
    return filled;
}

static inline void speech_timing(SpeechQueue *q, bool valid, double sample, uint32_t frames) {
    if (!q->callbacks || frames < q->minBlock) q->minBlock = frames;
    if (frames > q->maxBlock) q->maxBlock = frames;
    ++q->callbacks;
    if (!valid) {
        ++q->missingTimes;
    } else {
        if (q->previousTimeValid && fabs(sample - q->expectedSample) >= 0.5)
            ++q->discontinuities;
        q->expectedSample = sample + frames;
    }
    q->previousTimeValid = valid;
}

// One duplex engine for the foreground conversation. Publish only complete
// sets of pointers. The producer retains their storage through unpublish.
// The render thread never waits, allocates, takes locks or calls Swift.
#include <sched.h>
typedef struct {
    _Atomic bool enabled;
    _Atomic uint32_t readers;
    SpeechTurn turn;
} SpeechBus;

static inline size_t speech_bus_size(void) { return sizeof(SpeechBus); }

static inline void speech_bus_clear(void *ptr) {
    SpeechBus *bus = ptr;
    atomic_store(&bus->enabled, false);
    // Only on the control side. A reader that observed enabled owns a
    // reference until its one render quantum finishes (sequential consistency).
    while (atomic_load(&bus->readers)) sched_yield();
    bus->turn = (SpeechTurn){0};
}

static inline bool speech_bus_publish(void *ptr, NSArray<NSMutableData *> *buffers, uint32_t lead) {
    SpeechBus *bus = ptr;
    if (atomic_load(&bus->enabled) || !buffers.count || buffers.count > SpeechTurnLimit) return false;
    bus->turn = (SpeechTurn){.count = (uint32_t)buffers.count, .lead = lead};
    for (uint32_t i=0; i<bus->turn.count; i++) bus->turn.slots[i] = buffers[i].mutableBytes;
    atomic_store(&bus->enabled,true);
    return true;
}

static inline uint32_t speech_bus_pull(SpeechBus *bus, uint64_t host, bool valid, double sample,
                                       uint32_t frames, float *out) {
    uint32_t filled = 0;
    atomic_fetch_add(&bus->readers,1);
    if (atomic_load(&bus->enabled)) {
        speech_timing(bus->turn.slots[0],valid,sample,frames);
        filled = speech_pull(&bus->turn,host,frames,out);
    } else {
        memset(out,0,frames*sizeof(float));
    }
    atomic_fetch_sub(&bus->readers,1);
    return filled;
}

static inline AVAudioSourceNode *speech_bus_node(NSMutableData *owner, AVAudioFormat *format) {
    if (owner.length != sizeof(SpeechBus)) return nil;
    SpeechBus *bus = owner.mutableBytes;
    AVAudioSourceNode *node = [[AVAudioSourceNode alloc] initWithFormat:format renderBlock:
        ^OSStatus(BOOL *silence,const AudioTimeStamp *stamp,AVAudioFrameCount frames,AudioBufferList *buf) {
            float *out = buf->mBuffers[0].mData;
            if (!out || buf->mBuffers[0].mDataByteSize < frames*sizeof(float)) return -50;
            uint64_t host = (stamp->mFlags & kAudioTimeStampHostTimeValid) ? stamp->mHostTime : 0;
            bool valid = (stamp->mFlags & kAudioTimeStampSampleTimeValid) && isfinite(stamp->mSampleTime);
            *silence = speech_bus_pull(bus,host,valid,valid ? stamp->mSampleTime : 0,frames,out)==0;
            return 0;
        }];
    objc_setAssociatedObject(node,@selector(mutableBytes),owner,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return node;
}

static inline AVAudioSourceNode *speech_source(NSArray<NSMutableData *> *storage,
                                              AVAudioFormat *format, uint32_t lead) {
    if (!storage.count || storage.count > SpeechTurnLimit) return nil;
    __block SpeechTurn turn = {.count = (uint32_t)storage.count, .lead = lead};
    for (uint32_t i = 0; i < turn.count; i++) turn.slots[i] = storage[i].mutableBytes;
    AVAudioSourceNode *node = [[AVAudioSourceNode alloc] initWithFormat:format renderBlock:
        ^OSStatus(BOOL *silence,const AudioTimeStamp *stamp,AVAudioFrameCount frames,AudioBufferList *buf) {
            float *out = buf->mBuffers[0].mData;
            if (!out || buf->mBuffers[0].mDataByteSize < frames*sizeof(float)) return -50;
            uint64_t host = (stamp->mFlags & kAudioTimeStampHostTimeValid) ? stamp->mHostTime : 0;
            bool valid = (stamp->mFlags & kAudioTimeStampSampleTimeValid) && isfinite(stamp->mSampleTime);
            speech_timing(turn.slots[0],valid,valid ? stamp->mSampleTime : 0,frames);
            *silence = speech_pull(&turn,host,frames,out)==0;
            return 0;
        }];
    objc_setAssociatedObject(node, @selector(mutableBytes), storage, OBJC_ASSOCIATION_RETAIN_NONATOMIC);
    return node;
}
static inline double boundary_ms(SpeechQueue *q) { return atomic_load(&q->boundary)/24.0; }
static inline double dispatch_ms(SpeechQueue *q) { return elapsed_ms(q,q->dispatched); }
static inline size_t speech_bytes(void) { return sizeof(SpeechQueue)+720000*sizeof(float); }
static inline uint32_t chunk_count(SpeechQueue *q) { return q->count; }
static inline double render_ms(SpeechQueue *q) { return elapsed_ms(q,q->firstRender); }
static inline double host_ms(SpeechQueue *q) { return q->firstHost ? elapsed_ms(q,q->firstHost)+q->firstOffset/24.0 : -1; }
static inline double last_ms(SpeechQueue *q) { return elapsed_ms(q,q->lastRender); }
static inline double callback_ms(SpeechQueue *q) { return elapsed_ms(q,q->firstCallback); }
