// xcrun clang -fobjc-arc -fblocks -framework Foundation -framework AVFAudio tests/render.m -o .build/render && .build/render
#import "../Framework/CPhonon/Bridge.h"
#include <assert.h>

int main(void) {
    SpeechQueue *a = speech_init(calloc(1, speech_bytes()));
    SpeechQueue *b = speech_init(calloc(1, speech_bytes()));
    SpeechTurn turn = {.slots = {a,b}, .count = 2, .lead = 3};
    float block[4], source[] = {1,2,3,4};
    speech_commit(a);
    assert(speech_first_pcm_host(a)==0);
    assert(speech_feed(a,source,0) && !a->count);
    assert(speech_feed(a,source,2));
    uint64_t firstPCM = speech_first_pcm_host(a);
    assert(firstPCM && firstPCM == a->ready[0]);
    assert(speech_copy_slice(a,block,1,1) && block[0]==2);
    assert(!speech_copy_slice(a,block,1,2));
    assert(!speech_copy_slice(a,block,UINT32_MAX,2));
    assert(!speech_copy_slice(a,block,1,UINT32_MAX));
    assert(!speech_pull(&turn,0,4,block) && !read_frames(a));
    assert(!empty_frames(a) && !block[0]);
    assert(speech_feed(a,source+2,1));
    assert(speech_pull(&turn,0,4,block)==3);
    assert(empty_frames(a)==1 && !block[3]);
    assert(speech_feed(a,source+3,1));
    assert(speech_first_pcm_host(a)==firstPCM);
    atomic_store(&a->done,true);
    speech_commit(b);
    assert(speech_feed(b,source,2));
    atomic_store(&b->done,true);
    assert(speech_pull(&turn,123,4,block)==3);
    assert(block[0]==4 && block[1]==1 && block[2]==2 && !block[3]);
    assert(b->firstOffset==1 && b->firstHost==123 && !boundary_ms(b));
    assert(!speech_pull(&turn,0,4,block) && !empty_frames(b));
    free(b);
    b = speech_init(calloc(1,speech_bytes()));
    turn.slots[1] = b;
    turn.index = 0;
    assert(!speech_pull(&turn,0,4,block) && atomic_load(&b->boundary)==4);
    assert(speech_feed(b,source,4));
    speech_cancel(b);
    assert(!speech_copy_slice(b,block,0,1));
    assert(!speech_pull(&turn,0,4,block) && !read_frames(b));
    assert(!speech_feed(b,source,1));
    speech_timing(a,true,100,256);
    speech_timing(a,true,356,512);
    assert(!a->discontinuities);
    speech_timing(a,true,869,128);
    speech_timing(a,false,0,128);
    speech_timing(a,true,10,256);
    assert(a->discontinuities==1 && a->missingTimes==1 && a->callbacks==5);
    assert(a->minBlock==128 && a->maxBlock==512);
    assert(speech_rejected(b) && !speech_overflow(b));
    assert(!speech_feed(a,source,SIZE_MAX));
    assert(!speech_copy_slice(a,block,0,1));
    assert(speech_overflow(a) && !speech_rejected(a));
    speech_skip(b);
    assert(speech_done(b));
    SpeechQueue *loud = speech_init(calloc(1, speech_bytes()));
    speech_enable_boost(loud);
    float levels[] = {0, 0.125f, -0.25f, 0.30f, 0.45f, -0.9f, 1, -2};
    assert(speech_feed(loud, levels, 8));
    assert(speech_copy_slice(loud,block,1,2) && block[0]==0.25f && block[1]==-0.5f);
    assert(loud->pcm[0] == 0 && loud->pcm[1] == 0.25f && loud->pcm[2] == -0.5f);
    for (int i=1; i<8; i++) {
        assert(fabsf(loud->pcm[i]) <= 0.89f);
        assert(fabsf(loud->pcm[i]) > fabsf(loud->pcm[i-1]));
        assert(loud->pcm[i] == -speech_boost_sample(-levels[i]));
    }
    free(loud);
    SpeechQueue *chat = speech_init(calloc(1, speech_bytes()));
    speech_prepare_gain(chat);
    assert(speech_feed(chat,levels,3));
    assert(chat->pcm[1]==.125f);
    assert(!speech_copy_slice(chat,block,0,3));
    speech_enable_loud_speech(chat);
    assert(speech_feed(chat,levels+3,5));
    speech_enable_loud_speech(chat);
    for (int i=0; i<8; i++) assert(chat->pcm[i]==speech_loud_sample(levels[i]));
    assert(chat->pcm[0]==0 && chat->pcm[1]==0.5f);
    for (int i=1; i<8; ++i) {
        assert(fabsf(chat->pcm[i]) < .94f);
        assert(fabsf(chat->pcm[i]) > fabsf(chat->pcm[i-1]));
        assert(chat->pcm[i] == -speech_loud_sample(-levels[i]));
    }
    assert(speech_loud_sample(NAN)==0 && speech_loud_sample(INFINITY)==0);
    assert(fabsf(speech_loud_sample(.1425f)-.57f)<1e-6);
    SpeechTurn pending = {.slots = {chat}, .count = 1, .lead = 1};
    assert(!speech_copy_slice(chat,block,0,3));
    assert(speech_pull(&pending,1,4,block)==0 && read_frames(chat)==0 && block[1]==0);
    speech_hold_for_route(chat,false);
    assert(speech_copy_slice(chat,block,0,3) && block[1]==.5f);
    assert(speech_pull(&pending,2,4,block)==4 && read_frames(chat)==4 && block[1]==.5f);
    speech_cancel(chat);
    assert(speech_pull(&pending,3,4,block)==0 && read_frames(chat)==4 && block[1]==0);
    free(chat);
    // Race route selection with the producer. The renderer never takes the lock.
    for (int trial=0; trial<32; ++trial) {
        SpeechQueue *q = speech_init(calloc(1, speech_bytes()));
        speech_prepare_gain(q);
        dispatch_apply(2,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^(size_t worker){
            if (worker) {
                if (trial % 2) speech_enable_loud_speech(q);
                speech_hold_for_route(q,false);
            } else {
                const float input[4] = {0.125f,0.125f,0.125f,0.125f};
                for(int i=0;i<512;++i) assert(speech_feed(q,input,4));
            }
        });
        assert(queued_frames(q)==2048);
        for(int i=0;i<2048;++i) assert(q->pcm[i] == (trial % 2 ? .5f : .125f));
        free(q);
    }
    free(a);
    free(b);
}
