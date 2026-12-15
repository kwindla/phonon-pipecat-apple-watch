// xcrun clang -fobjc-arc -fblocks -framework Foundation -framework AVFAudio tests/duplex.m -o .build/duplex && .build/duplex
#import "../Framework/CPhonon/Bridge.h"
#include <assert.h>

int main(void) {
    @autoreleasepool {
        NSMutableData *owner = [NSMutableData dataWithLength:speech_bus_size()];
        SpeechBus *bus = owner.mutableBytes;
        NSMutableData *a = [NSMutableData dataWithLength:speech_bytes()];
        NSMutableData *b = [NSMutableData dataWithLength:speech_bytes()];
        SpeechQueue *qa = speech_init(a.mutableBytes);
        SpeechQueue *qb = speech_init(b.mutableBytes);
        float output[4] = {1,1,1,1};
        float samples[] = {1,2,3,4,5,6,7,8};
        assert(!speech_bus_pull(bus,0,false,0,4,output) && output[0]==0);
        speech_commit(qa);
        speech_commit(qb);
        assert(speech_feed(qa,samples,8) && speech_feed(qb,samples+2,4));
        assert(speech_bus_publish(bus,@[a],1));
        assert(!speech_bus_publish(bus,@[b],1));
        assert(!speech_first_playout_host(qa));
        assert(speech_bus_pull(bus,123,true,0,4,output)==4 && output[0]==1);
        assert(speech_first_playout_host(qa)==123);
        speech_cancel(qa);
        assert(!speech_bus_pull(bus,0,true,4,4,output) && output[3]==0);
        speech_bus_clear(bus);
        assert(read_frames(qa)==4);
        assert(speech_bus_publish(bus,@[b],1));
        assert(speech_bus_pull(bus,0,true,8,4,output)==4 && output[0]==3);
        speech_bus_clear(bus);
        assert(!speech_bus_pull(bus,0,true,12,4,output));
        // One serial callback races repeated publish and unpublish.
        dispatch_group_t group = dispatch_group_create();
        dispatch_group_async(group,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
            float block[4];
            for (int i=0;i<100000;i++) speech_bus_pull(bus,0,true,i*4,4,block);
        });
        for (int i=0;i<10000;i++) {
            assert(speech_bus_publish(bus,@[a,b],1));
            speech_bus_clear(bus);
        }
        dispatch_group_wait(group,DISPATCH_TIME_FOREVER);
        assert(!atomic_load(&bus->enabled) && !atomic_load(&bus->readers));
        puts("Duplex callback checks passed");
    }
}
