#pragma once
#include <stdint.h>
#include <stddef.h>
// 1...128000 samples at 16 kHz mono, oldest first. Returns -1 on invalid
// input, otherwise a probability. Caller keeps the buffer alive until return.
float phonon_smart_turn(const int16_t *pcm, size_t count);

// Diagnostics only. Five stage totals in ns, in order of features (including
// model setup), convolution, attention, feed-forward layers and classifier.
float phonon_smart_turn_timed(const int16_t *pcm, size_t count, uint64_t stages[5]);

#ifdef __APPLE__
#include <mach/mach.h>
// Diagnostic process high-water mark. Includes the app and fixture buffers.
static inline double smart_turn_peak_mib(void) {
    task_vm_info_data_t info = {0};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n)
            != KERN_SUCCESS || n < TASK_VM_INFO_REV3_COUNT) return 0;
    return info.ledger_phys_footprint_peak / 1048576.0;
}
#endif
