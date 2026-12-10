#pragma once

#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <xmmintrin.h>
#define BROAUDIO_SYNTH_SSE 1
#endif

namespace broaudio {

// Flush-to-zero + denormals-are-zero for the render, whatever the calling
// thread's mode: the interpreter, the kernels (scalar and 8-wide) and every
// thread that renders (audio thread, offline workers) then agree on the
// decaying tails, and x86 never runs a tail at its denormal speed.
struct FpModeGuard {
#if BROAUDIO_SYNTH_SSE
    unsigned saved;
    FpModeGuard() : saved(_mm_getcsr()) { _mm_setcsr(saved | 0x8040u); }
    ~FpModeGuard() { _mm_setcsr(saved); }
#elif defined(__aarch64__) || defined(_M_ARM64)
    uint64_t saved;
    FpModeGuard() {
        __asm__ __volatile__("mrs %0, fpcr" : "=r"(saved));
        uint64_t v = saved | (1ull << 24);
        __asm__ __volatile__("msr fpcr, %0" : : "r"(v));
    }
    ~FpModeGuard() { __asm__ __volatile__("msr fpcr, %0" : : "r"(saved)); }
#endif
    FpModeGuard(const FpModeGuard&) = delete;
    FpModeGuard& operator=(const FpModeGuard&) = delete;
};

} // namespace broaudio
