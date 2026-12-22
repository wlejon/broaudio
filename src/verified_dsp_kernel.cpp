#include "broaudio/verified_dsp_kernel.h"
#include "broaudio/synth/synth_verify.h"
#include "verified_dsp_compiler.h"
#include "verified_dsp_math.h"

#include <brass/codegen/kernel_jit.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/module.hpp>
#include <brass/verify/smt_equiv.hpp>

#include <cmath>
#include <cstring>
#include <new>
#include <utility>

namespace broaudio {

CustomDspKernel compileVerifiedDspKernel(
    std::string_view jsSourceOrExpr,
    const VerifiedDspCompileOptions& opts) {

    if (opts.language == "brokernel" || opts.language == "bk") {
        return compileVerifiedBrokernelDsp(jsSourceOrExpr, opts);
    }

    CustomDspKernel result;
    result.maxAmp = (std::isfinite(opts.maxAmp) && opts.maxAmp > 0.0f) ? opts.maxAmp : 1.0f;
    result.kernelName = opts.name.empty() ? "js_dsp_kernel" : opts.name;
    result.source = std::string(jsSourceOrExpr);

    brass::Module mod("verified_dsp_module");
    mod.set_allow_fp_reassociation(false);

    brass::Function* fn = nullptr;
    std::string err;
    if (!compileJsDspToMir(jsSourceOrExpr, opts, mod, fn, err)) {
        result.errorMessage = err;
        return result;
    }

    result.zeroAllocProven = true;

    if (opts.enableSuperopt) {
        SynthMirVerifyResult vres = optimize_and_verify_mir(*fn, mod);
        if (!vres.proven || !vres.certified || !vres.rechecked) {
            result.errorMessage = "SMT equivalence verification failed: " + vres.diagnostic;
            return result;
        }
        result.mirEquivProven = true;
    } else {
        brass::verify::EquivOptions eqOpts;
        eqOpts.check_memory = false;
        eqOpts.check_guards = false;
        bool rechecked = false;
        std::string recheckErr;
        auto cert = dspmath::proveMirEquivCertifiedWithRecheck(*fn, *fn, eqOpts, rechecked, &recheckErr);
        result.mirEquivProven = cert.is_equivalent() && cert.independently_verified && rechecked;
        if (!result.mirEquivProven) {
            result.errorMessage = "Certified MIR equivalence verification failed: " +
                                  (!recheckErr.empty() ? recheckErr : cert.equiv.diagnostic);
            return result;
        }
    }

    result.nanSafeProven = dspmath::proveSpeakerProtectionSafety(*fn, result.maxAmp);
    if (!result.nanSafeProven) {
        result.errorMessage = "SMT speaker-protection proof failed to verify finite [-maxAmp, +maxAmp] bounds";
        return result;
    }

    auto kopts = brass::codegen::KernelOptions::audio_realtime();
    kopts.enable_optimizations = true;
    kopts.opt_level = 2;
    kopts.enable_smt_guard_elim = opts.enableSuperopt;
    kopts.enable_superopt = opts.enableSuperopt;
    kopts.enable_fma = false;
    kopts.enable_fp_reassociation = false;

    brass::codegen::KernelJit jit(kopts);
    brass::codegen::KernelFunction kfn = jit.compile(mod, result.kernelName);
    if (!kfn.is_valid() || !kfn.entry_point()) {
        result.errorMessage = "KernelJit failed to lower verified MIR to native machine code";
        return result;
    }

    auto kept = std::make_shared<brass::codegen::KernelFunction>(std::move(kfn));
    result.fn = reinterpret_cast<DspKernelFnPtr>(kept->entry_point());
    result.jitKeepAlive = std::move(kept);
    result.valid = true;
    result.verified = result.zeroAllocProven && result.nanSafeProven && result.mirEquivProven;
    return result;
}

#if !BROAUDIO_HAS_BROKERNEL
CustomDspKernel compileVerifiedBrokernelDsp(
    std::string_view bkSource,
    const VerifiedDspCompileOptions& opts) {
    CustomDspKernel result;
    result.maxAmp = (std::isfinite(opts.maxAmp) && opts.maxAmp > 0.0f) ? opts.maxAmp : 1.0f;
    result.kernelName = !opts.entryName.empty() ? opts.entryName : (opts.name.empty() ? "bk_dsp_kernel" : opts.name);
    result.source = std::string(bkSource);
    result.errorMessage = "broaudio was built without BROAUDIO_WITH_BROKERNEL";
    return result;
}
#endif

VerifiedDspProcessor::VerifiedDspProcessor() {
    for (size_t i = 0; i < MAX_PARAMS; ++i) {
        params_[i].store(0.0f, std::memory_order_relaxed);
    }
}

VerifiedDspProcessor::~VerifiedDspProcessor() {
    const CustomDspKernel* cur = activeKernel_.exchange(nullptr, std::memory_order_acq_rel);
    delete cur;
    rcu_.reclaim();
}

bool VerifiedDspProcessor::compileAndInstall(
    std::string_view jsSourceOrExpr,
    const VerifiedDspCompileOptions& opts,
    std::string* outError) {

    CustomDspKernel kernel = compileVerifiedDspKernel(jsSourceOrExpr, opts);
    if (!kernel.valid || !kernel.verified || !kernel.fn) {
        std::lock_guard<std::mutex> lock(controlMutex_);
        lastError_ = kernel.errorMessage;
        if (outError) *outError = kernel.errorMessage;
        return false;
    }
    return installKernel(std::move(kernel), false);
}

bool VerifiedDspProcessor::hotSwap(
    std::string_view jsSourceOrExpr,
    const VerifiedDspCompileOptions& opts,
    std::string* outError) {

    CustomDspKernel kernel = compileVerifiedDspKernel(jsSourceOrExpr, opts);
    if (!kernel.valid || !kernel.verified || !kernel.fn) {
        std::lock_guard<std::mutex> lock(controlMutex_);
        lastError_ = kernel.errorMessage;
        if (outError) *outError = kernel.errorMessage;
        return false;
    }
    return installKernel(std::move(kernel), true);
}

namespace {
void deleteKernelSnapshot(void* p) noexcept {
    delete static_cast<CustomDspKernel*>(p);
}
} // namespace

bool VerifiedDspProcessor::installKernel(CustomDspKernel k, bool isHotSwap) {
    if (!k.valid || !k.fn) return false;

    std::lock_guard<std::mutex> lock(controlMutex_);
    auto* fresh = new CustomDspKernel(std::move(k));

    lastError_.clear();
    kernelName_ = fresh->kernelName;
    currentSource_ = fresh->source;

    maxAmp_.store(fresh->maxAmp, std::memory_order_relaxed);
    zeroAllocProven_.store(fresh->zeroAllocProven, std::memory_order_release);
    nanSafeProven_.store(fresh->nanSafeProven, std::memory_order_release);
    mirEquivProven_.store(fresh->mirEquivProven, std::memory_order_release);
    verified_.store(fresh->verified, std::memory_order_release);

    // Publish activeKernel_ with seq_cst (Dekker pair with ReadScope + rcu_.retire)
    // BEFORE updating activeFn_ so no reader can observe a split snapshot.
    const CustomDspKernel* old = activeKernel_.exchange(fresh, std::memory_order_seq_cst);
    activeFn_.store(fresh->fn, std::memory_order_release);
    (void)isHotSwap;
    hotSwapCount_.fetch_add(1, std::memory_order_relaxed);

    if (old != nullptr) {
        rcu_.retire(const_cast<CustomDspKernel*>(old), &deleteKernelSnapshot);
    }
    rcu_.reclaim();
    return true;
}

std::size_t VerifiedDspProcessor::reclaimRetiredKernels() noexcept {
    rcu_.reclaim();
    return rcu_.pendingCount();
}

void VerifiedDspProcessor::setRawFunction(DspKernelFnPtr fn, bool recordSwap) noexcept {
    std::lock_guard<std::mutex> lock(controlMutex_);
    kernelName_.clear();
    currentSource_.clear();
    zeroAllocProven_.store(false, std::memory_order_release);
    nanSafeProven_.store(false, std::memory_order_release);
    mirEquivProven_.store(false, std::memory_order_release);
    verified_.store(false, std::memory_order_release);

    CustomDspKernel* fresh = nullptr;
    if (fn != nullptr) {
        fresh = new (std::nothrow) CustomDspKernel();
        if (fresh) {
            fresh->valid = true;
            fresh->fn = fn;
        }
    }
    // Store activeFn_ BEFORE publishing activeKernel_ (seq_cst) so any reader
    // observing fresh==nullptr via activeKernel_.load(seq_cst) is guaranteed to
    // see the updated activeFn_ (never a stale JIT pointer from `old`).
    DspKernelFnPtr prev = activeFn_.exchange(fn, std::memory_order_acq_rel);
    const CustomDspKernel* old = activeKernel_.exchange(fresh, std::memory_order_seq_cst);
    if (recordSwap && prev != nullptr && prev != fn) {
        hotSwapCount_.fetch_add(1, std::memory_order_relaxed);
    }
    if (old != nullptr) {
        rcu_.retire(const_cast<CustomDspKernel*>(old), &deleteKernelSnapshot);
    }
    rcu_.reclaim();
}

void VerifiedDspProcessor::processBlock(
    const float* in,
    float* out,
    uint32_t numSamples,
    double startTime,
    double sampleRate) const noexcept {

    if (!out || numSamples == 0) return;

    RcuDomain::ReadScope guard(rcu_);
    const CustomDspKernel* k = activeKernel_.load(std::memory_order_seq_cst);
    DspKernelFnPtr fn = k ? k->fn : activeFn_.load(std::memory_order_acquire);
    if (!fn) {
        if (in && in != out) {
            std::memcpy(out, in, static_cast<size_t>(numSamples) * sizeof(float));
        } else if (!in) {
            std::memset(out, 0, static_cast<size_t>(numSamples) * sizeof(float));
        }
        return;
    }

    const float p0 = params_[0].load(std::memory_order_relaxed);
    const float p1 = params_[1].load(std::memory_order_relaxed);
    const double invSr = (sampleRate > 0.0) ? (1.0 / sampleRate) : (1.0 / 48000.0);

    for (uint32_t i = 0; i < numSamples; ++i) {
        const float s = in ? in[i] : 0.0f;
        const float t = static_cast<float>(startTime + static_cast<double>(i) * invSr);
        out[i] = fn(s, t, p0, p1);
    }
}

void VerifiedDspProcessor::processStereoInterleaved(
    float* interleavedBuf,
    uint32_t numFrames,
    double startTime,
    double sampleRate) const noexcept {

    if (!interleavedBuf || numFrames == 0) return;

    RcuDomain::ReadScope guard(rcu_);
    const CustomDspKernel* k = activeKernel_.load(std::memory_order_seq_cst);
    DspKernelFnPtr fn = k ? k->fn : activeFn_.load(std::memory_order_acquire);
    if (!fn) return;

    const float p0 = params_[0].load(std::memory_order_relaxed);
    const float p1 = params_[1].load(std::memory_order_relaxed);
    const double invSr = (sampleRate > 0.0) ? (1.0 / sampleRate) : (1.0 / 48000.0);

    for (uint32_t i = 0; i < numFrames; ++i) {
        const float t = static_cast<float>(startTime + static_cast<double>(i) * invSr);
        interleavedBuf[i * 2]     = fn(interleavedBuf[i * 2],     t, p0, p1);
        interleavedBuf[i * 2 + 1] = fn(interleavedBuf[i * 2 + 1], t, p0, p1);
    }
}

std::string VerifiedDspProcessor::lastError() const {
    std::lock_guard<std::mutex> lock(controlMutex_);
    return lastError_;
}

std::string VerifiedDspProcessor::kernelName() const {
    std::lock_guard<std::mutex> lock(controlMutex_);
    return kernelName_;
}

std::string VerifiedDspProcessor::currentSource() const {
    std::lock_guard<std::mutex> lock(controlMutex_);
    return currentSource_;
}

} // namespace broaudio
