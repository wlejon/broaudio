#include "synth_verify.h"
#include "verified_dsp_math.h"

#include "dsp/jit/jit_bus_builder.h"
#include "spatial/voice_jit_builder.h"
#include "synth/synth_plan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <sstream>
#include <string>
#include <vector>

#if BROAUDIO_HAS_JIT
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/loop_opt.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/smt_guard_elim.hpp>
#include <brass/mir/superopt.hpp>
#include <brass/mir/types.hpp>
#include <brass/verify/smt_equiv.hpp>
#endif

namespace broaudio {

#if BROAUDIO_HAS_JIT

void lower_fma_for_verification(brass::Function& fn, brass::Module& mod)
{
    using namespace brass;
    Builder b(mod);
    b.set_function(&fn);
    for (BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (Instruction* inst = bb->head(); inst; inst = inst->next()) {
            if ((inst->opcode() == Opcode::fma_f32 || inst->opcode() == Opcode::fma_f64) &&
                inst->operand_count() == 3 && inst->result()) {
                Value* op0 = inst->operand(0);
                Value* op1 = inst->operand(1);
                Value* op2 = inst->operand(2);
                b.position_before(inst);
                Value* prod = b.build_mul(op0, op1);

                inst->set_opcode(Opcode::add);
                inst->operands().clear();
                inst->add_operand(prod);
                inst->add_operand(op2);
            }
        }
    }
}

SynthMirVerifyResult optimize_and_verify_mir(brass::Function& fn,
                                             brass::Module& mod,
                                             uint32_t loop_unroll_bound)
{
    using namespace brass;
    SynthMirVerifyResult out;

    lower_fma_for_verification(fn, mod);
    Module unopt_mod("unopt_verify_mod");
    Function* unopt_fn = clone_function(fn, unopt_mod);
    if (!unopt_fn) {
        out.diagnostic = "Failed to clone unoptimized MIR function";
        return out;
    }

    bool saved_reassoc = mod.allow_fp_reassociation();
    mod.set_allow_fp_reassociation(false);

    SmtGuardElimStats guard_stats{};
    SmtGuardElimOptions guard_opts{};
    guard_opts.stats = &guard_stats;
    run_smt_guard_elimination(fn, mod, guard_opts);
    out.guards_eliminated = static_cast<uint32_t>(
        guard_stats.guards_proven_eliminated + guard_stats.comparisons_proven_true +
        guard_stats.comparisons_proven_false + guard_stats.branches_folded);

    SuperoptStats super_stats{};
    SuperoptOptions super_opts{};
    super_opts.stats = &super_stats;
    run_mir_superopt(fn, mod, super_opts);
    out.superopt_rewrites = super_stats.masks_elided + super_stats.extensions_elided +
                            super_stats.dags_synthesized + super_stats.constants_synthesized +
                            super_stats.magic_divs_reduced + super_stats.indices_narrowed;

    mod.set_allow_fp_reassociation(saved_reassoc);

    verify::EquivOptions eq_opts{};
    eq_opts.loop_unroll_bound = loop_unroll_bound;
    eq_opts.check_memory = true;
    eq_opts.check_guards = true;
    eq_opts.max_sat_conflicts = 10000;

    bool rechecked = false;
    std::string recheck_err;
    verify::CertifiedMirEquivResult cert =
        dspmath::proveMirEquivCertifiedWithRecheck(*unopt_fn, fn, eq_opts, rechecked, &recheck_err);
    out.certified = cert.is_equivalent() && cert.independently_verified;
    out.rechecked = rechecked;
    out.proof_steps_checked = cert.proof_steps_checked;
    out.proven = out.certified && out.rechecked;
    if (!out.proven) {
        out.diagnostic = !cert.equiv.diagnostic.empty()
                             ? cert.equiv.diagnostic
                             : (!recheck_err.empty() ? ("zero-SAT recheck failed: " + recheck_err)
                                                     : "MIR equivalence certification failed");
    }
    return out;
}

SynthMirVerifyResult verify_synth_plan_mir_equivalence(const LayerPlan& plan,
                                                       uint32_t loop_unroll_bound)
{
    brass::Module mod("synth_verify_module");
    brass::Function* fn = buildSynthLayerMir(plan, mod);
    if (!fn) {
        SynthMirVerifyResult r;
        r.diagnostic = "buildSynthLayerMir returned null";
        return r;
    }
    return optimize_and_verify_mir(*fn, mod, loop_unroll_bound);
}

SynthMirVerifyResult verify_synth_shape_mir_equivalence(const SynthShape& shape,
                                                        uint32_t loop_unroll_bound)
{
    return verify_synth_plan_mir_equivalence(shape.plan, loop_unroll_bound);
}

SynthMirVerifyResult verify_synth_graph_mir_equivalence(const SynthGraph& graph,
                                                        uint32_t loop_unroll_bound)
{
    SynthMirVerifyResult agg;
    agg.proven = true;
    agg.certified = true;
    agg.rechecked = true;
    size_t verified_layers = 0;
    for (const LayerData& layer : graph.data().layers) {
        if (!layer.shape) continue;
        ++verified_layers;
        SynthMirVerifyResult r = verify_synth_shape_mir_equivalence(*layer.shape, loop_unroll_bound);
        agg.guards_eliminated += r.guards_eliminated;
        agg.superopt_rewrites += r.superopt_rewrites;
        agg.proof_steps_checked += r.proof_steps_checked;
        agg.certified = agg.certified && r.certified;
        agg.rechecked = agg.rechecked && r.rechecked;
        if (!r.proven) {
            agg.proven = false;
            agg.diagnostic = "Layer '" + layer.id + "': " + r.diagnostic;
            return agg;
        }
    }
    if (verified_layers == 0) {
        agg.proven = false;
        agg.certified = false;
        agg.rechecked = false;
        agg.diagnostic = "SynthGraph contains zero verifiable layers";
    }
    return agg;
}

SynthMirVerifyResult verify_bus_kernel_mir_equivalence(const JitTopology& topology,
                                                       uint32_t loop_unroll_bound)
{
    brass::Module mod("bus_verify_module");
    brass::Function* fn = buildBusKernelMir(topology, mod);
    if (!fn) {
        SynthMirVerifyResult r;
        r.diagnostic = "buildBusKernelMir returned null";
        return r;
    }
    return optimize_and_verify_mir(*fn, mod, loop_unroll_bound);
}

SynthMirVerifyResult verify_voice_kernel_mir_equivalence(const VoiceJitTopology& topology,
                                                         uint32_t loop_unroll_bound)
{
    brass::Module mod("voice_verify_module");
    brass::Function* fn = buildVoiceKernelMir(topology, mod);
    if (!fn) {
        SynthMirVerifyResult r;
        r.diagnostic = "buildVoiceKernelMir returned null";
        return r;
    }
    return optimize_and_verify_mir(*fn, mod, loop_unroll_bound);
}

#else // !BROAUDIO_HAS_JIT

void lower_fma_for_verification(brass::Function&, brass::Module&) {}
SynthMirVerifyResult optimize_and_verify_mir(brass::Function&, brass::Module&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}
SynthMirVerifyResult verify_synth_plan_mir_equivalence(const LayerPlan&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}
SynthMirVerifyResult verify_synth_shape_mir_equivalence(const SynthShape&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}
SynthMirVerifyResult verify_synth_graph_mir_equivalence(const SynthGraph&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}
SynthMirVerifyResult verify_bus_kernel_mir_equivalence(const JitTopology&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}
SynthMirVerifyResult verify_voice_kernel_mir_equivalence(const VoiceJitTopology&, uint32_t) {
    return {false, false, false, 0, 0, 0, "JIT disabled"};
}

#endif // BROAUDIO_HAS_JIT

// ---------------------------------------------------------------------------
// Differential Interpreter == JIT Parity Verification
// ---------------------------------------------------------------------------

SynthParityResult verify_synth_parity(const std::shared_ptr<const SynthGraph>& graph,
                                      const SynthTrigger& trigger,
                                      int sample_rate,
                                      int num_frames)
{
    SynthParityResult res;
    if (!graph || num_frames <= 0) {
        res.diagnostic = "Invalid graph or frame count";
        return res;
    }

    if (!graph->precompile()) {
        res.diagnostic = "Failed to precompile SynthGraph kernels";
        return res;
    }

    auto render_blocks = [&](bool compiled, const std::vector<int>& block_pattern) -> std::vector<float> {
        SynthVoice voice(graph, sample_rate, trigger);
        std::vector<float> out;
        out.reserve(static_cast<size_t>(num_frames));
        std::vector<float> scratch(static_cast<size_t>(num_frames));
        size_t pat_idx = 0;
        while (static_cast<int>(out.size()) < num_frames) {
            int rem = num_frames - static_cast<int>(out.size());
            int blk = std::min(rem, block_pattern[pat_idx++ % block_pattern.size()]);
            voice.render(scratch.data(), blk, compiled);
            out.insert(out.end(), scratch.begin(), scratch.begin() + blk);
        }
        return out;
    };

    std::vector<float> interp_single = render_blocks(false, {num_frames});
    std::vector<float> jit_single    = render_blocks(true,  {num_frames});
    std::vector<float> jit_split     = render_blocks(true,  {1, 7, 19, 64, 257});

    res.total_samples = interp_single.size();
    res.first_mismatch_index = res.total_samples;

    for (size_t i = 0; i < res.total_samples; ++i) {
        float a = interp_single[i];
        float b = jit_single[i];
        float c = jit_split[i];
        if (!std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c)) {
            res.any_nan_or_inf = true;
            res.first_mismatch_index = i;
            res.diagnostic = "Non-finite sample at index " + std::to_string(i);
            return res;
        }
        float diff = std::max(std::fabs(a - b), std::fabs(a - c));
        res.max_abs_diff = std::max(res.max_abs_diff, diff);

#if defined(__aarch64__)
        bool match = (diff <= 1e-5f);
#else
        bool match = (std::memcmp(&a, &b, sizeof(float)) == 0) &&
                     (std::memcmp(&a, &c, sizeof(float)) == 0);
#endif
        if (!match && res.first_mismatch_index == res.total_samples) {
            res.first_mismatch_index = i;
            std::ostringstream oss;
            oss << "Sample mismatch at frame " << i << ": interp=" << a
                << ", jit_single=" << b << ", jit_split=" << c;
            res.diagnostic = oss.str();
        }
    }

    res.passed = !res.any_nan_or_inf && (res.first_mismatch_index == res.total_samples);
    return res;
}

} // namespace broaudio
