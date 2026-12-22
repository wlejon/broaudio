#include "synth_verify.h"
#include "verified_dsp_math.h"

#include "dsp/jit/jit_bus_builder.h"
#include "spatial/voice_jit_builder.h"
#include "synth/synth_plan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if BROAUDIO_HAS_JIT
#include <brass/mir/block.hpp>
#include <brass/mir/builder.hpp>
#include <brass/mir/function.hpp>
#include <brass/mir/instruction.hpp>
#include <brass/mir/module.hpp>
#include <brass/mir/opcodes.hpp>
#include <brass/mir/types.hpp>
#include <brass/verify/smt_equiv.hpp>
#endif

namespace broaudio {

#if BROAUDIO_HAS_JIT

namespace {

using brass::BasicBlock;
using brass::Builder;
using brass::Function;
using brass::Instruction;
using brass::Module;
using brass::Opcode;
using brass::Type;
using brass::Value;

struct FInterval {
    double lo = -std::numeric_limits<double>::infinity();
    double hi = std::numeric_limits<double>::infinity();
    bool non_nan = false;
    bool known = false;

    bool is_finite() const noexcept {
        return known && non_nan && std::isfinite(lo) && std::isfinite(hi) && lo <= hi;
    }
    bool strictly_nonzero() const noexcept {
        return is_finite() && (lo > 0.0 || hi < 0.0);
    }
    bool non_negative() const noexcept {
        return is_finite() && lo >= 0.0;
    }
};

uint32_t float_to_bits(float f) noexcept
{
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

float bits_to_float(uint32_t u) noexcept
{
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

bool get_float_const(const Value* v, double& out) noexcept
{
    if (!v || !v->is_instruction() || !v->defining_instruction()) return false;
    const Instruction* inst = v->defining_instruction();
    if (inst->opcode() != Opcode::fconst_f64) return false;
    out = inst->imm_f64();
    return true;
}

bool get_int_const(const Value* v, int64_t& out) noexcept
{
    if (!v || !v->is_instruction() || !v->defining_instruction()) return false;
    const Instruction* inst = v->defining_instruction();
    if (inst->opcode() == Opcode::iconst_i32 || inst->opcode() == Opcode::patchable_const_i32) {
        out = inst->imm_i32();
        return true;
    }
    if (inst->opcode() == Opcode::iconst_i64 || inst->opcode() == Opcode::patchable_const_i64) {
        out = inst->imm_i64();
        return true;
    }
    return false;
}

// Sound outward rounding of a double interval [lo, hi] for a single IEEE-754
// binary32 (f32) arithmetic operation (at most 0.5 ULP rounding error in RNE,
// widened by 1 ULP outward to stay strictly sound). When `preserve_nonneg` is
// true and lo >= 0, keeps lo >= 0 (e.g. exact x*x >= 0 in IEEE-754).
FInterval make_finite_interval(double lo, double hi, bool is_f32, bool preserve_nonneg = false) noexcept
{
    if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) return FInterval{};
    if (is_f32) {
        float fl = static_cast<float>(lo);
        float fh = static_cast<float>(hi);
        if (!std::isfinite(fl) || !std::isfinite(fh)) return FInterval{};
        fl = std::nextafter(fl, -std::numeric_limits<float>::infinity());
        fh = std::nextafter(fh, std::numeric_limits<float>::infinity());
        if (!std::isfinite(fl) || !std::isfinite(fh)) return FInterval{};
        if (preserve_nonneg && lo >= 0.0 && fl < 0.0f) fl = 0.0f;
        return FInterval{static_cast<double>(fl), static_cast<double>(fh), true, true};
    }
    double dl = std::nextafter(lo, -std::numeric_limits<double>::infinity());
    double dh = std::nextafter(hi, std::numeric_limits<double>::infinity());
    if (!std::isfinite(dl) || !std::isfinite(dh)) return FInterval{};
    if (preserve_nonneg && lo >= 0.0 && dl < 0.0) dl = 0.0;
    return FInterval{dl, dh, true, true};
}

FInterval make_int_interval(double lo, double hi, Type ty) noexcept
{
    if (!std::isfinite(lo) || !std::isfinite(hi) || lo > hi) return FInterval{};
    if (ty == Type::i32()) {
        if (lo < -2147483648.0 || hi > 2147483647.0) return FInterval{};
        return FInterval{lo, hi, true, true};
    }
    if (ty == Type::i64()) {
        // Exact IEEE-754 double integer range [-2^53, 2^53]; fail closed outside.
        if (lo < -9007199254740992.0 || hi > 9007199254740992.0) return FInterval{};
        return FInterval{lo, hi, true, true};
    }
    return FInterval{};
}

// Sound IEEE-754 maxNum(a, b) interval transfer function:
// If either operand is guaranteed finite (hence non-NaN), maxNum cannot produce NaN.
// If the other operand might be NaN, maxNum returns the finite operand, so its
// range is unioned with max(a, b).
FInterval transfer_fmax(const FInterval& a, const FInterval& b) noexcept
{
    if (a.is_finite() && b.is_finite()) {
        return FInterval{std::max(a.lo, b.lo), std::max(a.hi, b.hi), true, true};
    }
    if (b.is_finite()) {
        const double lo = (a.known && a.non_nan) ? std::max(a.lo, b.lo) : b.lo;
        const double hi = (a.known && !std::isnan(a.hi)) ? std::max(a.hi, b.hi)
                                                         : std::numeric_limits<double>::infinity();
        return FInterval{lo, hi, true, true};
    }
    if (a.is_finite()) {
        const double lo = (b.known && b.non_nan) ? std::max(a.lo, b.lo) : a.lo;
        const double hi = (b.known && !std::isnan(b.hi)) ? std::max(a.hi, b.hi)
                                                         : std::numeric_limits<double>::infinity();
        return FInterval{lo, hi, true, true};
    }
    if (a.known && b.known && a.non_nan && b.non_nan) {
        return FInterval{std::max(a.lo, b.lo), std::max(a.hi, b.hi), true, true};
    }
    return FInterval{};
}

// Sound IEEE-754 minNum(a, b) interval transfer function (dual of transfer_fmax).
FInterval transfer_fmin(const FInterval& a, const FInterval& b) noexcept
{
    if (a.is_finite() && b.is_finite()) {
        return FInterval{std::min(a.lo, b.lo), std::min(a.hi, b.hi), true, true};
    }
    if (b.is_finite()) {
        const double lo = (a.known && !std::isnan(a.lo)) ? std::min(a.lo, b.lo)
                                                         : -std::numeric_limits<double>::infinity();
        const double hi = (a.known && a.non_nan) ? std::min(a.hi, b.hi) : b.hi;
        return FInterval{lo, hi, true, true};
    }
    if (a.is_finite()) {
        const double lo = (b.known && !std::isnan(b.lo)) ? std::min(a.lo, b.lo)
                                                         : -std::numeric_limits<double>::infinity();
        const double hi = (b.known && b.non_nan) ? std::min(a.hi, b.hi) : a.hi;
        return FInterval{lo, hi, true, true};
    }
    if (a.known && b.known && a.non_nan && b.non_nan) {
        return FInterval{std::min(a.lo, b.lo), std::min(a.hi, b.hi), true, true};
    }
    return FInterval{};
}

std::unordered_map<const Value*, FInterval> analyze_intervals(const Function& fn)
{
    std::unordered_map<const Value*, FInterval> env;

    auto get_iv = [&](const Value* v) -> FInterval {
        auto it = env.find(v);
        if (it != env.end()) return it->second;
        double fc = 0.0;
        if (get_float_const(v, fc) && std::isfinite(fc)) {
            return FInterval{fc, fc, true, true};
        }
        int64_t ic = 0;
        if (get_int_const(v, ic)) {
            double d = static_cast<double>(ic);
            return FInterval{d, d, true, true};
        }
        return FInterval{};
    };

    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst || !inst->result()) continue;
            const Value* res = inst->result();
            Opcode op = inst->opcode();
            const bool is_f32 = (res->type() == Type::f32());
            FInterval iv;

            switch (op) {
            case Opcode::fconst_f64: {
                double c = inst->imm_f64();
                if (std::isfinite(c)) {
                    double v = is_f32 ? static_cast<double>(static_cast<float>(c)) : c;
                    if (std::isfinite(v)) iv = FInterval{v, v, true, true};
                }
                break;
            }
            case Opcode::iconst_i32:
            case Opcode::patchable_const_i32:
                iv = FInterval{static_cast<double>(inst->imm_i32()), static_cast<double>(inst->imm_i32()), true, true};
                break;
            case Opcode::iconst_i64:
            case Opcode::patchable_const_i64:
                iv = FInterval{static_cast<double>(inst->imm_i64()), static_cast<double>(inst->imm_i64()), true, true};
                break;
            case Opcode::fabs_f32:
            case Opcode::fabs_f64: {
                // Sound NaN preservation: fabs(NaN) == NaN, so only set non_nan when operand is non_nan.
                FInterval a = get_iv(inst->operand(0));
                if (a.is_finite()) {
                    if (a.lo >= 0.0) iv = FInterval{a.lo, a.hi, true, true};
                    else if (a.hi <= 0.0) iv = FInterval{-a.hi, -a.lo, true, true};
                    else iv = FInterval{0.0, std::max(-a.lo, a.hi), true, true};
                } else if (a.known && a.non_nan) {
                    iv = FInterval{0.0, std::numeric_limits<double>::infinity(), true, true};
                }
                break;
            }
            case Opcode::neg: {
                FInterval a = get_iv(inst->operand(0));
                if (a.known && a.non_nan) iv = FInterval{-a.hi, -a.lo, true, true};
                break;
            }
            case Opcode::floor_f32:
            case Opcode::floor_f64: {
                FInterval a = get_iv(inst->operand(0));
                if (a.is_finite()) iv = FInterval{std::floor(a.lo), std::floor(a.hi), true, true};
                break;
            }
            case Opcode::ceil_f32:
            case Opcode::ceil_f64: {
                FInterval a = get_iv(inst->operand(0));
                if (a.is_finite()) iv = FInterval{std::ceil(a.lo), std::ceil(a.hi), true, true};
                break;
            }
            case Opcode::round_f32:
            case Opcode::round_f64: {
                FInterval a = get_iv(inst->operand(0));
                if (a.is_finite()) iv = FInterval{std::round(a.lo), std::round(a.hi), true, true};
                break;
            }
            case Opcode::fmax_f32:
            case Opcode::fmax_f64:
                iv = transfer_fmax(get_iv(inst->operand(0)), get_iv(inst->operand(1)));
                break;
            case Opcode::fmin_f32:
            case Opcode::fmin_f64: {
                const Value* op0 = inst->operand(0);
                const Value* op1 = inst->operand(1);
                iv = transfer_fmin(get_iv(op0), get_iv(op1));
                // Sound algebraic identity: for finite constant C and non-NaN u,
                // min(u, C - u) <= C / 2 (with 1-ULP outward rounding for f32).
                auto check_folded_tent = [&](const Value* u, const Value* sub_v) {
                    if (!sub_v || !sub_v->is_instruction() || !sub_v->defining_instruction()) return;
                    const Instruction* si = sub_v->defining_instruction();
                    double c = 0.0;
                    if (si->opcode() == Opcode::sub && si->operand_count() >= 2 &&
                        si->operand(1) == u && get_float_const(si->operand(0), c) && std::isfinite(c)) {
                        FInterval uiv = get_iv(u);
                        if (uiv.is_finite()) {
                            double half_c = 0.5 * c;
                            if (is_f32) half_c = static_cast<double>(std::nextafter(static_cast<float>(half_c),
                                                                                     std::numeric_limits<float>::infinity()));
                            iv.hi = std::min(iv.hi, half_c);
                            iv.non_nan = true;
                            iv.known = true;
                        }
                    }
                };
                check_folded_tent(op0, op1);
                check_folded_tent(op1, op0);
                break;
            }
            case Opcode::add: {
                FInterval a = get_iv(inst->operand(0)), b = get_iv(inst->operand(1));
                if (a.is_finite() && b.is_finite()) {
                    if (res->type().is_integer()) {
                        iv = make_int_interval(a.lo + b.lo, a.hi + b.hi, res->type());
                    } else {
                        iv = make_finite_interval(a.lo + b.lo, a.hi + b.hi, is_f32);
                    }
                } else if (a.known && b.known && a.non_nan && b.non_nan &&
                           !res->type().is_integer() &&
                           !((std::isinf(a.lo) && a.lo < 0 && std::isinf(b.hi) && b.hi > 0) ||
                             (std::isinf(a.hi) && a.hi > 0 && std::isinf(b.lo) && b.lo < 0))) {
                    double lo = a.lo + b.lo;
                    double hi = a.hi + b.hi;
                    if (!std::isnan(lo) && !std::isnan(hi) && lo <= hi) {
                        iv = FInterval{lo, hi, true, true};
                    }
                }
                break;
            }
            case Opcode::sub: {
                FInterval a = get_iv(inst->operand(0)), b = get_iv(inst->operand(1));
                if (inst->operand(0) == inst->operand(1)) {
                    // Sound NaN/Inf check: Inf - Inf = NaN and NaN - NaN = NaN.
                    if (res->type().is_integer() || a.is_finite()) {
                        iv = FInterval{0.0, 0.0, true, true};
                    }
                } else if (a.is_finite() && b.is_finite()) {
                    if (res->type().is_integer()) {
                        iv = make_int_interval(a.lo - b.hi, a.hi - b.lo, res->type());
                    } else {
                        iv = make_finite_interval(a.lo - b.hi, a.hi - b.lo, is_f32);
                    }
                }
                // Sound fractional-part identities (ONLY when operand p is proven finite):
                //   p - floor(p)       in [0.0, 1.0] for all finite p
                //   p - floor(p + 0.5) in [-0.5, 0.5] when |p| < 2^23 (f32) / 2^52 (f64)
                //                      (where ULP <= 0.5 so p + 0.5 is exact), else [-1.0, 0.5]
                //                      (e.g. f32 2^23+1 + 0.5 rounds to 2^23+2 -> diff == -1.0).
                if (!res->type().is_integer() && a.is_finite() &&
                    inst->operand(1) && inst->operand(1)->is_instruction() &&
                    inst->operand(1)->defining_instruction()) {
                    const Instruction* fl = inst->operand(1)->defining_instruction();
                    if (fl->opcode() == Opcode::floor_f32 || fl->opcode() == Opcode::floor_f64) {
                        const Value* arg = fl->operand(0);
                        FInterval frac;
                        if (arg == inst->operand(0)) {
                            frac = make_finite_interval(0.0, 1.0, is_f32, /*preserve_nonneg=*/true);
                        } else if (arg && arg->is_instruction() && arg->defining_instruction()) {
                            const Instruction* ai = arg->defining_instruction();
                            if (ai->opcode() == Opcode::add && ai->operand_count() >= 2) {
                                double c = 0.0;
                                bool match = (ai->operand(0) == inst->operand(0) && get_float_const(ai->operand(1), c) && c == 0.5) ||
                                             (ai->operand(1) == inst->operand(0) && get_float_const(ai->operand(0), c) && c == 0.5);
                                if (match) {
                                    const double exactLimit = is_f32 ? 8388608.0 : 4503599627370496.0;
                                    const double fracLo = (a.lo > -exactLimit && a.hi < exactLimit) ? -0.5 : -1.0;
                                    frac = make_finite_interval(fracLo, 0.5, is_f32);
                                }
                            }
                        }
                        if (frac.is_finite()) {
                            if (iv.is_finite()) {
                                const double ilo = std::max(iv.lo, frac.lo);
                                const double ihi = std::min(iv.hi, frac.hi);
                                if (ilo <= ihi) iv = FInterval{ilo, ihi, true, true};
                            } else {
                                iv = frac;
                            }
                        }
                    }
                }
                break;
            }
            case Opcode::mul: {
                const Value* op0 = inst->operand(0);
                const Value* op1 = inst->operand(1);
                FInterval a = get_iv(op0), b = get_iv(op1);
                if (op0 == op1) {
                    // Sound NaN preservation: NaN * NaN == NaN.
                    if (a.is_finite()) {
                        double p1 = a.lo * a.lo, p2 = a.hi * a.hi;
                        double lo = (a.lo <= 0.0 && a.hi >= 0.0) ? 0.0 : std::min(p1, p2);
                        double hi = std::max(p1, p2);
                        iv = res->type().is_integer()
                                 ? make_int_interval(lo, hi, res->type())
                                 : make_finite_interval(lo, hi, is_f32, /*preserve_nonneg=*/true);
                    } else if (a.known && a.non_nan) {
                        iv = FInterval{0.0, std::numeric_limits<double>::infinity(), true, true};
                    }
                } else if (a.is_finite() && b.is_finite()) {
                    double p1 = a.lo * b.lo, p2 = a.lo * b.hi, p3 = a.hi * b.lo, p4 = a.hi * b.hi;
                    double lo = std::min({p1, p2, p3, p4});
                    double hi = std::max({p1, p2, p3, p4});
                    iv = res->type().is_integer()
                             ? make_int_interval(lo, hi, res->type())
                             : make_finite_interval(lo, hi, is_f32, /*preserve_nonneg=*/(lo >= 0.0));
                }
                break;
            }
            case Opcode::sdiv: {
                FInterval a = get_iv(inst->operand(0)), b = get_iv(inst->operand(1));
                if (a.is_finite() && b.strictly_nonzero()) {
                    double q1 = a.lo / b.lo, q2 = a.lo / b.hi, q3 = a.hi / b.lo, q4 = a.hi / b.hi;
                    double lo = std::min({q1, q2, q3, q4});
                    double hi = std::max({q1, q2, q3, q4});
                    iv = res->type().is_integer()
                             ? make_int_interval(std::trunc(lo), std::trunc(hi), res->type())
                             : make_finite_interval(lo, hi, is_f32, /*preserve_nonneg=*/(lo >= 0.0));
                }
                break;
            }
            case Opcode::sqrt_f32:
            case Opcode::sqrt_f64: {
                FInterval a = get_iv(inst->operand(0));
                if (a.non_negative()) {
                    iv = make_finite_interval(std::sqrt(a.lo), std::sqrt(a.hi), is_f32, /*preserve_nonneg=*/true);
                }
                break;
            }
            case Opcode::slt: {
                FInterval a = get_iv(inst->operand(0)), b = get_iv(inst->operand(1));
                if (a.is_finite() && b.is_finite()) {
                    if (a.hi < b.lo) iv = FInterval{1.0, 1.0, true, true};
                    else if (a.lo >= b.hi) iv = FInterval{0.0, 0.0, true, true};
                    else iv = FInterval{0.0, 1.0, true, true};
                }
                break;
            }
            case Opcode::select: {
                FInterval c = get_iv(inst->operand(0)), t = get_iv(inst->operand(1)), f = get_iv(inst->operand(2));
                if (c.is_finite() && c.lo == 1.0 && c.hi == 1.0) iv = t;
                else if (c.is_finite() && c.lo == 0.0 && c.hi == 0.0) iv = f;
                else if (t.known && f.known && t.non_nan && f.non_nan) {
                    iv = FInterval{std::min(t.lo, f.lo), std::max(t.hi, f.hi), true, true};
                }
                break;
            }
            case Opcode::and_: {
                FInterval b = get_iv(inst->operand(1));
                if (b.is_finite() && b.lo >= 0.0) iv = FInterval{0.0, b.hi, true, true};
                break;
            }
            case Opcode::fptosi_i32:
            case Opcode::fptosi_i32_f32: {
                FInterval a = get_iv(inst->operand(0));
                if (a.is_finite() && a.lo >= -2147483648.0 && a.hi <= 2147483520.0) {
                    iv = FInterval{std::trunc(a.lo), std::trunc(a.hi), true, true};
                }
                break;
            }
            case Opcode::shl: {
                FInterval a = get_iv(inst->operand(0));
                int64_t sh = 0;
                if (a.is_finite() && get_int_const(inst->operand(1), sh) && sh >= 0 && sh <= 30) {
                    const double scale = static_cast<double>(1ULL << sh);
                    const double lo = a.lo * scale;
                    const double hi = a.hi * scale;
                    if (lo >= 0.0 && hi <= 2147483647.0) {
                        iv = FInterval{lo, hi, true, true};
                    }
                }
                break;
            }
            case Opcode::bitcast_f32_i32: {
                FInterval a = get_iv(inst->operand(0));
                // IEEE-754 binary32 non-negative finite bit patterns [0, 0x7F7FFFFF] are strictly monotonic!
                if (a.is_finite() && a.lo >= 0.0 && a.hi <= static_cast<double>(0x7F7FFFFFu)) {
                    const float lo_f = bits_to_float(static_cast<uint32_t>(a.lo));
                    const float hi_f = bits_to_float(static_cast<uint32_t>(a.hi));
                    if (std::isfinite(lo_f) && std::isfinite(hi_f) && lo_f <= hi_f) {
                        iv = FInterval{static_cast<double>(lo_f), static_cast<double>(hi_f), true, true};
                    }
                }
                break;
            }
            default:
                break;
            }
            if (iv.known) env[res] = iv;
        }
    }
    return env;
}

brass::verify::EquivResult run_slice_counterexample_search(
    const Value* target_val,
    const std::unordered_map<const Value*, FInterval>& env,
    bool is_sqrt,
    bool is_int_div)
{
    using namespace brass;
    std::vector<const Instruction*> slice_insts;
    std::unordered_set<const Value*> visited_vals;
    std::vector<const Value*> leaf_vars;

    auto collect = [&](const Value* v, int depth, auto& self) -> void {
        if (!v || visited_vals.count(v)) return;
        visited_vals.insert(v);
        if (!v->is_instruction() || depth >= 8 || !v->defining_instruction()) {
            leaf_vars.push_back(v);
            return;
        }
        const Instruction* inst = v->defining_instruction();
        Opcode op = inst->opcode();
        if (op == Opcode::fconst_f64 || op == Opcode::iconst_i32 || op == Opcode::iconst_i64) {
            slice_insts.push_back(inst);
            return;
        }
        if (op != Opcode::add && op != Opcode::sub && op != Opcode::mul &&
            op != Opcode::sdiv && op != Opcode::neg && op != Opcode::fabs_f32 &&
            op != Opcode::fmin_f32 && op != Opcode::fmax_f32 &&
            op != Opcode::floor_f32 && op != Opcode::select && op != Opcode::slt &&
            op != Opcode::and_ && op != Opcode::or_ && op != Opcode::xor_) {
            leaf_vars.push_back(v);
            return;
        }
        for (const Value* opnd : inst->operands()) self(opnd, depth + 1, self);
        slice_insts.push_back(inst);
    };
    collect(target_val, 0, collect);

    std::vector<Type> param_types;
    for (const Value* lv : leaf_vars) {
        Type t = lv->type();
        if (t != Type::f32() && t != Type::f64() && t != Type::i32() && t != Type::i64()) t = Type::f32();
        param_types.push_back(t);
    }
    if (param_types.empty()) param_types.push_back(Type::i32());

    Module mod("slice_verify_mod");
    Function* slice_fn = mod.create_function("slice_check", Type::i32(), param_types);
    Function* zero_fn = mod.create_function("slice_zero", Type::i32(), param_types);
    {
        Builder zb(mod);
        zb.set_function(zero_fn);
        BasicBlock* zbb = zb.append_block("entry");
        for (Type pt : param_types) zb.add_block_param(zbb, pt);
        zb.position_at_end(zbb);
        zb.build_ret(zb.build_iconst_i32(0));
    }

    Builder sb(mod);
    sb.set_function(slice_fn);
    BasicBlock* sbb = sb.append_block("entry");
    std::unordered_map<const Value*, Value*> vmap;
    for (size_t i = 0; i < leaf_vars.size(); ++i) {
        // Sound leaf constraining: ONLY constrain a leaf variable to [lo, hi] when
        // sound interval analysis ALREADY proved it lies in finite [lo, hi].
        // Unbounded inputs (like raw function params) remain completely unconstrained
        // so NaN/Inf counterexamples such as `1 / ((x - x) + 1)` are caught!
        Value* p = sb.add_block_param(sbb, param_types[i]);
        auto eit = env.find(leaf_vars[i]);
        if (eit != env.end() && eit->second.is_finite()) {
            sb.position_at_end(sbb);
            if (param_types[i] == Type::f32()) {
                float lo_f = static_cast<float>(eit->second.lo);
                float hi_f = static_cast<float>(eit->second.hi);
                if (std::isfinite(lo_f) && std::isfinite(hi_f) && lo_f <= hi_f) {
                    p = sb.build_fmin_f32(sb.build_fmax_f32(p, sb.build_fconst_f32(lo_f)),
                                          sb.build_fconst_f32(hi_f));
                }
            } else if (param_types[i] == Type::f64()) {
                p = sb.build_fmin_f64(sb.build_fmax_f64(p, sb.build_fconst_f64(eit->second.lo)),
                                      sb.build_fconst_f64(eit->second.hi));
            }
        }
        vmap[leaf_vars[i]] = p;
    }
    if (leaf_vars.empty()) {
        sb.add_block_param(sbb, param_types[0]);
    }
    sb.position_at_end(sbb);

    for (const Instruction* inst : slice_insts) {
        Opcode op = inst->opcode();
        Value* cloned = nullptr;
        if (op == Opcode::fconst_f64) {
            cloned = (inst->type() == Type::f32())
                   ? sb.build_fconst_f32(static_cast<float>(inst->imm_f64()))
                   : sb.build_fconst_f64(inst->imm_f64());
        } else if (op == Opcode::iconst_i32) cloned = sb.build_iconst_i32(inst->imm_i32());
        else if (op == Opcode::iconst_i64) cloned = sb.build_iconst_i64(inst->imm_i64());
        else if (inst->operand_count() == 1) {
            Value* a = vmap[inst->operand(0)];
            if (op == Opcode::neg) cloned = sb.build_neg(a);
            else if (op == Opcode::fabs_f32) cloned = sb.build_fabs_f32(a);
            else if (op == Opcode::floor_f32) cloned = sb.build_floor_f32(a);
        } else if (inst->operand_count() == 2) {
            Value* a = vmap[inst->operand(0)], *b = vmap[inst->operand(1)];
            if (op == Opcode::add) cloned = sb.build_add(a, b);
            else if (op == Opcode::sub) cloned = sb.build_sub(a, b);
            else if (op == Opcode::mul) cloned = sb.build_mul(a, b);
            else if (op == Opcode::sdiv) cloned = sb.build_sdiv(a, b);
            else if (op == Opcode::fmin_f32) cloned = sb.build_fmin_f32(a, b);
            else if (op == Opcode::fmax_f32) cloned = sb.build_fmax_f32(a, b);
            else if (op == Opcode::slt) cloned = sb.build_slt(a, b);
            else if (op == Opcode::and_) cloned = sb.build_and(a, b);
            else if (op == Opcode::or_) cloned = sb.build_or(a, b);
            else if (op == Opcode::xor_) cloned = sb.build_xor(a, b);
        } else if (inst->operand_count() == 3 && op == Opcode::select) {
            cloned = sb.build_select(vmap[inst->operand(0)], vmap[inst->operand(1)], vmap[inst->operand(2)]);
        }
        if (cloned) vmap[inst->result()] = cloned;
    }

    Value* tv = vmap[target_val];
    Value* bad = sb.build_iconst_i32(0);
    if (tv) {
        if (is_int_div) {
            Value* zero = (tv->type() == Type::i64()) ? sb.build_iconst_i64(0) : sb.build_iconst_i32(0);
            bad = sb.build_select(sb.build_eq(tv, zero), sb.build_iconst_i32(1), sb.build_iconst_i32(0));
        } else {
            const bool is_f64 = (tv->type() == Type::f64());
            Value* fzero = is_f64 ? sb.build_fconst_f64(0.0) : sb.build_fconst_f32(0.0f);
            Value* is_nan_or_inf = nullptr;
            if (is_f64) {
                Value* bits = sb.build_bitcast_i64_f64(tv);
                Value* mask = sb.build_iconst_i64(0x7FF0000000000000LL);
                is_nan_or_inf = sb.build_eq(sb.build_and(bits, mask), mask);
            } else {
                Value* bits = sb.build_bitcast_i32_f32(tv);
                Value* mask = sb.build_iconst_i32(0x7F800000);
                is_nan_or_inf = sb.build_eq(sb.build_and(bits, mask), mask);
            }
            if (is_sqrt) {
                Value* cond = sb.build_or(sb.build_slt(tv, fzero), is_nan_or_inf);
                bad = sb.build_select(cond, sb.build_iconst_i32(1), sb.build_iconst_i32(0));
            } else {
                Value* cond = sb.build_or(sb.build_eq(tv, fzero), is_nan_or_inf);
                bad = sb.build_select(cond, sb.build_iconst_i32(1), sb.build_iconst_i32(0));
            }
        }
    }
    sb.build_ret(bad);

    verify::EquivOptions opts{};
    opts.loop_unroll_bound = 1;
    opts.check_memory = false;
    opts.check_guards = false;
    opts.max_sat_conflicts = 2000;
    bool rechecked = false;
    auto cert = dspmath::proveMirEquivCertifiedWithRecheck(*slice_fn, *zero_fn, opts, rechecked);
    if (cert.equiv.status == verify::EquivStatus::ProvenEquivalent &&
        (!cert.independently_verified || !rechecked)) {
        return {verify::EquivStatus::Unknown, {}, "slice proof failed zero-SAT recheck"};
    }
    return cert.equiv;
}

bool discharge_ieee754_bv_proof_with_brass(const FInterval& iv, bool is_sqrt, std::string& diag)
{
    using namespace brass;
    if (!iv.is_finite()) {
        diag = "Interval [" + std::to_string(iv.lo) + ", " + std::to_string(iv.hi) + "] is unbounded or non-finite";
        return false;
    }
    if (!is_sqrt && !iv.strictly_nonzero()) {
        diag = "Denominator interval [" + std::to_string(iv.lo) + ", " + std::to_string(iv.hi) + "] straddles or touches 0.0";
        return false;
    }
    if (is_sqrt && !iv.non_negative()) {
        diag = "Sqrt argument interval [" + std::to_string(iv.lo) + ", " + std::to_string(iv.hi) + "] allows negative inputs";
        return false;
    }

    float lo_f = static_cast<float>(iv.lo);
    float hi_f = static_cast<float>(iv.hi);
    if (!std::isfinite(lo_f) || !std::isfinite(hi_f)) {
        diag = "Float32 projection of interval overflows to Inf";
        return false;
    }
    if (!is_sqrt && (lo_f == 0.0f || hi_f == 0.0f)) {
        diag = "Float32 projection of denominator interval underflows to 0.0";
        return false;
    }

    Module mod("ieee754_bv_proof_mod");
    Function* bv_fn = mod.create_function("bv_safety_check", Type::i32(), {Type::i32()});
    Function* zero_fn = mod.create_function("bv_safety_zero", Type::i32(), {Type::i32()});

    {
        Builder zb(mod);
        zb.set_function(zero_fn);
        BasicBlock* zbb = zb.append_block("entry");
        zb.add_block_param(zbb, Type::i32());
        zb.position_at_end(zbb);
        zb.build_ret(zb.build_iconst_i32(0));
    }

    Builder b(mod);
    b.set_function(bv_fn);
    BasicBlock* bb = b.append_block("entry");
    Value* bits = b.add_block_param(bb, Type::i32());
    b.position_at_end(bb);

    Value* in_range = nullptr;
    if (lo_f >= 0.0f) {
        uint32_t lo_bits = (lo_f == 0.0f) ? 0u : float_to_bits(lo_f);
        uint32_t hi_bits = (hi_f == 0.0f) ? 0u : float_to_bits(hi_f);
        Value* ge_lo = b.build_uge(bits, b.build_iconst_i32(static_cast<int32_t>(lo_bits)));
        Value* le_hi = b.build_ule(bits, b.build_iconst_i32(static_cast<int32_t>(hi_bits)));
        in_range = b.build_and(ge_lo, le_hi);
    } else if (hi_f < 0.0f) {
        uint32_t u_min = float_to_bits(hi_f);
        uint32_t u_max = float_to_bits(lo_f);
        Value* ge_min = b.build_uge(bits, b.build_iconst_i32(static_cast<int32_t>(u_min)));
        Value* le_max = b.build_ule(bits, b.build_iconst_i32(static_cast<int32_t>(u_max)));
        in_range = b.build_and(ge_min, le_max);
    }
    if (!in_range) {
        diag = "Float32 projection of interval could not be enclosed cleanly";
        return false;
    }

    Value* abs_bits = b.build_and(bits, b.build_iconst_i32(0x7FFFFFFF));
    Value* exp_bits = b.build_and(bits, b.build_iconst_i32(0x7F800000));
    Value* is_nan_or_inf = b.build_eq(exp_bits, b.build_iconst_i32(0x7F800000));

    Value* hazard = nullptr;
    if (is_sqrt) {
        Value* sign_bit = b.build_and(bits, b.build_iconst_i32(static_cast<int32_t>(0x80000000u)));
        Value* is_neg_nonzero = b.build_and(b.build_ne(sign_bit, b.build_iconst_i32(0)),
                                            b.build_ne(abs_bits, b.build_iconst_i32(0)));
        hazard = b.build_or(is_neg_nonzero, is_nan_or_inf);
    } else {
        Value* is_zero = b.build_eq(abs_bits, b.build_iconst_i32(0));
        hazard = b.build_or(is_zero, is_nan_or_inf);
    }

    Value* bad = b.build_and(in_range, hazard);
    Value* ret = b.build_select(bad, b.build_iconst_i32(1), b.build_iconst_i32(0));
    b.build_ret(ret);

    verify::EquivOptions opts{};
    opts.loop_unroll_bound = 1;
    opts.check_memory = false;
    opts.check_guards = false;
    opts.max_sat_conflicts = 5000;
    bool rechecked = false;
    std::string recheck_err;
    auto cert = dspmath::proveMirEquivCertifiedWithRecheck(*bv_fn, *zero_fn, opts, rechecked, &recheck_err);
    if (!cert.is_equivalent() || !cert.independently_verified || !rechecked) {
        diag = "BV CDCL certified proof failed: " +
               (!cert.equiv.diagnostic.empty() ? cert.equiv.diagnostic : recheck_err);
        return false;
    }
    return true;
}

} // namespace

SynthNanSafetyResult verify_mir_nan_safety(const brass::Function& fn)
{
    using namespace brass;
    SynthNanSafetyResult result;
    result.safe = true;

    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            if (inst->opcode() == Opcode::fconst_f64 && !std::isfinite(inst->imm_f64())) {
                SafetyProofItem item;
                item.inst_value_id = inst->result() ? inst->result()->id() : 0;
                item.op_name = "fconst_f64";
                item.hazard = SafetyHazardKind::NonFiniteConstant;
                item.proven_safe = false;
                item.diagnostic = "Literal NaN or Inf constant in MIR";
                result.safe = false;
                if (result.diagnostic.empty()) result.diagnostic = item.diagnostic;
                result.items.push_back(std::move(item));
            }
        }
    }

    auto env = analyze_intervals(fn);

    for (const BasicBlock* bb : fn.blocks()) {
        if (!bb) continue;
        for (const Instruction* inst : *bb) {
            if (!inst) continue;
            Opcode op = inst->opcode();
            bool is_div = (op == Opcode::sdiv || op == Opcode::udiv ||
                           op == Opcode::smod || op == Opcode::umod);
            bool is_sqrt = (op == Opcode::sqrt_f32 || op == Opcode::sqrt_f64);
            if (!is_div && !is_sqrt) continue;

            if (is_div) result.divisions_checked++;
            if (is_sqrt) result.sqrts_checked++;

            const Value* target = is_div ? inst->operand(1) : inst->operand(0);
            bool is_int_div = is_div && inst->type().is_integer();

            SafetyProofItem item;
            item.inst_value_id = inst->result() ? inst->result()->id() : 0;
            item.op_name = std::string(opcode_name(op));

            auto it = env.find(target);
            FInterval iv = (it != env.end()) ? it->second : FInterval{};
            item.lower_bound = static_cast<float>(iv.lo);
            item.upper_bound = static_cast<float>(iv.hi);

            std::string bv_diag;
            if (is_int_div) {
                if (iv.strictly_nonzero()) {
                    item.proven_safe = true;
                    result.divisions_proven++;
                    result.items.push_back(std::move(item));
                    continue;
                }
            } else if (discharge_ieee754_bv_proof_with_brass(iv, is_sqrt, bv_diag)) {
                item.proven_safe = true;
                item.diagnostic = "Proven safe via sound IEEE-754 interval [" +
                                  std::to_string(item.lower_bound) + ", " +
                                  std::to_string(item.upper_bound) + "] + LRAT-certified brass CDCL BV solver";
                if (is_div) result.divisions_proven++;
                if (is_sqrt) result.sqrts_proven++;
                result.items.push_back(std::move(item));
                continue;
            }

            // Fallback when sound interval analysis could not prove safety:
            // run an over-approximating SSA slice proof + counterexample search.
            verify::EquivResult slice_eq = run_slice_counterexample_search(target, env, is_sqrt, is_int_div);
            if (slice_eq.status == verify::EquivStatus::ProvenEquivalent) {
                item.proven_safe = true;
                item.diagnostic = "Proven safe directly via LRAT-certified SSA slice SMT proof";
                if (is_div) result.divisions_proven++;
                if (is_sqrt) result.sqrts_proven++;
            } else {
                item.proven_safe = false;
                item.hazard = is_sqrt ? SafetyHazardKind::NegativeSqrt
                            : (is_int_div ? SafetyHazardKind::IntDivByZero : SafetyHazardKind::FloatDivByZeroOrInf);
                if (slice_eq.status == verify::EquivStatus::Counterexample && !slice_eq.diagnostic.empty()) {
                    item.diagnostic = slice_eq.diagnostic;
                } else {
                    item.diagnostic = is_int_div ? "Integer divisor not proven non-zero" : bv_diag;
                }
                result.safe = false;
                if (result.diagnostic.empty()) result.diagnostic = item.diagnostic;
            }
            result.items.push_back(std::move(item));
        }
    }

    return result;
}

SynthNanSafetyResult verify_synth_nan_safety(const LayerPlan& plan)
{
    brass::Module mod("synth_nan_safety_mod");
    brass::Function* fn = buildSynthLayerMir(plan, mod);
    return fn ? verify_mir_nan_safety(*fn) : SynthNanSafetyResult{false, 0, 0, 0, 0, {}, "buildSynthLayerMir returned null"};
}

SynthNanSafetyResult verify_synth_nan_safety(const SynthShape& shape)
{
    return verify_synth_nan_safety(shape.plan);
}

SynthNanSafetyResult verify_synth_nan_safety(const SynthGraph& graph)
{
    SynthNanSafetyResult agg;
    agg.safe = true;
    size_t verified_layers = 0;
    for (const LayerData& layer : graph.data().layers) {
        if (!layer.shape) continue;
        ++verified_layers;
        SynthNanSafetyResult r = verify_synth_nan_safety(*layer.shape);
        agg.divisions_checked += r.divisions_checked;
        agg.sqrts_checked += r.sqrts_checked;
        agg.divisions_proven += r.divisions_proven;
        agg.sqrts_proven += r.sqrts_proven;
        agg.items.insert(agg.items.end(), r.items.begin(), r.items.end());
        if (!r.safe) {
            agg.safe = false;
            if (agg.diagnostic.empty()) agg.diagnostic = "Layer '" + layer.id + "': " + r.diagnostic;
        }
    }
    if (verified_layers == 0) {
        agg.safe = false;
        agg.diagnostic = "SynthGraph contains zero verifiable layers";
    }
    return agg;
}

SynthNanSafetyResult verify_bus_nan_safety(const JitTopology& topology)
{
    brass::Module mod("bus_nan_safety_mod");
    brass::Function* fn = buildBusKernelMir(topology, mod);
    return fn ? verify_mir_nan_safety(*fn) : SynthNanSafetyResult{false, 0, 0, 0, 0, {}, "buildBusKernelMir returned null"};
}

SynthNanSafetyResult verify_voice_nan_safety(const VoiceJitTopology& topology)
{
    brass::Module mod("voice_nan_safety_mod");
    brass::Function* fn = buildVoiceKernelMir(topology, mod);
    return fn ? verify_mir_nan_safety(*fn) : SynthNanSafetyResult{false, 0, 0, 0, 0, {}, "buildVoiceKernelMir returned null"};
}

#else // !BROAUDIO_HAS_JIT

SynthNanSafetyResult verify_mir_nan_safety(const brass::Function&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }
SynthNanSafetyResult verify_synth_nan_safety(const LayerPlan&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }
SynthNanSafetyResult verify_synth_nan_safety(const SynthShape&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }
SynthNanSafetyResult verify_synth_nan_safety(const SynthGraph&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }
SynthNanSafetyResult verify_bus_nan_safety(const JitTopology&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }
SynthNanSafetyResult verify_voice_nan_safety(const VoiceJitTopology&) { return {false, 0, 0, 0, 0, {}, "JIT disabled"}; }

#endif // BROAUDIO_HAS_JIT

} // namespace broaudio
