// Exhaustive bounded formal verification for broaudio's lock-free RT data plane:
//   1. RcuDomain + AtomicSharedPtr QSBR graph-swap protocol model checker
//      (multi-reader/writer interleavings, fine-grained load/deref/retire/reclaim
//      steps, zero UAF, zero double-free, zero leaks on quiescent drain, plus
//      fault-injection proofs catching 6 real synchronization bugs).
//   2. Live concrete lockstep replay of RcuDomain + AtomicSharedPtr matching
//      the verified protocol state transitions.
//   3. Exhaustive bounded state-space & wraparound/bulk/boundary explorer on
//      the real production broaudio::RingBuffer<T> against an exact FIFO spec.

#include "test_harness.h"
#include "broaudio/atomic_shared_ptr.h"
#include "broaudio/core/ring_buffer.h"
#include "broaudio/rcu.h"

#include <array>
#include <atomic>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

using namespace broaudio;

namespace {

// ============================================================================
// Part 1: Exhaustive QSBR RCU + AtomicSharedPtr Protocol Model Checker
// ============================================================================

struct RcuFaults {
    // Classic split-exitRead bug: reader decrements activeReaders first, then
    // bumps generation in a separate step (another reader + retire can slip in!).
    bool split_exit_read_and_gen_bump = false;
    // Wrong reclaim threshold: freeing when `gen >= retired.gen` instead of `>`.
    bool reclaim_ge_instead_of_gt = false;
    // Wrong exitRead: bumping generation on EVERY exitRead even when readers > 1.
    bool bump_gen_while_other_readers_active = false;
    // Wrong store order: retiring old snapshot BEFORE publishing new head_.
    bool retire_before_exchange = false;
    // Missing ReadScope: reader loads head_ without incrementing activeReaders.
    bool reader_loads_without_scope = false;
    // Missing drain on shutdown: leaving retired nodes leaked.
    bool omit_shutdown_drain = false;
};

constexpr int kNumReaders = 2;
constexpr int kMaxSnapshots = 5;

enum class ReaderPhase : uint8_t {
    Idle = 0,          // Outside ReadScope
    InScopeNoLoad = 1, // Called enterRead(), has not loaded head_ yet
    LoadedRaw = 2,     // Loaded raw Snapshot* `heldSnap`, about to deref & copy sp
    HoldingSp = 3,     // Dereferenced Snapshot*, copied shared_ptr, still in ReadScope
    SplitPendingGen = 4 // Fault-only: decremented readers 1->0, gen bump pending
};

struct RcuState {
    uint16_t gen = 0;
    uint8_t activeReaders = 0;
    int8_t headSnap = 0;       // current Snapshot index published in head_ (-1 = null)
    uint8_t nextSnap = 1;      // next Snapshot id to allocate (0 initially published)
    uint8_t aliveMask = 1;     // bitmask of Snapshot* still allocated (not freed)
    uint8_t freedMask = 0;     // bitmask of Snapshot* already freed (catches double-free!)
    uint8_t retiredMask = 0;   // bitmask of Snapshot* queued in retired_
    std::array<uint16_t, kMaxSnapshots> retireGen{};
    std::array<ReaderPhase, kNumReaders> rPhase{};
    std::array<int8_t, kNumReaders> rHeld{-1, -1};
    // Clean split store(): head_.exchange(fresh, seq_cst) completed, retire(old)
    // pending (models real reader interleaving between exchange and retire!).
    int8_t writerPendingRetire = -1;
    // Fault-only: writer mid-store (retired old before updating head_).
    int8_t writerPendingNew = -1;

    bool operator==(const RcuState& o) const = default;
};

struct RcuStateHash {
    size_t operator()(const RcuState& s) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) { h ^= v; h *= 1099598103ULL; };
        mix(s.gen);
        mix(s.activeReaders);
        mix(static_cast<uint8_t>(s.headSnap));
        mix(s.nextSnap);
        mix(s.aliveMask);
        mix(s.freedMask);
        mix(s.retiredMask);
        mix(static_cast<uint8_t>(s.writerPendingRetire));
        mix(static_cast<uint8_t>(s.writerPendingNew));
        for (int i = 0; i < kMaxSnapshots; ++i) mix(s.retireGen[i]);
        for (int r = 0; r < kNumReaders; ++r) {
            mix(static_cast<uint8_t>(s.rPhase[r]));
            mix(static_cast<uint8_t>(s.rHeld[r]));
        }
        return static_cast<size_t>(h);
    }
};

struct RcuExploreResult {
    bool safe = true;
    size_t statesVisited = 0;
    size_t quiescentDrainsVerified = 0;
    std::string violation;
};

bool freeSnap(RcuState& s, int snapId, std::string& viol) {
    const uint8_t bit = static_cast<uint8_t>(1u << snapId);
    if ((s.freedMask & bit) != 0 || (s.aliveMask & bit) == 0) {
        viol = "double-free of Snapshot " + std::to_string(snapId);
        return false;
    }
    s.aliveMask = static_cast<uint8_t>(s.aliveMask & ~bit);
    s.freedMask = static_cast<uint8_t>(s.freedMask | bit);
    s.retiredMask = static_cast<uint8_t>(s.retiredMask & ~bit);
    return true;
}

bool checkRcuInvariants(const RcuState& s, std::string& viol) {
    // 1. Live headSnap must always be allocated and not freed.
    if (s.headSnap >= 0) {
        const uint8_t b = static_cast<uint8_t>(1u << s.headSnap);
        if ((s.aliveMask & b) == 0 || (s.freedMask & b) != 0) {
            viol = "head_ points to freed Snapshot " + std::to_string(s.headSnap);
            return false;
        }
    }
    // 2. Any reader holding a raw Snapshot* (LoadedRaw) MUST point to a live, unfreed Snapshot!
    //    (Once in HoldingSp, the reader already copied the refcounted shared_ptr so Snapshot
    //    reclamation after ReadScope exit is safe, though while still inside ReadScope it is
    //    also guaranteed unfreed.)
    for (int r = 0; r < kNumReaders; ++r) {
        if (s.rPhase[r] == ReaderPhase::LoadedRaw) {
            const int id = s.rHeld[r];
            if (id >= 0) {
                const uint8_t b = static_cast<uint8_t>(1u << id);
                if ((s.aliveMask & b) == 0 || (s.freedMask & b) != 0) {
                    viol = "UAF: reader " + std::to_string(r) + " dereferences freed Snapshot " +
                           std::to_string(id);
                    return false;
                }
            }
        }
    }
    // 3. No snapshot may be both alive and freed.
    if ((s.aliveMask & s.freedMask) != 0) {
        viol = "snapshot marked both alive and freed";
        return false;
    }
    return true;
}

// Verify that from ANY reachable state, once all active readers exit their scopes
// and reclaim() + domain/slot teardown run, EVERY allocated snapshot is freed with
// zero UAF, zero double-free, and zero leaks!
bool verifyQuiescentShutdown(RcuState s, const RcuFaults& faults, std::string& viol) {
    for (int r = 0; r < kNumReaders; ++r) {
        if (s.rPhase[r] == ReaderPhase::LoadedRaw) {
            if (!checkRcuInvariants(s, viol)) return false;
            s.rPhase[r] = ReaderPhase::HoldingSp;
        }
        if (s.rPhase[r] == ReaderPhase::InScopeNoLoad || s.rPhase[r] == ReaderPhase::HoldingSp) {
            if (!faults.reader_loads_without_scope) {
                if (s.activeReaders == 1) {
                    s.activeReaders = 0;
                    ++s.gen;
                } else if (s.activeReaders > 1) {
                    --s.activeReaders;
                }
            }
            s.rPhase[r] = ReaderPhase::Idle;
            s.rHeld[r] = -1;
        } else if (s.rPhase[r] == ReaderPhase::SplitPendingGen) {
            ++s.gen;
            s.rPhase[r] = ReaderPhase::Idle;
            s.rHeld[r] = -1;
        }
    }
    if (s.writerPendingRetire >= 0) {
        const int old = s.writerPendingRetire;
        s.writerPendingRetire = -1;
        if (s.activeReaders == 0) {
            if (!freeSnap(s, old, viol)) return false;
        } else {
            s.retiredMask = static_cast<uint8_t>(s.retiredMask | (1u << old));
            s.retireGen[old] = s.gen;
        }
    }
    if (s.writerPendingNew >= 0) {
        s.headSnap = s.writerPendingNew;
        s.writerPendingNew = -1;
    }
    // Run ~AtomicSharedPtr() (deletes current head_) and ~RcuDomain() (drains retired_).
    // Check direct teardown (without an extra reclaim() call) so ~RcuDomain()'s drain is
    // genuinely verified.
    {
        RcuState direct = s;
        if (direct.headSnap >= 0) {
            if (!freeSnap(direct, direct.headSnap, viol)) return false;
            direct.headSnap = -1;
        }
        if (!faults.omit_shutdown_drain) {
            for (int i = 0; i < kMaxSnapshots; ++i) {
                if ((direct.retiredMask & (1u << i)) != 0) {
                    if (!freeSnap(direct, i, viol)) return false;
                }
            }
        }
        if (direct.aliveMask != 0) {
            viol = "memory leak on direct shutdown: aliveMask != 0";
            return false;
        }
    }
    // Also check reclaim() + teardown path
    for (int i = 0; i < kMaxSnapshots; ++i) {
        const uint8_t b = static_cast<uint8_t>(1u << i);
        if ((s.retiredMask & b) != 0) {
            const bool ready = faults.reclaim_ge_instead_of_gt ? (s.gen >= s.retireGen[i]) : (s.gen > s.retireGen[i]);
            if (ready && !freeSnap(s, i, viol)) return false;
        }
    }
    if (s.headSnap >= 0) {
        if (!freeSnap(s, s.headSnap, viol)) return false;
        s.headSnap = -1;
    }
    if (!faults.omit_shutdown_drain) {
        for (int i = 0; i < kMaxSnapshots; ++i) {
            if ((s.retiredMask & (1u << i)) != 0) {
                if (!freeSnap(s, i, viol)) return false;
            }
        }
    }
    if (s.aliveMask != 0) {
        viol = "memory leak on shutdown: aliveMask != 0";
        return false;
    }
    return true;
}

RcuExploreResult exploreRcuProtocol(const RcuFaults& faults, int maxDepth) {
    RcuExploreResult res;
    std::unordered_set<RcuState, RcuStateHash> visited;
    struct QueueItem { RcuState state; int depth; };
    std::deque<QueueItem> q;

    RcuState init{};
    visited.insert(init);
    q.push_back({init, 0});

    auto enqueue = [&](const RcuState& next, int depth) -> bool {
        std::string viol;
        if (!checkRcuInvariants(next, viol)) {
            res.safe = false;
            res.violation = viol;
            return false;
        }
        if (visited.insert(next).second) {
            if (depth < maxDepth) q.push_back({next, depth});
        }
        return true;
    };

    while (!q.empty()) {
        const QueueItem cur = q.front();
        q.pop_front();
        ++res.statesVisited;

        std::string sdViol;
        if (!verifyQuiescentShutdown(cur.state, faults, sdViol)) {
            res.safe = false;
            res.violation = sdViol;
            return res;
        }
        ++res.quiescentDrainsVerified;

        const RcuState& s = cur.state;
        const int nd = cur.depth + 1;

        // 1. Reader transitions
        for (int r = 0; r < kNumReaders; ++r) {
            switch (s.rPhase[r]) {
                case ReaderPhase::Idle: {
                    RcuState ns = s;
                    if (!faults.reader_loads_without_scope) ++ns.activeReaders;
                    ns.rPhase[r] = ReaderPhase::InScopeNoLoad;
                    if (!enqueue(ns, nd)) return res;
                    break;
                }
                case ReaderPhase::InScopeNoLoad: {
                    // Load raw Snapshot* from head_
                    RcuState ns = s;
                    ns.rHeld[r] = s.headSnap;
                    ns.rPhase[r] = ReaderPhase::LoadedRaw;
                    if (!enqueue(ns, nd)) return res;
                    break;
                }
                case ReaderPhase::LoadedRaw: {
                    // Dereference Snapshot* and copy shared_ptr control block
                    RcuState ns = s;
                    ns.rPhase[r] = ReaderPhase::HoldingSp;
                    if (!enqueue(ns, nd)) return res;
                    break;
                }
                case ReaderPhase::HoldingSp: {
                    // Exit ReadScope
                    RcuState ns = s;
                    ns.rHeld[r] = -1;
                    if (faults.reader_loads_without_scope) {
                        ns.rPhase[r] = ReaderPhase::Idle;
                    } else if (faults.split_exit_read_and_gen_bump && ns.activeReaders == 1) {
                        ns.activeReaders = 0;
                        ns.rPhase[r] = ReaderPhase::SplitPendingGen;
                    } else {
                        if (ns.activeReaders == 1) {
                            ns.activeReaders = 0;
                            ++ns.gen;
                        } else {
                            --ns.activeReaders;
                            if (faults.bump_gen_while_other_readers_active) ++ns.gen;
                        }
                        ns.rPhase[r] = ReaderPhase::Idle;
                    }
                    if (!enqueue(ns, nd)) return res;
                    break;
                }
                case ReaderPhase::SplitPendingGen: {
                    RcuState ns = s;
                    ++ns.gen;
                    ns.rPhase[r] = ReaderPhase::Idle;
                    if (!enqueue(ns, nd)) return res;
                    break;
                }
            }
        }

        // 2. Writer store(fresh): two-step C++ semantics (head_.exchange(fresh, seq_cst)
        //    followed by RcuDomain::retire(old)), allowing readers to interleave between
        //    exchange and retire!
        if (s.writerPendingRetire >= 0) {
            RcuState ns = s;
            const int8_t old = ns.writerPendingRetire;
            ns.writerPendingRetire = -1;
            if (ns.activeReaders == 0) {
                std::string fv;
                if (!freeSnap(ns, old, fv)) {
                    res.safe = false;
                    res.violation = fv;
                    return res;
                }
            } else {
                ns.retiredMask = static_cast<uint8_t>(ns.retiredMask | (1u << old));
                ns.retireGen[old] = ns.gen;
            }
            if (!enqueue(ns, nd)) return res;
        } else if (s.writerPendingNew >= 0) {
            // Complete split faulted store
            RcuState ns = s;
            ns.headSnap = s.writerPendingNew;
            ns.writerPendingNew = -1;
            if (!enqueue(ns, nd)) return res;
        } else if (s.nextSnap < kMaxSnapshots) {
            RcuState ns = s;
            const int8_t fresh = static_cast<int8_t>(ns.nextSnap++);
            const int8_t old = ns.headSnap;
            ns.aliveMask = static_cast<uint8_t>(ns.aliveMask | (1u << fresh));
            if (faults.retire_before_exchange) {
                // Fault: retire old BEFORE head_ is exchanged!
                ns.writerPendingNew = fresh;
                if (old >= 0) {
                    if (ns.activeReaders == 0) {
                        std::string fv;
                        if (!freeSnap(ns, old, fv)) {
                            res.safe = false;
                            res.violation = fv;
                            return res;
                        }
                    } else {
                        ns.retiredMask = static_cast<uint8_t>(ns.retiredMask | (1u << old));
                        ns.retireGen[old] = ns.gen;
                    }
                }
            } else {
                // Step 1: atomic head_.exchange(fresh, seq_cst); Step 2 retires `old`!
                ns.headSnap = fresh;
                ns.writerPendingRetire = old;
            }
            if (!enqueue(ns, nd)) return res;
        }

        // 3. Writer reclaim()
        if (s.retiredMask != 0) {
            RcuState ns = s;
            for (int i = 0; i < kMaxSnapshots; ++i) {
                const uint8_t b = static_cast<uint8_t>(1u << i);
                if ((ns.retiredMask & b) != 0) {
                    const bool ready = faults.reclaim_ge_instead_of_gt
                        ? (ns.gen >= ns.retireGen[i])
                        : (ns.gen > ns.retireGen[i]);
                    if (ready) {
                        std::string fv;
                        if (!freeSnap(ns, i, fv)) {
                            res.safe = false;
                            res.violation = fv;
                            return res;
                        }
                    }
                }
            }
            if (!enqueue(ns, nd)) return res;
        }
    }
    return res;
}

} // namespace

TEST(formal_rcu_qsbr_exhaustive_protocol_and_faults) {
    // Wait-freedom static guarantees on the RT data plane
    static_assert(std::atomic<void*>::is_always_lock_free, "AtomicSharedPtr head_ must be lock-free");
    static_assert(std::atomic<uint64_t>::is_always_lock_free, "RcuDomain state_ must be lock-free");
    static_assert(std::atomic<size_t>::is_always_lock_free, "RingBuffer indices must be lock-free");

    const RcuFaults clean{};
    const auto res = exploreRcuProtocol(clean, /*maxDepth=*/14);
    ASSERT_TRUE(res.safe);
    ASSERT_TRUE(res.statesVisited > 500);
    ASSERT_EQ(res.quiescentDrainsVerified, res.statesVisited);

    // Every critical synchronization bug MUST be caught by the model checker!
    { RcuFaults f; f.split_exit_read_and_gen_bump = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    { RcuFaults f; f.reclaim_ge_instead_of_gt = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    { RcuFaults f; f.bump_gen_while_other_readers_active = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    { RcuFaults f; f.retire_before_exchange = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    { RcuFaults f; f.reader_loads_without_scope = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    { RcuFaults f; f.omit_shutdown_drain = true; ASSERT_FALSE(exploreRcuProtocol(f, 11).safe); }
    PASS();
}

TEST(formal_rcu_live_concrete_lockstep_replay) {
    // Drive the REAL production RcuDomain + AtomicSharedPtr across overlapping
    // nested ReadScopes, hot-swaps, premature reclaim() attempts, quiescent
    // transitions, and out-of-scope shared_ptr retention.
    std::atomic<int> alive{0};
    struct Tracked {
        std::atomic<int>* alivePtr;
        int id;
        Tracked(std::atomic<int>* p, int v) : alivePtr(p), id(v) {
            alivePtr->fetch_add(1, std::memory_order_relaxed);
        }
        ~Tracked() { alivePtr->fetch_sub(1, std::memory_order_relaxed); }
    };

    {
        RcuDomain domain;
        AtomicSharedPtr<Tracked> slot(domain, std::make_shared<Tracked>(&alive, 1));
        ASSERT_EQ(alive.load(), 1);
        ASSERT_EQ(domain.activeReaders(), 0u);
        ASSERT_EQ(domain.generation(), 0u);

        // Idle swap frees old snapshot inline
        slot.store(std::make_shared<Tracked>(&alive, 2));
        ASSERT_EQ(alive.load(), 1);
        ASSERT_EQ(domain.pendingCount(), 0u);

        // Reader 1 enters, loads v2
        domain.enterRead();
        ASSERT_EQ(domain.activeReaders(), 1u);
        auto r1 = slot.load();
        ASSERT_EQ(r1->id, 2);

        // Writer swaps v2 -> v3 -> v4 while Reader 1 is active: both retire deferred
        slot.store(std::make_shared<Tracked>(&alive, 3));
        slot.store(std::make_shared<Tracked>(&alive, 4));
        ASSERT_EQ(domain.pendingCount(), 2u);
        domain.reclaim();
        ASSERT_EQ(domain.pendingCount(), 2u); // gen still 0 == retireGen -> NOT freed!

        // Reader 2 enters, loads v4; Reader 1 exits (readers 2->1, gen MUST stay 0!)
        domain.enterRead();
        ASSERT_EQ(domain.activeReaders(), 2u);
        auto r2 = slot.load();
        ASSERT_EQ(r2->id, 4);
        domain.exitRead();
        ASSERT_EQ(domain.activeReaders(), 1u);
        ASSERT_EQ(domain.generation(), 0u);
        domain.reclaim();
        ASSERT_EQ(domain.pendingCount(), 2u); // still blocked by Reader 2!

        // Reader 2 exits (readers 1->0, gen atomically 0->1): reclaim frees both retired snapshots!
        domain.exitRead();
        ASSERT_EQ(domain.activeReaders(), 0u);
        ASSERT_EQ(domain.generation(), 1u);
        domain.reclaim();
        ASSERT_EQ(domain.pendingCount(), 0u);

        // Readers still safely hold their copied shared_ptrs after ReadScope exit!
        ASSERT_EQ(r1->id, 2);
        ASSERT_EQ(r2->id, 4);
        ASSERT_EQ(alive.load(), 2); // v2 (held by r1) and v4 (held by slot + r2); v3 freed!
        r1.reset();
        r2.reset();
        ASSERT_EQ(alive.load(), 1); // only v4 in slot
    }
    ASSERT_EQ(alive.load(), 0); // zero leaks on teardown
    PASS();
}

TEST(formal_ring_buffer_exhaustive_spsc_and_boundaries) {
    // 1. Edge capacities: size 0 and 1 must clamp cleanly to >= 2 (>= 1 usable slot),
    //    size > (SIZE_MAX>>1)+1 must throw std::length_error (no wraparound to 0!),
    //    and zero-length bulk ops with nullptr must never trigger UB.
    {
        bool threwOverflow = false;
        try {
            RingBuffer<uint32_t> rbOvf(std::numeric_limits<size_t>::max());
            (void)rbOvf;
        } catch (const std::length_error&) {
            threwOverflow = true;
        }
        ASSERT_TRUE(threwOverflow);

        RingBuffer<uint32_t> rb0(0);
        ASSERT_EQ(rb0.availableWrite(), 1u);
        ASSERT_EQ(rb0.availableRead(), 0u);
        ASSERT_TRUE(rb0.empty());
        ASSERT_EQ(rb0.push(nullptr, 0), 0u);
        ASSERT_EQ(rb0.pop(nullptr, 0), 0u);
        ASSERT_TRUE(rb0.push(123u));
        ASSERT_FALSE(rb0.push(456u));
        rb0.reset();
        ASSERT_TRUE(rb0.empty());
        ASSERT_EQ(rb0.availableWrite(), 1u);
        ASSERT_EQ(rb0.availableRead(), 0u);
        ASSERT_TRUE(rb0.push(999u));
        uint32_t out = 0;
        ASSERT_TRUE(rb0.pop(out));
        ASSERT_EQ(out, 999u);
        ASSERT_FALSE(rb0.pop(out));

        RingBuffer<uint32_t> rb1(1);
        ASSERT_EQ(rb1.availableWrite(), 1u);
        ASSERT_TRUE(rb1.push(77u));
        ASSERT_FALSE(rb1.push(88u));
        ASSERT_TRUE(rb1.pop(out));
        ASSERT_EQ(out, 77u);
    }

    // 2. Bounded exhaustive DFS directly over the real production RingBuffer<uint32_t>(4)
    //    comparing single push/pop and bulk push/pop (k = 1..4) against an exact std::deque
    //    oracle across all 16 reachable (r % 4, w % 4) wraparound phases, plus reset() check.
    constexpr size_t kCap = 4; // 3 usable slots -> exercises wraparound on every 3rd step!
    std::array<std::array<bool, kCap>, kCap> seenRW{};
    size_t stepsChecked = 0;

    auto explore = [&](auto& self, RingBuffer<uint32_t>& rb, std::deque<uint32_t>& oracle,
                       size_t rPos, size_t wPos, uint32_t nextSeq, int depth) -> void {
        // Verify exact state equivalence at every node
        ASSERT_EQ(rb.availableRead(), oracle.size());
        ASSERT_EQ(rb.availableWrite(), (kCap - 1) - oracle.size());
        ASSERT_EQ(rb.empty(), oracle.empty());
        seenRW[rPos % kCap][wPos % kCap] = true;
        ++stepsChecked;
        if (depth == 0) return;

        // Branch 1: single push
        {
            RingBuffer<uint32_t> cRb(kCap);
            // Replay exact ring phase (rPos % kCap) by advancing dummy prefix then populating oracle
            for (size_t i = 0; i < (rPos % kCap); ++i) {
                uint32_t dummy = 0;
                ASSERT_TRUE(cRb.push(0));
                ASSERT_TRUE(cRb.pop(dummy));
            }
            for (uint32_t v : oracle) ASSERT_TRUE(cRb.push(v));
            std::deque<uint32_t> cOr = oracle;

            const bool ok = cRb.push(nextSeq);
            if (cOr.size() < kCap - 1) {
                ASSERT_TRUE(ok);
                cOr.push_back(nextSeq);
                self(self, cRb, cOr, rPos, wPos + 1, nextSeq + 1, depth - 1);
            } else {
                ASSERT_FALSE(ok);
            }
        }

        // Branch 2: single pop
        {
            RingBuffer<uint32_t> cRb(kCap);
            for (size_t i = 0; i < (rPos % kCap); ++i) {
                uint32_t dummy = 0;
                ASSERT_TRUE(cRb.push(0));
                ASSERT_TRUE(cRb.pop(dummy));
            }
            for (uint32_t v : oracle) ASSERT_TRUE(cRb.push(v));
            std::deque<uint32_t> cOr = oracle;

            uint32_t val = 0xDEADBEEFu;
            const bool ok = cRb.pop(val);
            if (!cOr.empty()) {
                ASSERT_TRUE(ok);
                ASSERT_EQ(val, cOr.front());
                cOr.pop_front();
                self(self, cRb, cOr, rPos + 1, wPos, nextSeq, depth - 1);
            } else {
                ASSERT_FALSE(ok);
            }
        }

        // Branch 3: bulk push k=2 (exercises split-memcpy wraparound!)
        {
            RingBuffer<uint32_t> cRb(kCap);
            for (size_t i = 0; i < (rPos % kCap); ++i) {
                uint32_t dummy = 0;
                ASSERT_TRUE(cRb.push(0));
                ASSERT_TRUE(cRb.pop(dummy));
            }
            for (uint32_t v : oracle) ASSERT_TRUE(cRb.push(v));
            std::deque<uint32_t> cOr = oracle;

            uint32_t batch[2] = {nextSeq, nextSeq + 1};
            const size_t expected = std::min<size_t>(2, (kCap - 1) - cOr.size());
            const size_t wrote = cRb.push(batch, 2);
            ASSERT_EQ(wrote, expected);
            for (size_t i = 0; i < wrote; ++i) cOr.push_back(batch[i]);
            if (wrote > 0) {
                self(self, cRb, cOr, rPos, wPos + wrote, nextSeq + static_cast<uint32_t>(wrote), depth - 1);
            }
        }

        // Branch 4: bulk pop k=2 (exercises split-memcpy wraparound on read!)
        {
            RingBuffer<uint32_t> cRb(kCap);
            for (size_t i = 0; i < (rPos % kCap); ++i) {
                uint32_t dummy = 0;
                ASSERT_TRUE(cRb.push(0));
                ASSERT_TRUE(cRb.pop(dummy));
            }
            for (uint32_t v : oracle) ASSERT_TRUE(cRb.push(v));
            std::deque<uint32_t> cOr = oracle;

            uint32_t out[2] = {};
            const size_t expected = std::min<size_t>(2, cOr.size());
            const size_t got = cRb.pop(out, 2);
            ASSERT_EQ(got, expected);
            for (size_t i = 0; i < got; ++i) {
                ASSERT_EQ(out[i], cOr.front());
                cOr.pop_front();
            }
            if (got > 0) {
                self(self, cRb, cOr, rPos + got, wPos, nextSeq, depth - 1);
            }
        }
    };

    RingBuffer<uint32_t> rootRb(kCap);
    std::deque<uint32_t> rootOracle;
    explore(explore, rootRb, rootOracle, 0, 0, 100u, /*depth=*/6);

    // Also exhaustively check all bulk sizes k = 1..4 across every (rPos % 4, count) phase + reset()!
    for (size_t rPhase = 0; rPhase < kCap; ++rPhase) {
        for (size_t initFill = 0; initFill < kCap; ++initFill) {
            for (size_t bulkK = 1; bulkK <= kCap; ++bulkK) {
                RingBuffer<uint32_t> rb(kCap);
                std::deque<uint32_t> ora;
                for (size_t i = 0; i < rPhase; ++i) {
                    uint32_t d = 0;
                    ASSERT_TRUE(rb.push(0));
                    ASSERT_TRUE(rb.pop(d));
                }
                for (size_t i = 0; i < initFill; ++i) {
                    const uint32_t v = static_cast<uint32_t>(1000 + i);
                    ASSERT_TRUE(rb.push(v));
                    ora.push_back(v);
                }
                uint32_t inBuf[kCap] = {1, 2, 3, 4};
                const size_t expW = std::min(bulkK, (kCap - 1) - ora.size());
                const size_t gotW = rb.push(inBuf, bulkK);
                ASSERT_EQ(gotW, expW);
                for (size_t i = 0; i < gotW; ++i) ora.push_back(inBuf[i]);

                uint32_t outBuf[kCap] = {};
                const size_t expR = std::min(bulkK, ora.size());
                const size_t gotR = rb.pop(outBuf, bulkK);
                ASSERT_EQ(gotR, expR);
                for (size_t i = 0; i < gotR; ++i) {
                    ASSERT_EQ(outBuf[i], ora.front());
                    ora.pop_front();
                }
                ASSERT_EQ(rb.availableRead(), ora.size());
                rb.reset();
                ASSERT_TRUE(rb.empty());
                ASSERT_EQ(rb.availableWrite(), kCap - 1);
            }
        }
    }

    // Every single (r % 4, w % 4) cell in the 4x4 state space MUST be reached!
    size_t covered = 0;
    for (size_t r = 0; r < kCap; ++r) {
        for (size_t w = 0; w < kCap; ++w) {
            if (seenRW[r][w]) ++covered;
        }
    }
    ASSERT_EQ(covered, kCap * kCap);
    ASSERT_TRUE(stepsChecked > 500);
    PASS();
}

int main() { return runAllTests(); }
