#pragma once

#include "basalt/core/ram_load.hpp"
#include "basalt/model/memory_plan.hpp"
#include "pin_plan.hpp"

namespace basalt::models::qwen4exp {

inline bool automatic_ple(const std::string& mode, bool given, bool integrated) {
    return mode == "auto" || (!given && integrated && mode == "direct");
}

// Use the same pack reads and memory snapshot for each candidate. A RAM table also
// costs device mapping space, so ask for its own plan before committing to it.
template <class Plan>
model::MemoryPlan plan_auto_ple(const model::MemoryAsk& ask, uint64_t reserve, const generate::AutoPleInputs& device, Plan plan) {
    auto trial = ask;
    auto run = [&](const char* mode) {
        trial.req.ple_io = mode;
        model::MemoryPlan p;
        plan(trial, p);
        return p;
    };
    if (device.integrated) {
        auto ram = run("ram");
        auto ap = device;
        // Physical room already includes the leaf's capped reserve. Commit is host-wide.
        ap.ram_available = platform::ram_usable(ask.host_room, reserve, false);
        if (ap.commit_available)
            ap.commit_available = *ap.commit_available > reserve ? *ap.commit_available - reserve : 0;
        ap.table_bytes = ram.host.ple;
        ap.expert_bytes = ram.experts_total_bytes;
        if (ram.reason.empty() && ram.why.empty() && generate::auto_ple_in_ram(ap)) return ram;
        return run("direct");
    }
    // The leaf keeps its capped reserve. The host and ancestors keep the full reserve.
    const uint64_t extra = core::plan_reserve(reserve) - reserve;
    const auto fits = [&](const model::MemoryPlan& p, uint64_t usable) {
        return p.reason.empty() && p.why.empty() && extra <= usable && p.host.total() <= usable - extra;
    };
    if (ask.cards.size() == 1) {
        auto gpu = run("vram");
        if (fits(gpu, platform::ram_usable(ask.host_room, reserve, false)) && gpu.cards.size() == 1 && gpu.cards.front().ple) {
            model::settle(gpu);
            if (gpu.verdict == "fits") return gpu;
        }
    }
    auto ram = run("ram");
    if (ram.host.ple && fits(ram, ask.host_room.optional_pin_room(reserve))) return ram;
    return run("direct");
}

}  // namespace basalt::models::qwen4exp
