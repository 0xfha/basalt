#pragma once

#include "basalt/core/exact_slots.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/program/flag_rules.hpp"
#include "basalt/program/gpu_select.hpp"

namespace basalt::models::qwen4exp::generate {

inline const char* ple_card_error(const std::string& mode, size_t cards) {
    return mode == "vram" && cards != 1 ? "--ple-io vram requires one GPU per engine" : nullptr;
}

// One reserve for the plan and the start. The table in VRAM fills the card, which a driver that pages cannot run full.
inline program::VramReserve start_reserve(bool given, int mib, bool a3b, bool paging, int floor, bool ple_vram) {
    const int unset = (a3b && !paging ? kQwen4A3bReserve.mib : kQwen4expReserve.mib) + (ple_vram && paging ? kQwen4PleVramPagingReserveMib : 0);
    return program::resolve_vram_reserve(given, mib, unset, floor);
}

struct Drafters {
    bool mtp = false, dflash2 = false, dmtp = false;
    std::string error;
};

// DMTP uses MTP for the first token and reads taps from the whole stack.
inline Drafters select_drafters(const core::ModelSources& src, program::GpuMode mode, const std::string& request) {
    using Mode = program::GpuMode;
    const bool mtp = !src.mtp_dense.empty() && !src.mtp_dense_index.empty() && !src.mtp_experts.empty();
    const bool whole = mode == Mode::One || mode == Mode::Peer;
    Drafters d;
    if (request == "dmtp") {
        if (src.dmtp.empty()) d.error = " has no dmtp section";
        else if (!mtp) d.error = " has no MTP drafter: the dmtp drafter needs it for its first token";
        else if (mode == Mode::Split) d.error = ": --drafter dmtp runs without a layer split";
        else if (mode == Mode::Tensor) d.error = ": --drafter dmtp runs without gpu-mode tensor";
    } else if (request == "dflash2" && src.dflash2.empty()) d.error = " has no dflash2 section";
    else if (request == "mtp" && !mtp) d.error = " has no MTP drafter";
    d.dmtp = whole && mtp && !src.dmtp.empty() && (request.empty() || request == "dmtp");
    d.dflash2 = !d.dmtp && !src.dflash2.empty() && (request.empty() || request == "dflash2");
    d.mtp = mtp && !d.dflash2;
    return d;
}

inline int64_t dmtp_cells(int64_t context) { return std::min<int64_t>(context, 262144); }

// An explicit count names a prefix of the ranked profile. `cap` is the count asked for: a split can lower `count` in
// units of the largest blob, whose bytes hold more of the smaller ones. The cache is filled before
// late allocations and growth of the elastic KV, which affect full-context residency.
inline int64_t profile_slots(const std::vector<int64_t>& blobs, int64_t count, uint64_t stride, uint64_t room,
                             bool automatic, std::string& refusal, int reserve_mib, int64_t cap) {
    const int64_t fit = core::blobs_within(blobs, std::min((uint64_t) count * stride, room), automatic ? INT64_MAX : cap);
    if (automatic) return fit;
    const int64_t asked = std::min<int64_t>(count, (int64_t) blobs.size());
    if (fit < asked && refusal.empty())
        refusal = core::exact_slots_refusal(count, fit, "", room + ((uint64_t) reserve_mib << 20), reserve_mib);
    return fit;
}

inline uint64_t profile_bytes(const std::vector<int64_t>& blobs, int64_t slots) {
    uint64_t bytes = 0;
    for (int64_t i = 0; i < slots && i < (int64_t) blobs.size(); ++i)
        bytes += ((uint64_t) blobs[(size_t) i] + 255) / 256 * 256;
    return bytes;
}

inline uint64_t split_host_mapping(uint64_t pinned, uint64_t host_kv, uint64_t ple) {
    return core::pin_mapping_bytes(pinned + host_kv + ple);
}

inline uint64_t split_expert_mapping(bool serve, bool resident, bool pin, uint64_t experts) {
    return serve && resident && pin ? core::pin_mapping_bytes(experts) : 0;
}

}  // namespace basalt::models::qwen4exp::generate
