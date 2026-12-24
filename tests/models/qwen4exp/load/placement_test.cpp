#include "basalt/models/qwen4exp/decode/dmtp.hpp"
#include "basalt/models/qwen4exp/options.hpp"
#include "models/qwen4exp/cli/options.hpp"
#include "models/qwen4exp/load/placement.hpp"

#include <cstdio>

using namespace basalt::models::qwen4exp::generate;
using Mode = basalt::program::GpuMode;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

int main() {
    namespace qwen = basalt::models::qwen4exp;
    for (Mode mode : {Mode::One, Mode::Peer, Mode::Split, Mode::Tensor}) {
        qwen::Options o;
        o.serve = true;
        o.max_context = 8192;
        o.ple_io = "vram";
        o.gpus.mode = mode;
        o.gpus.cards.resize(mode == Mode::One ? 1 : 2);
        CHECK(!qwen::cli::prepare_input_options(o));
        CHECK(qwen::cli::validate_generation_options(o, mode == Mode::Split).value_or(0) == (mode == Mode::One ? 0 : 2));
        if (mode == Mode::Split) {
            o.gpus.diag_same = true;
            CHECK(qwen::cli::validate_generation_options(o, false).value_or(0) == 2);
        }
    }
    CHECK(ple_card_error("vram", 0));
    CHECK(ple_card_error("vram", 2));
    CHECK(ple_card_error("vram", 3));
    CHECK(!ple_card_error("ram", 2));
    CHECK(!ple_card_error("direct", 2));
    CHECK(!ple_card_error("auto", 2));
    CHECK(start_reserve(true, 0, true, false, 128, false).mib == 128);
    CHECK(start_reserve(true, 100, false, true, 256, false).mib == 256);
    CHECK(start_reserve(true, 1024, true, true, 256, false).mib == 1024);
    CHECK(start_reserve(false, 0, true, false, 128, false).mib == basalt::models::kQwen4A3bReserve.mib);
    CHECK(start_reserve(false, 0, true, true, 256, false).mib == basalt::models::kQwen4expReserve.mib);
    // The table in VRAM fills the card. A driver that pages device memory then needs more spare; a value given is kept.
    const int paged = basalt::models::kQwen4expReserve.mib + basalt::models::kQwen4PleVramPagingReserveMib;
    CHECK(start_reserve(false, 0, true, true, 256, true).mib == paged);
    CHECK(start_reserve(false, 0, false, true, 256, true).mib == paged);
    CHECK(start_reserve(false, 0, true, false, 128, true).mib == basalt::models::kQwen4A3bReserve.mib);
    CHECK(start_reserve(true, 700, true, true, 256, true).mib == 700);

    basalt::core::ModelSources src;
    src.dmtp.path = src.dflash2.path = "pack";
    CHECK(!select_drafters(src, Mode::One, "dmtp").error.empty());
    CHECK(select_drafters(src, Mode::One, "").dflash2);
    src.mtp_dense.path = src.mtp_dense_index.path = src.mtp_experts.path = "pack";
    for (Mode mode : {Mode::One, Mode::Peer}) {
        const auto d = select_drafters(src, mode, "");
        CHECK(d.error.empty() && d.mtp && d.dmtp && !d.dflash2);
        CHECK(select_drafters(src, mode, "dflash2").dflash2);
        CHECK(!select_drafters(src, mode, "mtp").dmtp);
    }
    for (Mode mode : {Mode::Split, Mode::Tensor}) {
        CHECK(select_drafters(src, mode, "").dflash2);
        CHECK(!select_drafters(src, mode, "dmtp").error.empty());
    }
    CHECK(dmtp_cells(8192) == 8192 && dmtp_cells(1048576) == 262144);
    basalt::core::ModelGeometry g{};
    g.n_embd = 2048;
    basalt::core::DmtpConfig dc;
    dc.layers = 2;
    dc.window = 1024;
    dc.block = dc.n_head = 8;
    dc.n_kv = 2;
    dc.head_dim = 128;
    dc.full_layers = {1};
    uint64_t weights = 0;
    auto bytes = [&](int64_t cells, int slots) {
        return basalt::core::DmtpDrafter::plan_bytes(dc, g, slots, 1000000, 0, dmtp_cells(cells),
                                                    basalt::core::DmtpWeights::Bf16, &weights);
    };
    const uint64_t small = bytes(8192, 1);
    CHECK(weights == 1000000 && small > weights);
    CHECK(bytes(16384, 1) > small && bytes(8192, 2) > small);
    const uint64_t limit = bytes(262144, 1);
    CHECK(bytes(1048576, 1) == limit);

    const std::vector<int64_t> blobs{257, 256, 128};
    std::string why;
    CHECK(profile_slots(blobs, 2, 512, 768, false, why, 128, 2) == 2 && why.empty());
    CHECK(profile_slots(blobs, 2, 512, 767, false, why, 128, 2) == 1);
    CHECK(why.find("--expert-cache 2: only 1") != std::string::npos);
    why = "KV floor";
    CHECK(profile_slots(blobs, 2, 512, 0, false, why, 128, 2) == 0 && why == "KV floor");
    why.clear();
    CHECK(profile_slots(blobs, 5, 512, 1024, false, why, 128, 5) == 3 && why.empty());
    CHECK(profile_slots(blobs, 2, 512, 1024, true, why, 128, 2) == 3 && why.empty());
    // Two largest blobs' bytes hold all three: the count asked for stops it, also after a split lowered the count.
    CHECK(profile_slots(blobs, 2, 512, 1024, false, why, 128, 2) == 2 && why.empty());
    CHECK(profile_slots(blobs, 2, 512, 1024, false, why, 128, 3) == 3 && why.empty());
    CHECK(profile_bytes(blobs, 2) == 768 && profile_bytes(blobs, 5) == 1024);
    const uint64_t direct = split_host_mapping(1ull << 30, 1ull << 29, 0);
    CHECK(split_host_mapping(1ull << 30, 1ull << 29, 11520258048ull) - direct == 22500504);
    CHECK(split_expert_mapping(true, true, true, 1ull << 34) == (1ull << 25));
    CHECK(split_expert_mapping(true, true, false, 1ull << 34) == 0);
    return 0;
}
