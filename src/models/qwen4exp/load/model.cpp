#include "basalt/core/load_progress.hpp"
#include "basalt/model/rope_flags.hpp"
#include "basalt/models/qwen4exp/shared_names.hpp"
#include "models/qwen4exp/meta.hpp"
#include "context.hpp"

namespace basalt::models::qwen4exp::generate {

int model(Context& context) {
    auto& o = *context.o;
    auto& pack_files = *context.pack_files;
    auto& no_spec = *context.no_spec;
    auto& rope_cfg = *context.rope_cfg;
    auto& err = *context.err;

    basalt::core::LoadProgress::planning();
    basalt::core::ModelGeometry g;   // the model file's metadata sets it below
    int64_t K = 10;
    // THE ROPE CONFIG RESOLVES HERE, BEFORE ANY WEIGHT MOVES - the CLI and the model file have both spoken,
    // and `session_init` below builds the rope table from it and captures the kernels reading its constants
    // (rope_scaling.hpp); the only hard constraint is "set before that", and dying on a bad rope key beats
    // scanning gigabytes of shards first (precedence: basalt/model/rope_flags.hpp).
    {
        basalt::model::RopeKeys keys;   // the model file's rope keys, when it carries any
        {
            // the model file is the authority on its own MoE shape (a pruned variant has fewer experts);
            // everything else in the geometry is unchanged
            try {
                basalt::GgufFile model_gguf(o.native_shards.front());   // the metadata shard
                const std::string refused = geometry_from_meta(model_gguf, g);
                if (!refused.empty()) {
                    basalt::log::error("basalt generate", "%s: %s", o.model.c_str(), refused.c_str());
                    return 1;
                }
                select_shape(g);
                g.native_dense = o.native_dense;
                g.hc_bf16 = o.hc_bf16;
                K = g.n_expert_used;
                keys = basalt::model::rope_keys(model_gguf, "qwen4exp");
            } catch (const std::exception& e) {
                basalt::log::error("basalt generate", "reading the model's expert shape from %s: %s",
                             o.model.c_str(), e.what());
                return 1;
            }
        }
        if (!basalt::model::resolve_rope_scaling(o.rope, keys, o.max_context, "basalt generate", rope_cfg, err)) {
            basalt::log::error("basalt generate", "%s: %s", o.model.c_str(), err.c_str());
            return 2;
        }
        basalt::kernels::rope_scaling_set(rope_cfg);
    }
    basalt::core::LoadPlan reads;
    std::vector<std::function<bool(std::string&)>> after;
    basalt::core::Loader loader;
    {   // its copy streams on the cards whose weights are read before their caches are sized (the main card, a layer
        // split's stages), before anything is sized there; a tier card's come with its experts, after its slots are sized
        std::vector<int> devices;
        if (*context.multi_gpu) devices = o.gpus.peers();   // (the cut comes later; every card runs a stage)
        else if (context.tp != nullptr && context.tp->active) devices.push_back(context.tp->dev);
        devices.push_back(0);
        std::sort(devices.begin(), devices.end());
        devices.erase(std::unique(devices.begin(), devices.end()), devices.end());
        if (!loader.prepare(devices, err)) return fatal_start_error(err);
    }
    context.reads = &reads;
    context.after = &after;
    context.loader = &loader;
    basalt::core::NativeEmbed native_embed;
    {
        if ((o.spec < 2 && !no_spec) || (o.prefill_chunk <= 0 && o.tokens.size() > 1)) {
            basalt::log::error("basalt generate", "%s runs its experts in verify windows: it needs --spec T (T >= 2; "
                                 "--serve also takes 0) and --prefill CHUNK", o.model.c_str());
            return 2;
        }
        const auto embed_t0 = std::chrono::steady_clock::now();
        if (!native_embed.load(o.native_shards, g.n_embd, 248320, reads, err, o.ple_io == "vram")) {
            return fatal_start_error(err);
        }
        basalt::core::set_native_embed(&native_embed);
        if (o.ple_io == "vram")
            basalt::log::info("basalt generate", "full token embedding %s in VRAM (%.1f MiB)",
                               basalt::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0);
        else basalt::log::info("basalt generate", "%s %s (largest blob %.2f MB), token embedding "
                             "%s in mapped host memory (%.0f MiB, %.1f s), its first %lld rows in VRAM (%.1f MiB)",
                     o.model.c_str(), g.dense() ? "dense, no experts" : "experts", (double) basalt::kernels::cpu::expert_layout().max_blob / 1e6,
                     basalt::ggml_type_name((uint32_t) native_embed.type()), (double) native_embed.bytes() / 1048576.0,
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - embed_t0).count(),
                     (long long) native_embed.hot_rows(), (double) native_embed.hot_bytes() / 1048576.0);
    }
    // Tensors served from the source tensors are not also loaded into the weight arena.
    std::set<std::string> skip;
    if (!arena_skip(o.native_shards, context.model_file->meta(), pack_files, skip, err)) return fatal_start_error(err);
    std::vector<std::pair<int32_t, int32_t>> profile;
    double peer_hot_share = 0;   // the peer's share of the hot pairs the profile was reordered for (0: none)
    if (!o.expert_profile.empty()) {
        int64_t pslots = 0;
        if (!start_profile(o, g, profile, pslots, peer_hot_share, true, err)) return fatal_start_error(err);
        if (o.expert_cache == 0) o.expert_cache = -1;
        basalt::log::info("basalt generate", "profile %s: %zu ranked pairs, built for %lld slots",
                     o.expert_profile.c_str(), profile.size(), (long long) pslots);
    }
    // the whole ranking as loaded, the prior of --expert-profile-save's order (a layer split keeps only CUDA0's pairs
    // in `profile` below).  Empty without --expert-profile-save.
    std::vector<std::pair<int32_t, int32_t>> profile_loaded;
    if (!o.expert_profile_save.empty()) profile_loaded = profile;

    if (context.tp != nullptr && context.tp->active) context.tp->g_full = g;
    context.g = &g;
    context.K = &K;
    context.skip = &skip;
    context.profile = &profile;
    context.peer_hot_share = &peer_hot_share;
    context.profile_loaded = &profile_loaded;
    return layer_plan(context);
}

}
