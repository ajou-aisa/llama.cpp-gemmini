// H3-0 planner of the paired Main/Residual GEMM: Main-derived I/J, the final
// common K, every scratchpad / ACC / Index / scale capacity, the K panels and
// their Index Windows (paired-auto.hpp). No RoCC command, no hardware access.

#include "paired-auto.hpp"
#ifdef GGML_POTAL_PROTOCOL
#include "protocol-session.hpp"
#endif
#if defined(POTAL_W4A4)
#include "include/potal-int4.h"
#endif
#include "trace/hw-window.hpp"
#include "trace/timeline.hpp"
#include "trace/issuer-profile.h"

#if defined(POTAL_PLANNING_DIAGNOSTICS)
#include "planning-profile.hpp"
#endif

#include "../../ggml-npu-common/quantization/common/mxint_scu.hpp"

#include <algorithm>
#include <chrono>
#if defined(__linux__)
#include <sched.h>
#endif
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>

namespace ggml::potal {

namespace {

// Overflow-safe size_t arithmetic: false when the result does not fit.
bool mul(size_t a, size_t b, size_t & out) {
    return !__builtin_mul_overflow(a, b, &out);
}

bool add(size_t a, size_t b, size_t & out) {
    return !__builtin_add_overflow(a, b, &out);
}

size_t tiles_of(size_t elements, size_t dim) {
    return elements / dim + (elements % dim != 0 ? 1 : 0);
}

// Largest multiple of `step` not above `value`.
size_t floor_to(size_t value, size_t step) {
    return value / step * step;
}

std::string num(size_t v) {
    return std::to_string((unsigned long long) v);
}

void explain(std::string * why, std::string text) {
    if (why != nullptr) {
        *why = std::move(text);
    }
}

constexpr size_t loop_ws_field_max = 65535; // 16-bit LOOP_WS tile counts

#if defined(POTAL_PLANNING_DIAGNOSTICS)
// Logical copied fields, not padding, vector headers, spare capacity or bus traffic.
// Inventory runs after the copy under its own diagnostic-only timing bucket.
struct planning_copy_extent {
    uint64_t bytes;
    uint64_t objects;
};

planning_copy_extent tile_copy_extent(const potal_paired_tile_plan & tile) {
    planning_copy_extent out{ 47 * sizeof(size_t) + 5 * sizeof(uint32_t) + sizeof(bool), 1 };
    out.bytes += tile.fragments.size() * 5 * sizeof(uint32_t);
    out.objects += tile.fragments.size() + tile.panels.size();
    out.bytes += tile.panels.size() * 12 * sizeof(size_t);
    for (const potal_paired_k_panel & panel : tile.panels) {
        out.bytes += panel.windows.size() * 8 * sizeof(size_t);
        out.objects += panel.windows.size();
    }
    return out;
}

planning_copy_extent execution_copy_extent(const potal_paired_execution_plan & plan) {
    planning_copy_extent out = tile_copy_extent(plan.tile);
    out.bytes += 10 * sizeof(size_t) +
                 potal_paired_pairs * (6 * sizeof(size_t) + sizeof(potal_paired_pair_phase) + 3 * sizeof(bool));
    out.objects += 1 + potal_paired_pairs;
    out.bytes += plan.residual_rows.size() * (sizeof(uint8_t) + sizeof(uint32_t));
    out.objects += plan.residual_rows.size();
    out.bytes += plan.ops.size() * (30 * sizeof(size_t) + sizeof(potal_paired_op_kind) + 3 * sizeof(bool));
    out.objects += plan.ops.size();
    for (const potal_paired_op & op : plan.ops) {
        out.bytes += op.deps.size() * (sizeof(size_t) + sizeof(bool));
        out.objects += op.deps.size();
    }
    out.bytes += plan.index_entries.size() * (5 * sizeof(size_t) + sizeof(bool));
    out.bytes += plan.scale_windows.size() * (11 * sizeof(size_t) + sizeof(bool));
    out.bytes += plan.residencies.size() * 13 * sizeof(size_t);
    out.bytes += plan.transitions.size() * (3 * sizeof(size_t) + 2 * sizeof(potal_paired_pair_phase));
    out.objects += plan.index_entries.size() + plan.scale_windows.size() +
                   plan.residencies.size() + plan.transitions.size();
    return out;
}
#endif

} // namespace

potal_paired_geometry potal_paired_hw_geometry() {
    potal_paired_geometry g;
    g.dim           = POTAL_HW_DIM;
    g.bank_num      = POTAL_HW_BANK_NUM;
    g.bank_rows     = POTAL_HW_BANK_ROWS;
    g.acc_rows      = POTAL_HW_ACC_ROWS;
    g.index_entries = POTAL_HW_INDEX_ENTRIES;
    g.scale_entries = POTAL_HW_SCALE_ENTRIES;
    g.work_ids      = POTAL_WORK_IDS_PER_LOOP;
    g.block_k       = residual::rmd::kBlockSize;
    return g;
}

potal_paired_pair_layout potal_paired_pair(size_t pair, const potal_paired_geometry & hw) {
    potal_paired_pair_layout l;
    l.pair             = pair;
    l.activation_bank  = 2 * pair;
    l.weight_bank      = 2 * pair + 1;
    l.activation_begin = l.activation_bank * hw.bank_rows;
    l.activation_end   = l.activation_begin + hw.bank_rows;
    l.weight_begin     = l.weight_bank * hw.bank_rows;
    l.weight_end       = l.weight_begin + hw.bank_rows;
    l.index_buffer     = pair;
    l.spad_id          = pair + 1;
    return l;
}

const char * potal_paired_status_name(potal_paired_status s) {
    switch (s) {
        case potal_paired_status::ok: return "OK";
        case potal_paired_status::invalid_argument: return "INVALID_ARGUMENT";
        case potal_paired_status::allocation_failure: return "ALLOCATION_FAILURE";
        case potal_paired_status::main_acc_capacity: return "MAIN_ACC_CAPACITY";
        case potal_paired_status::index_window_capacity: return "INDEX_WINDOW_CAPACITY";
        case potal_paired_status::residual_acc_capacity: return "RESIDUAL_ACC_CAPACITY";
        case potal_paired_status::weight_bank_capacity: return "WEIGHT_BANK_CAPACITY";
        case potal_paired_status::activation_bank_capacity: return "ACTIVATION_BANK_CAPACITY";
        case potal_paired_status::scale_window_capacity: return "SCALE_WINDOW_CAPACITY";
        case potal_paired_status::invalid_execution_plan: return "INVALID_EXECUTION_PLAN";
        case potal_paired_status::execution_failed: return "EXECUTION_FAILED";
    }
    return "?";
}

potal_paired_status potal_paired_fragments(const residual::decoded_packet & residual, size_t rows, size_t k,
                                           const potal_paired_geometry & hw, std::vector<potal_paired_fragment> & out,
                                           std::string * why, size_t * skipped) try {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_build(planning_profile::Site::fragment_build, planning_profile::Component::construction);
    planning_profile::Scope planning_input(planning_profile::Site::fragment_input, planning_profile::Component::validation);
#endif
    out.clear();
    if (skipped != nullptr) {
        *skipped = 0;
    }
    const size_t D = hw.dim, BK = hw.block_k;
    if (D == 0 || BK == 0 || BK % D != 0 || rows == 0 || k == 0 || k % BK != 0) {
        explain(why, "residual geometry: DIM, scale block, rows or K invalid");
        return potal_paired_status::invalid_argument;
    }
    if (residual.runs.empty() != residual.rows.empty()) {
        explain(why, "residual geometry: runs without rows or rows without runs");
        return potal_paired_status::invalid_argument;
    }
    const size_t blocks = k / BK;
    if (residual.runs.size() > blocks || residual.runs.size() > UINT32_MAX) {
        explain(why, "residual geometry: more runs than weight blocks");
        return potal_paired_status::invalid_argument;
    }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_input.finish();
#endif
    // Runs: block ids ascending below K / block_k, block-local K ascending below block_k.
    std::vector<potal_paired_fragment> fragments;
    size_t                             compact = 0;
    for (size_t ri = 0; ri < residual.runs.size(); ++ri) {
        const residual::run & r = residual.runs[ri];
        if (r.local_k.empty() || (ri != 0 && r.block_id <= residual.runs[ri - 1].block_id) || r.block_id >= blocks) {
            explain(why, "residual geometry: run " + num(ri) + " empty, out of order or beyond K");
            return potal_paired_status::invalid_argument;
        }
        for (size_t i = 0; i < r.local_k.size(); ++i) {
            if (r.local_k[i] >= BK || (i != 0 && r.local_k[i] <= r.local_k[i - 1])) {
                explain(why, "residual geometry: run " + num(ri) + " local K out of order or beyond the block");
                return potal_paired_status::invalid_argument;
            }
        }
        const size_t c = r.local_k.size();
        if (compact > UINT32_MAX - c) {
            explain(why, "residual geometry: compact K overflow");
            return potal_paired_status::invalid_argument;
        }
        for (size_t f = 0; f < c; f += D) {
            potal_paired_fragment fr;
            fr.run           = (uint32_t) ri;
            fr.block_id      = r.block_id;
            fr.compact_begin = (uint32_t) (compact + f);
            fr.local_begin   = (uint32_t) f;
            fr.count         = (uint32_t) std::min(D, c - f);
            fragments.push_back(fr);
        }
        compact += c;
    }
    if (compact != residual.k_compact) {
        explain(why, "residual geometry: k_compact " + num(residual.k_compact) + " != sum of run K " + num(compact));
        return potal_paired_status::invalid_argument;
    }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_rows(planning_profile::Site::fragment_rows, planning_profile::Component::validation);
#endif
    // Rows: strictly ascending (lane, source row), source rows inside the stripe.
    for (size_t i = 0; i < residual.rows.size(); ++i) {
        const residual::lane_row & row = residual.rows[i];
        if (row.source_row >= rows) {
            explain(why, "residual geometry: lane row " + num(i) + " beyond the stripe");
            return potal_paired_status::invalid_argument;
        }
        if (i != 0) {
            const residual::lane_row & prev = residual.rows[i - 1];
            if (row.lane < prev.lane || (row.lane == prev.lane && row.source_row <= prev.source_row)) {
                explain(why, "residual geometry: lane rows not ascending at row " + num(i));
                return potal_paired_status::invalid_argument;
            }
        }
    }
    size_t digits = 0;
    if (!residual.digits.empty() &&
        (!mul(residual.rows.size(), residual.k_compact, digits) || digits != residual.digits.size())) {
        explain(why, "residual geometry: digits do not cover rows x k_compact");
        return potal_paired_status::invalid_argument;
    }
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_rows.finish();
#endif
    // With the digits known, a fragment that is zero in every lane row contributes nothing: leave it out.
    if (!residual.digits.empty()) {
        std::vector<potal_paired_fragment> kept;
        for (const potal_paired_fragment & f : fragments) {
            bool nonzero = false;
            for (size_t row = 0; row < residual.rows.size() && !nonzero; ++row) {
                const int8_t * d = residual.digits.data() + row * residual.k_compact + f.compact_begin;
                for (uint32_t x = 0; x < f.count; ++x) {
                    if (d[x] != 0) {
                        nonzero = true;
                        break;
                    }
                }
            }
            if (nonzero) {
                kept.push_back(f);
            } else if (skipped != nullptr) {
                ++*skipped;
            }
        }
        fragments = std::move(kept);
    }
    out = std::move(fragments);
    return potal_paired_status::ok;
} catch (const std::bad_alloc &) {
    explain(why, "out of memory");
    return potal_paired_status::allocation_failure;
}

uint32_t potal_paired_fragment_original_k(const residual::decoded_packet & residual, const potal_paired_fragment & f,
                                          size_t x, const potal_paired_geometry & hw) {
    return f.block_id * (uint32_t) hw.block_k + residual.runs[f.run].local_k[f.local_begin + x];
}

bool potal_paired_resident_k(const potal_paired_k_panel & panel, size_t original_k, size_t * resident_k) {
    if (original_k < panel.k_begin || original_k - panel.k_begin >= panel.k_rows) {
        return false;
    }
    if (resident_k != nullptr) {
        *resident_k = original_k - panel.k_begin;
    }
    return true;
}

potal_paired_status potal_make_tile_plan(const potal_tile_plan & main, size_t rows, size_t n, size_t k,
                                         const residual::decoded_packet * residual, potal_paired_tile_plan & plan,
                                         std::string * why, const potal_paired_geometry & hw) try {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_build(planning_profile::Site::tile_build, planning_profile::Component::construction);
    planning_profile::Scope planning_input(planning_profile::Site::tile_input, planning_profile::Component::validation);
#endif
    plan = potal_paired_tile_plan{};
    if (why != nullptr) {
        why->clear();
    }
    const auto refuse = [&](potal_paired_status s, std::string text) {
        explain(why, std::move(text));
        return s;
    };
    const auto overflow = [&]() { return refuse(potal_paired_status::invalid_argument, "size arithmetic overflow"); };

    // 0. Geometry and request.
    const size_t D = hw.dim;
    if (D == 0 || hw.bank_num < 2 * potal_paired_pairs || hw.bank_rows == 0 || hw.acc_rows < 2 ||
        hw.scale_entries == 0 || hw.work_ids == 0 || hw.block_k == 0 || hw.block_k % D != 0) {
        return refuse(potal_paired_status::invalid_argument, "hardware geometry: DIM, banks, ACC, scale cache or scale block");
    }
    const uint32_t ppb = (uint32_t) (hw.block_k / D);
    if (rows == 0 || n == 0 || k == 0 || k % hw.block_k != 0) {
        return refuse(potal_paired_status::invalid_argument,
                      "shape: rows, n and k must be positive and k a multiple of the scale block " + num(hw.block_k));
    }
    const size_t i_tiles = tiles_of(rows, D), j_tiles = tiles_of(n, D), k_tiles = k / D;
    if (main.tile_I == 0 || main.tile_J == 0 || main.tile_K == 0 || main.passes_per_block != ppb ||
        main.tile_K % ppb != 0 || main.tile_J > j_tiles || main.tile_K > k_tiles || main.tile_I > loop_ws_field_max ||
        main.tile_J > loop_ws_field_max || main.tile_K > loop_ws_field_max) {
        return refuse(potal_paired_status::invalid_argument,
                      "Main plan: tile_I " + num(main.tile_I) + " tile_J " + num(main.tile_J) + " tile_K " +
                          num(main.tile_K) + " passes_per_block " + num(main.passes_per_block) +
                          " does not describe this shape");
    }
    plan.rows             = rows;
    plan.n                = n;
    plan.k                = k;
    plan.passes_per_block = ppb;
    plan.i_tiles          = i_tiles;
    plan.j_tiles          = j_tiles;
    plan.k_tiles          = k_tiles;
    if (main.tile_I < i_tiles) {
        return refuse(potal_paired_status::invalid_argument,
                      "rows " + num(rows) + " need " + num(i_tiles) + " I tiles; the Main plan's tile_I " +
                          num(main.tile_I) + " covers one I group of " + num(main.tile_I * D) +
                          " rows (one paired call executes one stripe: no I loop)");
    }
    plan.tile_I           = std::min(main.tile_I, i_tiles); // a tail stripe needs fewer I tiles
    plan.tile_J           = main.tile_J;
    plan.tile_K_main      = main.tile_K;
    const size_t tile_I = plan.tile_I, tile_J = plan.tile_J;

    // 1. Main output tiles: ACC0 and WorkIdsPerLoop (the Main tiler's limits, against hw).
    size_t main_out_tiles = 0;
    if (!mul(tile_I, tile_J, main_out_tiles) || !mul(main_out_tiles, D, plan.main_acc_rows)) {
        return overflow();
    }
    if (plan.main_acc_rows > hw.acc_rows / 2 || main_out_tiles > hw.work_ids) {
        return refuse(potal_paired_status::main_acc_capacity,
                      "Main ACC0: " + num(tile_I) + " x " + num(tile_J) + " tiles = " + num(plan.main_acc_rows) +
                          " rows, ACC0 " + num(hw.acc_rows / 2) + " rows, work IDs " + num(hw.work_ids));
    }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_input.finish();
#endif
    // 2. Residual geometry: lane rows, fragments, the largest Index Window.
    const bool has_residual = residual != nullptr && !(residual->rows.empty() && residual->runs.empty());
    if (has_residual) {
        const potal_paired_status fs =
            potal_paired_fragments(*residual, rows, k, hw, plan.fragments, why, &plan.residual_zero_fragments);
        if (fs != potal_paired_status::ok) {
            return fs;
        }
        if (hw.index_entries < D) {
            return refuse(potal_paired_status::index_window_capacity,
                          "Index Table: " + num(hw.index_entries) + " entries hold no DIM " + num(D) + " fragment");
        }
        if (plan.fragments.empty() && !residual->rows.empty()) {
            return refuse(potal_paired_status::invalid_argument,
                          "residual geometry: " + num(residual->rows.size()) + " lane rows but every fragment is zero");
        }
        plan.residual             = true;
        plan.residual_lane_rows   = residual->rows.size();
        plan.residual_row_tiles   = tiles_of(plan.residual_lane_rows, D);
        plan.residual_pad_I       = plan.residual_row_tiles * D - plan.residual_lane_rows;
        plan.residual_k_compact   = residual->k_compact;
        plan.fragments_per_window = std::min(hw.index_entries / D, plan.fragments.size());
        size_t res_out_tiles      = 0;
        if (!mul(plan.residual_row_tiles, tile_J, res_out_tiles) || !mul(res_out_tiles, D, plan.residual_acc_rows)) {
            return overflow();
        }
        if (plan.residual_acc_rows > hw.acc_rows / 2 || res_out_tiles > hw.work_ids ||
            plan.residual_row_tiles > loop_ws_field_max) {
            return refuse(potal_paired_status::residual_acc_capacity,
                          "Residual ACC1: " + num(plan.residual_lane_rows) + " lane rows = " +
                              num(plan.residual_row_tiles) + " row tiles x " + num(tile_J) + " J tiles = " +
                              num(plan.residual_acc_rows) + " rows, ACC1 " + num(hw.acc_rows / 2) +
                              " rows, work IDs " + num(hw.work_ids) + " (Main tile_I " + num(tile_I) + " is kept)");
        }
        size_t window_tiles = 0;
        if (!mul(plan.residual_row_tiles, plan.fragments_per_window, window_tiles) ||
            !mul(window_tiles, D, plan.residual_a_rows)) {
            return overflow();
        }
        size_t res_slots = 0;
        if (!mul(plan.fragments_per_window, tile_J, res_slots) || res_slots > UINT32_MAX) {
            return overflow();
        }
        plan.scale_slots_residual = (uint32_t) res_slots;
    }

    // 3. K limits, in DIM tiles of whole scale blocks.
    size_t weight_tile_rows = 0, main_tile_rows = 0;
    if (!mul(tile_J, D, weight_tile_rows) || !mul(tile_I, D, main_tile_rows)) {
        return overflow();
    }
    const auto k_limit = [&](size_t capacity_rows, size_t rows_per_k_tile) {
        return floor_to(capacity_rows / rows_per_k_tile, ppb);
    };
    const auto scale_limit = [&](size_t reserved_slots) -> size_t {
        if (reserved_slots > hw.scale_entries) {
            return 0;
        }
        size_t tiles = 0;
        return mul((hw.scale_entries - reserved_slots) / tile_J, ppb, tiles) ? tiles : loop_ws_field_max;
    };
    const size_t limit_weight       = k_limit(hw.bank_rows, weight_tile_rows);
    const size_t limit_act_main     = k_limit(hw.bank_rows, main_tile_rows);
    const size_t limit_act_residual = k_limit(hw.bank_rows > plan.residual_a_rows ? hw.bank_rows - plan.residual_a_rows : 0,
                                              main_tile_rows);
    const size_t limit_scale_main     = scale_limit(0);
    const size_t limit_scale_residual = scale_limit(plan.scale_slots_residual);
    plan.tile_K_weight_limit          = limit_weight;
    plan.tile_K_activation_limit      = limit_act_residual;
    plan.tile_K_scale_limit           = limit_scale_residual;
    plan.tile_K_hardware_limit        = std::min({ limit_weight, limit_act_main, limit_scale_main });
    plan.tile_K_residual_limit        = std::min({ limit_weight, limit_act_residual, limit_scale_residual });
    plan.tile_K = std::min({ plan.tile_K_main, plan.tile_K_residual_limit, plan.tile_K_hardware_limit });
    if (plan.tile_K == 0) {
        const std::string limits = "tile_I " + num(tile_I) + " tile_J " + num(tile_J) + ": K limits weight " +
                                   num(limit_weight) + " activation " + num(limit_act_residual) + " (Residual A " +
                                   num(plan.residual_a_rows) + " of " + num(hw.bank_rows) + " rows) scale " +
                                   num(limit_scale_residual) + " (Residual slots " + num(plan.scale_slots_residual) +
                                   " of " + num(hw.scale_entries) + ") tiles; one scale block = " + num(ppb) + " tiles";
        if (limit_weight == 0) {
            return refuse(potal_paired_status::weight_bank_capacity, "weight bank: " + limits);
        }
        if (limit_act_residual == 0) {
            return refuse(potal_paired_status::activation_bank_capacity, "activation bank: " + limits);
        }
        return refuse(potal_paired_status::scale_window_capacity, "scale cache: " + limits);
    }

    // 4. The Main execution plan with the final K (chunk counts, padding) through the
    //    existing frozen-plan path; its own limits are the built hardware's.
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_frozen(planning_profile::Site::tile_frozen, planning_profile::Component::validation);
#endif
    const potal_status frozen = potal_frozen_plan(rows, n, k, tile_I, tile_J, plan.tile_K, ppb, &plan.main);
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_frozen.finish();
#endif
    if (frozen != POTAL_OK) {
        return refuse(potal_paired_status::invalid_argument,
                      std::string("potal_frozen_plan refused tile_K ") + num(plan.tile_K) + ": POTAL_" +
                          potal_status_name(frozen));
    }
    plan.j_groups = plan.main.J0;
    plan.k_panels = plan.main.K0;
    plan.pad_I    = plan.main.pad_I;
    plan.pad_J    = plan.main.pad_J;

    // 5. Footprints of the largest panel.
    size_t main_a_tiles = 0, slots_main = 0, a_total = 0;
    if (!mul(tile_I, plan.tile_K, main_a_tiles) || !mul(main_a_tiles, D, plan.main_a_rows) ||
        !mul(plan.tile_K, weight_tile_rows, plan.weight_rows) || !mul(plan.tile_K / ppb, tile_J, slots_main) ||
        slots_main > UINT32_MAX || !add(plan.main_a_rows, plan.residual_a_rows, a_total)) {
        return overflow();
    }
    plan.residual_a_offset_tiles = main_a_tiles;
    plan.scale_slots_main        = (uint32_t) slots_main;
    if (a_total > hw.bank_rows || plan.weight_rows > hw.bank_rows || plan.scale_slots_main > hw.scale_entries ||
        (size_t) plan.scale_slots_main + plan.scale_slots_residual > hw.scale_entries) {
        return refuse(potal_paired_status::invalid_argument, "internal: footprint exceeds a limit it was derived from");
    }

    // 6. K panels and their Index Windows.
    plan.panels.reserve(plan.k_panels);
    size_t fi = 0; // next unassigned fragment
    for (size_t p = 0; p < plan.k_panels; ++p) {
        potal_paired_k_panel panel;
        panel.index       = p;
        panel.k_tiles     = std::min(plan.tile_K, k_tiles - p * plan.tile_K);
        panel.k_begin     = p * plan.tile_K * D;
        panel.k_rows      = panel.k_tiles * D;
        panel.block_begin = panel.k_begin / hw.block_k;
        panel.block_end   = (panel.k_begin + panel.k_rows) / hw.block_k;
        panel.weight_rows = panel.k_tiles * weight_tile_rows;
        panel.main_a_rows = panel.k_tiles * main_tile_rows;

        panel.fragment_begin = fi;
        while (fi < plan.fragments.size() && plan.fragments[fi].block_id < panel.block_end) {
            panel.residual_k_compact += plan.fragments[fi].count;
            ++fi;
        }
        panel.fragment_end = fi;

        for (size_t f0 = panel.fragment_begin; f0 < panel.fragment_end; f0 += plan.fragments_per_window) {
            potal_paired_index_window w;
            w.index          = panel.windows.size();
            w.fragment_begin = f0;
            w.fragment_end   = std::min(f0 + plan.fragments_per_window, panel.fragment_end);
            w.k_tiles        = w.fragment_end - w.fragment_begin;
            w.active_rows    = (w.k_tiles - 1) * D + plan.fragments[w.fragment_end - 1].count;
            w.pad_k          = w.k_tiles * D - w.active_rows;
            for (size_t f = w.fragment_begin; f + 1 < w.fragment_end; ++f) {
                w.filler_slots += D - plan.fragments[f].count;
            }
            w.a_rows = plan.residual_row_tiles * w.k_tiles * D;
            if (w.active_rows > hw.index_entries || w.a_rows > plan.residual_a_rows) {
                return refuse(potal_paired_status::invalid_argument, "internal: Index Window exceeds its reservation");
            }
            panel.residual_a_rows = std::max(panel.residual_a_rows, w.a_rows);
            plan.residual_filler_slots += w.filler_slots;
            panel.windows.push_back(w);
        }
        plan.residual_windows += panel.windows.size();
        if (plan.residual && panel.windows.empty()) {
            plan.residual_empty_panels++;
        }
        plan.panels.push_back(std::move(panel));
    }
    if (fi != plan.fragments.size()) {
        return refuse(potal_paired_status::invalid_argument, "internal: residual fragments beyond the last K panel");
    }
    return potal_paired_status::ok;
} catch (const std::bad_alloc &) {
    explain(why, "out of memory");
    return potal_paired_status::allocation_failure;
}

// ---- execution plan (H3-1) ---------------------------------------------------------------

const char * potal_paired_op_name(potal_paired_op_kind k) {
    switch (k) {
        case potal_paired_op_kind::load_main_a: return "LOAD_MAIN_A";
        case potal_paired_op_kind::load_weight: return "LOAD_WEIGHT";
        case potal_paired_op_kind::scale_program: return "SCALE_PROGRAM";
        case potal_paired_op_kind::main_gemm: return "MAIN_GEMM";
        case potal_paired_op_kind::load_residual_a: return "LOAD_RESIDUAL_A";
        case potal_paired_op_kind::index_program: return "INDEX_PROGRAM";
        case potal_paired_op_kind::residual_gemm: return "RESIDUAL_GEMM";
        case potal_paired_op_kind::scale_release: return "SCALE_RELEASE";
        case potal_paired_op_kind::acc_complete: return "ACC_COMPLETE";
        case potal_paired_op_kind::pair_retire: return "PAIR_RETIRE";
    }
    return "?";
}

const char * potal_paired_pair_phase_name(potal_paired_pair_phase p) {
    switch (p) {
        case potal_paired_pair_phase::free: return "FREE";
        case potal_paired_pair_phase::loading: return "LOADING";
        case potal_paired_pair_phase::resident: return "RESIDENT";
        case potal_paired_pair_phase::retired: return "RETIRED";
    }
    return "?";
}

std::string potal_paired_op_text(const potal_paired_op & op) {
    std::string t = "#" + num(op.id) + " " + potal_paired_op_name(op.kind) + " r" + num(op.residency) + " g" +
                    num(op.j_group) + " p" + num(op.panel) + " pair" + num(op.pair);
    if (op.window != potal_paired_no_index) {
        t += " w" + num(op.window);
    }
    switch (op.kind) {
        case potal_paired_op_kind::load_main_a:
        case potal_paired_op_kind::load_residual_a:
            t += " A sp[" + num(op.a_sp_begin) + "," + num(op.a_sp_begin + op.a_sp_rows) + ") offset " +
                 num(op.a_offset_tiles) + " tiles";
            break;
        case potal_paired_op_kind::load_weight:
            t += " B sp[" + num(op.b_sp_begin) + "," + num(op.b_sp_begin + op.b_sp_rows) + ") gen " +
                 num(op.weight_generation);
            break;
        case potal_paired_op_kind::main_gemm:
        case potal_paired_op_kind::residual_gemm:
            t += " " + num(op.i_tiles) + "x" + num(op.j_tiles) + "x" + num(op.k_tiles) + " pad " + num(op.pad_i) +
                 "/" + num(op.pad_j) + "/" + num(op.pad_k) + " ACC" + num(op.acc_bank) + " epoch " +
                 num(op.acc_epoch) + (op.first ? " first" : "") + (op.last ? " last" : "") + " scale w" +
                 num(op.scale_window) + " work " + num(op.work_ids);
            break;
        case potal_paired_op_kind::index_program:
            t += " buffer " + num(op.index_buffer) + " bBase " + num(op.index_b_base) + " jTiles " +
                 num(op.index_j_tiles) + " sourceKRows " + num(op.index_source_k_rows) + " active " +
                 num(op.index_active_rows) + " entries [" + num(op.entry_begin) + "," + num(op.entry_end) + ")";
            break;
        case potal_paired_op_kind::scale_program:
        case potal_paired_op_kind::scale_release: t += " scale w" + num(op.scale_window); break;
        case potal_paired_op_kind::acc_complete:
            t += " ACC" + num(op.acc_bank) + " epoch " + num(op.acc_epoch) +
                 (op.reconstruction_required ? " reconstruct" : "");
            break;
        case potal_paired_op_kind::pair_retire: break;
    }
    for (const potal_paired_dep & d : op.deps) {
        t += (d.complete ? " <complete #" : " <#") + num(d.op);
    }
    return t;
}

namespace {

constexpr size_t no_index = potal_paired_no_index;

struct plan_builder {
    const potal_paired_tile_plan &   tile;
    const residual::decoded_packet * residual;
    const potal_paired_geometry &    hw;
    potal_paired_execution_plan      plan;
    size_t                           next_generation = 1;
    size_t                           last_main_release = no_index, last_residual_release = no_index;
    size_t                           last_indexed_gemm[potal_paired_pairs] = { no_index, no_index };

    plan_builder(const potal_paired_tile_plan & t, const residual::decoded_packet * r, const potal_paired_geometry & g) :
        tile(t),
        residual(r),
        hw(g) {}

    size_t add(potal_paired_op op) {
        op.id = plan.ops.size();
        plan.ops.push_back(std::move(op));
        return plan.ops.back().id;
    }

    void dep(size_t op, size_t on, bool complete) {
        if (on == no_index) {
            return;
        }
        plan.ops[op].deps.push_back({ on, complete });
        plan.complete_deps += complete ? 1 : 0;
    }

    void transition(size_t op, size_t pair, potal_paired_pair_phase to, size_t residency) {
        potal_paired_pair_state & st = plan.pairs[pair];
        plan.transitions.push_back({ op, pair, st.phase, to, residency });
        st.phase     = to;
        st.residency = residency;
    }

    potal_paired_op base(potal_paired_op_kind kind, const potal_paired_residency & r) {
        potal_paired_op op;
        op.kind              = kind;
        op.j_group           = r.j_group;
        op.panel             = r.panel;
        op.residency         = r.index;
        op.pair              = r.pair;
        op.weight_generation = r.index;
        return op;
    }

    size_t scale_window(bool residual_window, size_t residency, size_t window, size_t base, size_t blocks, size_t j_tiles) {
        potal_paired_scale_window w;
        w.index      = plan.scale_windows.size();
        w.residual   = residual_window;
        w.residency  = residency;
        w.window     = window;
        w.slot_base  = base;
        w.blocks     = blocks;
        w.j_tiles    = j_tiles;
        w.slots      = blocks * j_tiles;
        w.generation = next_generation++;
        plan.scale_windows.push_back(w);
        return w.index;
    }

    // Retire residency r: its pair may take another panel once every consumer completed.
    void retire(potal_paired_residency & r) {
        potal_paired_op op = base(potal_paired_op_kind::pair_retire, r);
        const size_t    id = add(op);
        plan.ops[id].deps.reserve(1 + r.windows);
        dep(id, r.main_gemm_op, true);
        for (size_t o = r.first_residual_op; r.first_residual_op != no_index && o <= r.last_residual_op; ++o) {
            if (plan.ops[o].kind == potal_paired_op_kind::residual_gemm && plan.ops[o].residency == r.index) {
                dep(id, o, true);
            }
        }
        r.retire_op = id;
        plan.pair_retires++;
        transition(id, r.pair, potal_paired_pair_phase::retired, r.index);
        potal_paired_pair_state & st = plan.pairs[r.pair];
        st.weight_valid = st.main_a_valid = st.residual_a_valid = false;
        st.pending_main = st.pending_residual = 0;
    }
};

} // namespace

potal_paired_status potal_make_execution_plan(const potal_paired_tile_plan & tile,
                                              const residual::decoded_packet * residual,
                                              potal_paired_execution_plan & out, std::string * why,
                                              const potal_paired_geometry & hw) try {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_build(planning_profile::Site::execution_build, planning_profile::Component::construction);
    planning_profile::Scope planning_input(planning_profile::Site::execution_input, planning_profile::Component::validation);
#endif
    if (why != nullptr) {
        why->clear();
    }
    const auto refuse = [&](potal_paired_status s, std::string text) {
        explain(why, std::move(text));
        return s;
    };
    const size_t D = hw.dim;
    if (D == 0 || tile.tile_K == 0 || tile.tile_I == 0 || tile.tile_J == 0 || tile.passes_per_block == 0 ||
        tile.k_panels == 0 || tile.j_groups == 0 || tile.panels.size() != tile.k_panels ||
        tile.main.K0 != tile.k_panels || tile.main.J0 != tile.j_groups || tile.main.tile_K != tile.tile_K ||
        tile.main.tile_I != tile.tile_I || tile.main.tile_J != tile.tile_J || hw.bank_num < 2 * potal_paired_pairs ||
        hw.block_k != tile.passes_per_block * D) {
        return refuse(potal_paired_status::invalid_argument, "tile plan incomplete or not of this geometry");
    }
    if (tile.residual) {
        if (residual == nullptr || residual->rows.size() != tile.residual_lane_rows ||
            residual->k_compact != tile.residual_k_compact || tile.residual_row_tiles == 0) {
            return refuse(potal_paired_status::invalid_argument, "tile plan has a residual the decoded packet does not match");
        }
        for (const potal_paired_fragment & f : tile.fragments) {
            if (f.run >= residual->runs.size() || f.local_begin + f.count > residual->runs[f.run].local_k.size() ||
                f.count == 0 || f.count > D) {
                return refuse(potal_paired_status::invalid_argument, "tile plan fragment outside the decoded packet");
            }
        }
    } else if (tile.residual_windows != 0 || !tile.fragments.empty()) {
        return refuse(potal_paired_status::invalid_argument, "tile plan without residual carries residual work");
    }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_input.finish();
#endif
    plan_builder b(tile, residual, hw);
    {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_profile::Scope planning_copy(planning_profile::Site::builder_tile_copy, planning_profile::Component::copy);
#endif
        b.plan.tile = tile;
#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_copy.finish();
        planning_profile::Scope inventory(planning_profile::Site::payload_inventory, planning_profile::Component::instrumentation);
        const planning_copy_extent extent = tile_copy_extent(b.plan.tile);
        planning_copy.add_bytes(extent.bytes, extent.objects);
#endif
    }
    if (tile.residual) {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_profile::Scope planning_copy(planning_profile::Site::builder_rows_copy, planning_profile::Component::copy);
#endif
        b.plan.residual_rows = residual->rows;
#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_copy.finish();
        planning_profile::Scope inventory(planning_profile::Site::payload_inventory, planning_profile::Component::instrumentation);
        planning_copy.add_bytes(b.plan.residual_rows.size() * (sizeof(uint8_t) + sizeof(uint32_t)),
                                b.plan.residual_rows.size());
#endif
    }
    for (size_t q = 0; q < potal_paired_pairs; ++q) {
        b.plan.pairs[q].pair = q;
    }

    // The ACC1 chain of every J group: first / last (panel, window) with residual work.
    size_t first_panel = no_index, first_window = no_index, last_panel = no_index, last_window = no_index;
#if defined(POTAL_W4A4)
    size_t windows = 0, entries = 0;
    bool sized = true;
#endif
    for (const potal_paired_k_panel & panel : tile.panels) {
#if defined(POTAL_W4A4)
        sized = sized && add(windows, panel.windows.size(), windows);
        for (const potal_paired_index_window & window : panel.windows) {
            // Count emitted entries, including filler before the last fragment.
            // Malformed geometry is still handled by the ordinary builder/validator.
            size_t count = 0;
            sized = sized && window.fragment_begin < window.fragment_end &&
                    window.fragment_end <= tile.fragments.size() &&
                    mul(window.fragment_end - window.fragment_begin - 1, D, count) &&
                    add(count, tile.fragments[window.fragment_end - 1].count, count) &&
                    add(entries, count, entries);
        }
#endif
        if (panel.windows.empty()) {
            continue;
        }
        if (first_panel == no_index) {
            first_panel  = panel.index;
            first_window = 0;
        }
        last_panel  = panel.index;
        last_window = panel.windows.size() - 1;
    }
#if defined(POTAL_W4A4)
    // Each residency emits six ops and three transitions; each residual
    // window adds five ops. ACC0 and, when present, ACC1 complete once per J.
    // These are capacity hints only: leave unsafe sizes to the existing path.
    size_t residencies = 0, scales = 0, transitions = 0, ops = 0, residual_ops = 0, completes = 0;
    if (sized && mul(tile.j_groups, tile.k_panels, residencies) &&
        mul(tile.j_groups, windows, windows) &&
        add(residencies, windows, scales) && mul(residencies, 3, transitions) &&
        mul(residencies, 6, ops) && mul(windows, 5, residual_ops) &&
        add(ops, residual_ops, ops) && mul(tile.j_groups, first_panel != no_index ? 2 : 1, completes) &&
        add(ops, completes, ops) &&
        ops <= b.plan.ops.max_size() && entries <= b.plan.index_entries.max_size() &&
        scales <= b.plan.scale_windows.max_size() && residencies <= b.plan.residencies.max_size() &&
        transitions <= b.plan.transitions.max_size()) {
        b.plan.ops.reserve(ops);
        b.plan.index_entries.reserve(entries);
        b.plan.scale_windows.reserve(scales);
        b.plan.residencies.reserve(residencies);
        b.plan.transitions.reserve(transitions);
    }
#endif
    const size_t last_J = tile.j_tiles - (tile.j_groups - 1) * tile.tile_J;

    for (size_t g = 0; g < tile.j_groups; ++g) {
#if defined(POTAL_W4A4)
        // Every J group uses the same panel/window Index payload. Only the
        // per-op Index header (B base, J width, buffer) changes between groups.
        size_t entry_cursor = 0;
#endif
        const size_t j_tiles_g = g + 1 == tile.j_groups ? last_J : tile.tile_J;
        const size_t pad_j     = g + 1 == tile.j_groups ? tile.pad_J : 0;
        for (size_t p = 0; p < tile.k_panels; ++p) {
            const potal_paired_k_panel &   panel  = tile.panels[p];
            const size_t                   r      = g * tile.k_panels + p;
            const size_t                   q      = r % potal_paired_pairs;
            const potal_paired_pair_layout layout = potal_paired_pair(q, hw);
            potal_paired_residency         res;
            res.index   = r;
            res.j_group = g;
            res.panel   = p;
            res.pair    = q;
            res.j_tiles = j_tiles_g;
            res.cols    = j_tiles_g * D - pad_j;

            // 0. The pair's previous residency must be retired before its banks are rewritten.
            size_t retire_dep = no_index;
            if (r >= potal_paired_pairs) {
                potal_paired_residency & prev = b.plan.residencies[r - potal_paired_pairs];
                b.retire(prev);
                retire_dep = prev.retire_op;
            }

            // 1. Main scale window: slots [0, blocks * j_tiles), a new generation after the previous Main release.
            const size_t main_blocks = panel.k_tiles / tile.passes_per_block;
            const size_t sw_main     = b.scale_window(false, r, no_index, 0, main_blocks, j_tiles_g);
            {
                potal_paired_op op = b.base(potal_paired_op_kind::scale_program, res);
                op.scale_window    = sw_main;
                const size_t id    = b.add(op);
                b.dep(id, b.last_main_release, false);
                b.plan.scale_windows[sw_main].program_op = id;
                b.plan.scale_programs++;
            }

            // 2. Loads of the Main LOOP_WS: A from the bank start, B rear-placed in the weight bank.
            const size_t main_a_rows = tile.tile_I * panel.k_tiles * D;
            const size_t b_rows      = panel.k_tiles * j_tiles_g * D;
            const size_t b_begin     = layout.weight_end - b_rows;
            size_t       load_a = 0, load_b = 0;
            {
                potal_paired_op op = b.base(potal_paired_op_kind::load_main_a, res);
                op.i_tiles         = tile.tile_I;
                op.k_tiles         = panel.k_tiles;
                op.a_sp_begin      = layout.activation_begin;
                op.a_sp_rows       = main_a_rows;
                load_a             = b.add(op);
                b.dep(load_a, retire_dep, false);
                b.transition(load_a, q, potal_paired_pair_phase::loading, r);
                b.plan.pairs[q].main_a_valid = true;
            }
            {
                potal_paired_op op = b.base(potal_paired_op_kind::load_weight, res);
                op.j_tiles         = j_tiles_g;
                op.k_tiles         = panel.k_tiles;
                op.b_sp_begin      = b_begin;
                op.b_sp_rows       = b_rows;
                load_b             = b.add(op);
                b.dep(load_b, retire_dep, false);
                b.plan.pairs[q].weight_valid = true;
                b.plan.weight_loads++;
            }
            res.load_weight_op = load_b;

            // 3. Main GEMM into ACC0 (epoch = J group): first on panel 0, last on the last panel.
            {
                potal_paired_op op = b.base(potal_paired_op_kind::main_gemm, res);
                op.i_tiles         = tile.tile_I;
                op.j_tiles         = j_tiles_g;
                op.k_tiles         = panel.k_tiles;
                op.pad_i           = tile.pad_I;
                op.pad_j           = pad_j;
                op.pad_k           = 0;
                op.a_sp_begin      = layout.activation_begin;
                op.a_sp_rows       = main_a_rows;
                op.b_sp_begin      = b_begin;
                op.b_sp_rows       = b_rows;
                op.scale_window    = sw_main;
                op.acc_bank        = 0;
                op.acc_epoch       = g;
                op.work_ids        = tile.tile_I * j_tiles_g;
                op.first           = p == 0;
                op.last            = p + 1 == tile.k_panels;
                const size_t id    = b.add(op);
                b.plan.ops[id].deps.reserve(3);
                b.dep(id, load_a, false);
                b.dep(id, load_b, false);
                b.dep(id, b.plan.scale_windows[sw_main].program_op, false);
                b.plan.scale_windows[sw_main].consumer_op = id;
                res.main_gemm_op                          = id;
                res.consumers++;
                b.plan.main_gemms++;
                b.transition(id, q, potal_paired_pair_phase::resident, r);
                b.plan.pairs[q].pending_main++;
                if (op.last) {
                    potal_paired_op done = b.base(potal_paired_op_kind::acc_complete, res);
                    done.acc_bank        = 0;
                    done.acc_epoch       = g;
                    const size_t did     = b.add(done);
                    b.dep(did, id, false);
                    b.plan.acc_completes++;
                }
            }

            // 4. Residual windows of the panel on the same resident B through the pair's Index Table.
            for (size_t w = 0; w < panel.windows.size(); ++w) {
                const potal_paired_index_window & win = panel.windows[w];
                // INDEX_CONFIG + INDEX_WRITE of the window: one transaction on the pair's buffer.
                size_t index_op = 0;
                {
                    potal_paired_op op          = b.base(potal_paired_op_kind::index_program, res);
                    op.window                   = w;
                    op.index_buffer             = layout.index_buffer;
                    op.index_b_base             = b_begin;
                    op.index_j_tiles            = j_tiles_g;
                    op.index_source_k_rows      = panel.k_rows;
                    op.index_active_rows        = win.active_rows;
                    op.b_sp_begin               = b_begin;
                    op.b_sp_rows                = b_rows;
#if defined(POTAL_W4A4)
                    op.entry_begin              = entry_cursor;
#else
                    op.entry_begin              = b.plan.index_entries.size();
#endif
                    op.same_buffer_predecessor  = b.last_indexed_gemm[q];
#if defined(POTAL_W4A4)
                    for (size_t f = win.fragment_begin; g == 0 && f < win.fragment_end; ++f) {
#else
                    for (size_t f = win.fragment_begin; f < win.fragment_end; ++f) {
#endif
                        const potal_paired_fragment & fr   = tile.fragments[f];
                        const size_t                  slot0 = (f - win.fragment_begin) * D;
                        const size_t first_k = potal_paired_fragment_original_k(*residual, fr, 0, hw);
                        for (size_t x = 0; x < fr.count; ++x) {
                            potal_paired_index_entry e;
                            e.slot       = slot0 + x;
                            e.fragment   = f;
                            e.original_k = potal_paired_fragment_original_k(*residual, fr, x, hw);
                            e.resident_k = e.original_k - panel.k_begin;
                            e.compact_k  = fr.compact_begin + x;
                            b.plan.index_entries.push_back(e);
                        }
                        if (f + 1 < win.fragment_end) {
                            for (size_t x = fr.count; x < D; ++x) {
                                potal_paired_index_entry e; // filler: a resident row, zero digits
                                e.slot       = slot0 + x;
                                e.fragment   = f;
                                e.original_k = first_k;
                                e.resident_k = first_k - panel.k_begin;
                                e.filler     = true;
                                b.plan.index_entries.push_back(e);
                            }
                        }
                    }
#if defined(POTAL_W4A4)
                    op.entry_end = g == 0 ? b.plan.index_entries.size() : entry_cursor + win.active_rows;
                    entry_cursor = op.entry_end;
#else
                    op.entry_end = b.plan.index_entries.size();
#endif
                    index_op     = b.add(op);
                    b.dep(index_op, load_b, false);
                    b.dep(index_op, b.last_indexed_gemm[q], false); // same buffer: hardware-stalled while busy
                    b.plan.pairs[q].index_window = index_op;
                    b.plan.index_programs++;
                    b.plan.index_writes += op.entry_end - op.entry_begin;
                }
                // Residual scale window: slots behind the Main window, one block per fragment.
                const size_t sw_res = b.scale_window(true, r, w, tile.scale_slots_main, win.k_tiles, j_tiles_g);
                {
                    potal_paired_op op = b.base(potal_paired_op_kind::scale_program, res);
                    op.window          = w;
                    op.scale_window    = sw_res;
                    const size_t id    = b.add(op);
                    b.dep(id, b.last_residual_release, false);
                    b.plan.scale_windows[sw_res].program_op = id;
                    b.plan.scale_programs++;
                }
                // Packed digits of the window behind Main A; a later window reuses the region
                // only after the previous Indexed gemm of this pair completed (conservative).
                const size_t res_a_begin = layout.activation_begin + tile.residual_a_offset_tiles * D;
                size_t       load_r      = 0;
                {
                    potal_paired_op op = b.base(potal_paired_op_kind::load_residual_a, res);
                    op.window          = w;
                    op.i_tiles         = tile.residual_row_tiles;
                    op.k_tiles         = win.k_tiles;
                    op.a_offset_tiles  = tile.residual_a_offset_tiles;
                    op.a_sp_begin      = res_a_begin;
                    op.a_sp_rows       = win.a_rows;
                    load_r             = b.add(op);
                    b.dep(load_r, retire_dep, false);
                    b.dep(load_r, b.last_indexed_gemm[q], true);
                    b.plan.pairs[q].residual_a_valid = true;
                }
                {
                    potal_paired_op op = b.base(potal_paired_op_kind::residual_gemm, res);
                    op.window          = w;
                    op.i_tiles         = tile.residual_row_tiles;
                    op.j_tiles         = j_tiles_g;
                    op.k_tiles         = win.k_tiles;
                    op.pad_i           = tile.residual_pad_I;
                    op.pad_j           = pad_j;
                    op.pad_k           = win.pad_k;
                    op.a_offset_tiles  = tile.residual_a_offset_tiles;
                    op.a_sp_begin      = res_a_begin;
                    op.a_sp_rows       = win.a_rows;
                    op.b_sp_begin      = b_begin;
                    op.b_sp_rows       = b_rows;
                    op.index_buffer    = layout.index_buffer;
                    op.scale_window    = sw_res;
                    op.acc_bank        = 1;
                    op.acc_epoch       = g;
                    op.work_ids        = tile.residual_row_tiles * j_tiles_g;
                    op.first           = p == first_panel && w == first_window;
                    op.last            = p == last_panel && w == last_window;
                    const size_t id    = b.add(op);
                    b.plan.ops[id].deps.reserve(4);
                    b.dep(id, index_op, false);
                    b.dep(id, load_r, false);
                    b.dep(id, load_b, false);
                    b.dep(id, b.plan.scale_windows[sw_res].program_op, false);
                    b.plan.scale_windows[sw_res].consumer_op = id;
                    b.last_indexed_gemm[q]                   = id;
                    if (res.first_residual_op == no_index) {
                        res.first_residual_op = id;
                    }
                    res.last_residual_op = id;
                    res.windows++;
                    res.consumers++;
                    b.plan.residual_gemms++;
                    b.plan.pairs[q].pending_residual++;
                    if (op.last) {
                        potal_paired_op done         = b.base(potal_paired_op_kind::acc_complete, res);
                        done.window                  = w;
                        done.acc_bank                = 1;
                        done.acc_epoch               = g;
                        done.reconstruction_required = true;
                        const size_t did             = b.add(done);
                        b.dep(did, id, false);
                        b.plan.acc_completes++;
                    }
                    potal_paired_op rel = b.base(potal_paired_op_kind::scale_release, res);
                    rel.window          = w;
                    rel.scale_window    = sw_res;
                    const size_t rid    = b.add(rel);
                    b.dep(rid, id, true);
                    b.plan.scale_windows[sw_res].release_op = rid;
                    b.last_residual_release                 = rid;
                    b.plan.scale_releases++;
                }
            }
            // 5. The Main scale window is released after the panel's residual windows were
            //    issued: an accepted SCALE_RELEASE is a hardware drain point (releaseSafe ==
            //    fenceDrained), so releasing it earlier would serialize the Residual GEMMs
            //    behind Main instead of letting them share the stream (distinct slot ranges).
            {
                potal_paired_op rel = b.base(potal_paired_op_kind::scale_release, res);
                rel.scale_window    = sw_main;
                const size_t rid    = b.add(rel);
                b.dep(rid, res.main_gemm_op, true);
                b.plan.scale_windows[sw_main].release_op = rid;
                b.last_main_release                      = rid;
                b.plan.scale_releases++;
            }
            b.plan.pairs[q].residencies++;
            b.plan.residencies.push_back(res);
        }
    }
    // The last residencies of both pairs retire at the end.
    const size_t total = b.plan.residencies.size();
    for (size_t r = total >= potal_paired_pairs ? total - potal_paired_pairs : 0; r < total; ++r) {
        b.retire(b.plan.residencies[r]);
    }

    const potal_paired_status checked = potal_validate_execution_plan(b.plan, residual, why, hw);
    if (checked != potal_paired_status::ok) {
        return checked;
    }
    out = std::move(b.plan);
    return potal_paired_status::ok;
} catch (const std::bad_alloc &) {
    explain(why, "out of memory");
    return potal_paired_status::allocation_failure;
}

// ---- validator ---------------------------------------------------------------------------

namespace {

struct acc_identity_state {
    size_t contributions = 0;
    size_t last_op       = no_index; // the op flagged last
    size_t complete_op   = no_index;
    size_t final_op      = no_index; // the last contribution seen
};

struct validator {
    const potal_paired_execution_plan & plan;
    const residual::decoded_packet *    residual;
    const potal_paired_geometry &       hw;
    std::string *                       why;
    const bool                          live_scan; // Scale-overlap check against the live windows only

    validator(const potal_paired_execution_plan & p, const residual::decoded_packet * r, const potal_paired_geometry & g,
              std::string * w, bool live = false) :
        plan(p),
        residual(r),
        hw(g),
        why(w),
        live_scan(live) {}

    bool fail(const potal_paired_op & op, const std::string & rule) {
        explain(why, "op " + num(op.id) + " " + potal_paired_op_name(op.kind) + ": " + rule);
        return false;
    }

    bool fail(const std::string & rule) {
        explain(why, rule);
        return false;
    }

    static bool has_dep(const potal_paired_op & op, size_t on, bool complete) {
        for (const potal_paired_dep & d : op.deps) {
            if (d.op == on && (!complete || d.complete)) {
                return true;
            }
        }
        return false;
    }

    bool run() {
        const potal_paired_tile_plan & tile = plan.tile;
        const size_t                   D    = hw.dim;
        if (D == 0 || tile.tile_K == 0 || tile.k_panels == 0 || tile.j_groups == 0 ||
            tile.panels.size() != tile.k_panels) {
            return fail("tile plan incomplete");
        }
        if (tile.residual && (plan.residual_rows.size() != tile.residual_lane_rows ||
                              tile.residual_row_tiles * tile.tile_J * D > hw.acc_rows / 2 ||
                              tile.residual_row_tiles * tile.tile_J > hw.work_ids)) {
            return fail("residual rows do not fit ACC1 / WorkIdsPerLoop or lack provenance");
        }
        if (tile.main_acc_rows > hw.acc_rows / 2 || tile.tile_I * tile.tile_J > hw.work_ids) {
            return fail("Main tiles do not fit ACC0 / WorkIdsPerLoop");
        }
        if (tile.main.I0 != 1 || tile.tile_I * D < tile.rows || tile.rows == 0) {
            return fail("rows " + num(tile.rows) + " are not one Main I group of " + num(tile.tile_I) + " tiles");
        }
        if ((size_t) tile.scale_slots_main + tile.scale_slots_residual > hw.scale_entries) {
            return fail("scale windows exceed the cache");
        }
        const size_t total_residencies = tile.j_groups * tile.k_panels;
        const size_t last_J            = tile.j_tiles - (tile.j_groups - 1) * tile.tile_J;

        // Per-residency bookkeeping.
        struct residency_state {
            bool   seen = false, retired = false;
            size_t pair = 0, load_a = no_index, load_b = no_index, main = no_index, main_scale = no_index;
            size_t main_a_end = 0, b_begin = 0, b_rows = 0;
            std::vector<size_t> residual_gemms;
            size_t windows_seen = 0;
            size_t last_index_program = no_index;   // most recent index_program (consumed or not)
            bool   index_consumed = true;           // its residual_gemm was issued
            size_t last_residual_gemm = no_index;
        };
        std::vector<residency_state> rs(total_residencies);
        // Per pair: the residency currently holding it.
        size_t pair_owner[potal_paired_pairs];
        bool   pair_free[potal_paired_pairs];
        size_t buffer_last_gemm[potal_paired_pairs];
        for (size_t q = 0; q < potal_paired_pairs; ++q) {
            pair_owner[q]       = no_index;
            pair_free[q]        = true;
            buffer_last_gemm[q] = no_index;
        }
        // Scale windows.
        std::vector<int> window_state(plan.scale_windows.size(), 0); // 0 unprogrammed, 1 live, 2 released
        std::vector<size_t> window_consumer(plan.scale_windows.size(), no_index);
        // live_scan: the indices o with window_state[o] == 1, ascending.
        std::vector<size_t> live_windows;
        size_t last_generation = 0;
        // ACC identities: bank 0 / 1 x epoch.
        std::vector<acc_identity_state> acc0(tile.j_groups), acc1(tile.j_groups);
        std::vector<uint8_t> main_seen(total_residencies, 0);
        size_t next_residency = 0;
        // Drain points as H3-2B realizes them: an accepted SCALE_RELEASE completes every
        // older command; a `complete` dependency not yet covered is a POTAL_FENCE there.
        // `complete_upto`: every op with a smaller id has completed.
        size_t              complete_upto = 0;
        std::vector<size_t> gemm_order; // ids of main / residual gemms in issue order

        for (size_t i = 0; i < plan.ops.size(); ++i) {
            const potal_paired_op & op = plan.ops[i];
            if (op.id != i) {
                return fail(op, "id out of sequence");
            }
            for (const potal_paired_dep & d : op.deps) {
                if (d.op >= i) {
                    return fail(op, "dependency on a later or own op");
                }
                if (d.complete && d.op >= complete_upto && op.kind != potal_paired_op_kind::scale_release) {
                    complete_upto = i; // fenced before this op
                }
            }
            if (op.kind == potal_paired_op_kind::main_gemm || op.kind == potal_paired_op_kind::residual_gemm) {
                // LoopMatmul has two loop slots: a LOOP_WS two positions later reuses the slot (and
                // its work IDs) of this one, so that one must have completed (RTL audit, Q8).
                if (gemm_order.size() >= 2 && gemm_order[gemm_order.size() - 2] >= complete_upto) {
                    return fail(op, "LOOP_WS reuses the LoopMatmul slot of LOOP_WS op " +
                                        num(gemm_order[gemm_order.size() - 2]) + " with no drain point in between");
                }
                gemm_order.push_back(i);
            }
            if (op.residency >= total_residencies || op.residency != op.j_group * tile.k_panels + op.panel ||
                op.pair != op.residency % potal_paired_pairs || op.panel >= tile.k_panels || op.j_group >= tile.j_groups) {
                return fail(op, "residency / pair / panel / J group identity");
            }
            residency_state &              st     = rs[op.residency];
            const potal_paired_k_panel &   panel  = tile.panels[op.panel];
            const potal_paired_pair_layout layout = potal_paired_pair(op.pair, hw);
            const size_t j_tiles_g = op.j_group + 1 == tile.j_groups ? last_J : tile.tile_J;
            const size_t pad_j     = op.j_group + 1 == tile.j_groups ? tile.pad_J : 0;
            const bool   residual_op = op.kind == potal_paired_op_kind::load_residual_a ||
                                     op.kind == potal_paired_op_kind::index_program ||
                                     op.kind == potal_paired_op_kind::residual_gemm;
            if (residual_op && (!tile.residual || op.window >= panel.windows.size())) {
                return fail(op, "residual op without a window of its panel");
            }
            if (op.kind != potal_paired_op_kind::pair_retire && !st.seen) {
                // A residency starts in order and takes its pair only when the pair is free.
                if (op.residency != next_residency) {
                    return fail(op, "residencies must start in ascending (J group, K panel) order");
                }
                if (!pair_free[op.pair]) {
                    return fail(op, "pair " + num(op.pair) + " still holds residency " + num(pair_owner[op.pair]));
                }
                st.seen            = true;
                st.pair            = op.pair;
                pair_free[op.pair] = false;
                pair_owner[op.pair] = op.residency;
                next_residency++;
            }
            if (st.retired && op.kind != potal_paired_op_kind::pair_retire) {
                return fail(op, "op of a retired residency");
            }
            switch (op.kind) {
                case potal_paired_op_kind::scale_program: {
                    if (op.scale_window >= plan.scale_windows.size() || window_state[op.scale_window] != 0) {
                        return fail(op, "scale window unknown or programmed twice");
                    }
                    const potal_paired_scale_window & w = plan.scale_windows[op.scale_window];
                    if (w.program_op != op.id || w.residency != op.residency || w.slots != w.blocks * w.j_tiles ||
                        w.j_tiles != j_tiles_g || w.slots == 0 || w.slot_base + w.slots > hw.scale_entries ||
                        w.generation != last_generation + 1) {
                        return fail(op, "scale window fields / generation sequence");
                    }
                    if (w.residual) {
                        if (op.window != w.window || op.window >= panel.windows.size() ||
                            w.slot_base != tile.scale_slots_main || w.blocks != panel.windows[op.window].k_tiles) {
                            return fail(op, "residual scale window does not describe its Index Window");
                        }
                    } else if (w.slot_base != 0 || w.blocks != panel.k_tiles / tile.passes_per_block) {
                        return fail(op, "Main scale window does not describe its panel");
                    }
                    if (live_scan) {
                        // Same predicate, same ascending order: the first overlapping live window is the same.
                        for (const size_t o : live_windows) {
                            const potal_paired_scale_window & x = plan.scale_windows[o];
                            if (x.slot_base < w.slot_base + w.slots && w.slot_base < x.slot_base + x.slots) {
                                return fail(op, "scale slots overwritten while window " + num(o) + " is live");
                            }
                        }
                        live_windows.insert(std::lower_bound(live_windows.begin(), live_windows.end(), op.scale_window),
                                            op.scale_window);
                    } else {
                        for (size_t o = 0; o < plan.scale_windows.size(); ++o) {
                            const potal_paired_scale_window & x = plan.scale_windows[o];
                            if (window_state[o] == 1 && x.slot_base < w.slot_base + w.slots && w.slot_base < x.slot_base + x.slots) {
                                return fail(op, "scale slots overwritten while window " + num(o) + " is live");
                            }
                        }
                    }
                    window_state[op.scale_window] = 1;
                    last_generation               = w.generation;
                    break;
                }
                case potal_paired_op_kind::scale_release: {
                    if (op.scale_window >= plan.scale_windows.size() || window_state[op.scale_window] != 1) {
                        return fail(op, "release of a window that is not live");
                    }
                    const potal_paired_scale_window & w = plan.scale_windows[op.scale_window];
                    const size_t consumer               = window_consumer[op.scale_window];
                    if (w.release_op != op.id || consumer == no_index || w.consumer_op != consumer ||
                        !has_dep(op, consumer, true)) {
                        return fail(op, "release before its consumer completed");
                    }
                    window_state[op.scale_window] = 2;
                    if (live_scan) {
                        live_windows.erase(std::lower_bound(live_windows.begin(), live_windows.end(), op.scale_window));
                    }
                    complete_upto                 = i + 1; // accepted only after every older command drained
                    break;
                }
                case potal_paired_op_kind::load_main_a: {
                    if (st.load_a != no_index) {
                        return fail(op, "Main A loaded twice for one residency");
                    }
                    if (op.a_sp_begin != layout.activation_begin || op.a_sp_rows != tile.tile_I * panel.k_tiles * D ||
                        op.a_sp_begin + op.a_sp_rows > layout.activation_end || op.a_offset_tiles != 0) {
                        return fail(op, "Main A region outside the activation bank or not at its start");
                    }
                    if (op.residency >= potal_paired_pairs) {
                        const size_t prev = op.residency - potal_paired_pairs;
                        if (!rs[prev].retired || !has_dep(op, plan.residencies[prev].retire_op, false)) {
                            return fail(op, "load into a pair before its previous residency retired");
                        }
                    }
                    st.load_a     = op.id;
                    st.main_a_end = op.a_sp_begin + op.a_sp_rows;
                    break;
                }
                case potal_paired_op_kind::load_weight: {
                    if (st.load_b != no_index) {
                        return fail(op, "weight panel loaded twice in one residency");
                    }
                    const size_t rows = panel.k_tiles * j_tiles_g * D;
                    if (op.b_sp_rows != rows || op.b_sp_begin + rows != layout.weight_end ||
                        op.b_sp_begin < layout.weight_begin || op.weight_generation != op.residency) {
                        return fail(op, "weight panel not rear-placed inside the weight bank / generation");
                    }
                    if (op.residency >= potal_paired_pairs) {
                        const size_t prev = op.residency - potal_paired_pairs;
                        if (!rs[prev].retired || !has_dep(op, plan.residencies[prev].retire_op, false)) {
                            return fail(op, "weight overwritten before the previous residency retired");
                        }
                    }
                    st.load_b  = op.id;
                    st.b_begin = op.b_sp_begin;
                    st.b_rows  = rows;
                    break;
                }
                case potal_paired_op_kind::main_gemm: {
                    if (st.main != no_index || main_seen[op.residency]) {
                        return fail(op, "duplicate Main contribution of a residency");
                    }
                    if (st.load_a == no_index || st.load_b == no_index || !has_dep(op, st.load_a, false) ||
                        !has_dep(op, st.load_b, false)) {
                        return fail(op, "Main GEMM before its loads");
                    }
                    if (op.scale_window >= plan.scale_windows.size() || window_state[op.scale_window] != 1 ||
                        plan.scale_windows[op.scale_window].residual ||
                        plan.scale_windows[op.scale_window].residency != op.residency ||
                        !has_dep(op, plan.scale_windows[op.scale_window].program_op, false)) {
                        return fail(op, "Main GEMM without its live Main scale window");
                    }
                    if (op.i_tiles != tile.tile_I || op.j_tiles != j_tiles_g || op.k_tiles != panel.k_tiles ||
                        op.pad_i != tile.pad_I || op.pad_j != pad_j || op.pad_k != 0 ||
                        op.a_sp_begin != layout.activation_begin || op.a_sp_rows != tile.tile_I * panel.k_tiles * D ||
                        op.b_sp_begin != st.b_begin || op.b_sp_rows != st.b_rows || op.acc_bank != 0 ||
                        op.acc_epoch != op.j_group || op.work_ids != op.i_tiles * op.j_tiles || op.work_ids > hw.work_ids ||
                        op.i_tiles * op.j_tiles * D > hw.acc_rows / 2) {
                        return fail(op, "Main GEMM geometry / ACC0 / work IDs");
                    }
                    acc_identity_state & a = acc0[op.j_group];
                    if (op.first != (a.contributions == 0) || (op.last != (op.panel + 1 == tile.k_panels)) ||
                        a.last_op != no_index) {
                        return fail(op, "ACC0 first / last flags");
                    }
                    a.contributions++;
                    a.final_op = op.id;
                    if (op.last) {
                        a.last_op = op.id;
                    }
                    window_consumer[op.scale_window] = op.id;
                    st.main                          = op.id;
                    main_seen[op.residency]          = 1;
                    break;
                }
                case potal_paired_op_kind::index_program: {
                    const potal_paired_index_window & win = panel.windows[op.window];
                    if (op.window != st.windows_seen) {
                        return fail(op, "Index Windows of a panel must be programmed in order, once each");
                    }
                    if (!st.index_consumed) {
                        return fail(op, "Index Table reprogrammed before the previous window's gemm was issued");
                    }
                    if (op.index_buffer != layout.index_buffer || op.index_buffer != op.pair ||
                        st.load_b == no_index || !has_dep(op, st.load_b, false) || op.index_b_base != st.b_begin ||
                        op.index_j_tiles != j_tiles_g || op.index_source_k_rows != panel.k_rows ||
                        op.index_active_rows != win.active_rows || op.index_active_rows > hw.index_entries ||
                        op.entry_end - op.entry_begin != win.active_rows || op.entry_end > plan.index_entries.size() ||
                        op.index_active_rows != (win.k_tiles - 1) * D + tile.fragments[win.fragment_end - 1].count) {
                        return fail(op, "INDEX_CONFIG fields do not describe the resident panel / window");
                    }
                    if (op.same_buffer_predecessor != buffer_last_gemm[op.pair] ||
                        (buffer_last_gemm[op.pair] != no_index && !has_dep(op, buffer_last_gemm[op.pair], false))) {
                        return fail(op, "same-buffer Index update must follow the previous Indexed gemm of that buffer");
                    }
                    // Entries: slots in order from 0, one fragment after another, fillers only inside.
                    size_t slot = 0, f = win.fragment_begin, x = 0;
                    for (size_t e = op.entry_begin; e < op.entry_end; ++e, ++slot) {
                        const potal_paired_index_entry & en = plan.index_entries[e];
                        if (en.slot != slot || f >= win.fragment_end || en.fragment != f) {
                            return fail(op, "index entry " + num(slot) + ": slot / fragment order");
                        }
                        const potal_paired_fragment & fr = tile.fragments[f];
                        if (en.resident_k >= panel.k_rows || en.original_k != panel.k_begin + en.resident_k) {
                            return fail(op, "index entry " + num(slot) + ": resident K outside the panel");
                        }
                        if (!en.filler) {
                            if (x >= fr.count || en.compact_k != fr.compact_begin + x) {
                                return fail(op, "index entry " + num(slot) + ": compact K order");
                            }
                            if (residual != nullptr &&
                                en.original_k != potal_paired_fragment_original_k(*residual, fr, x, hw)) {
                                return fail(op, "index entry " + num(slot) + ": original K is not the packet's");
                            }
                        } else if (x < fr.count || f + 1 >= win.fragment_end || en.compact_k != no_index) {
                            return fail(op, "index entry " + num(slot) + ": filler outside a short non-last fragment");
                        }
                        ++x;
                        if (x == D || (x == fr.count && f + 1 == win.fragment_end)) {
                            ++f;
                            x = 0;
                        }
                    }
                    if (f != win.fragment_end || x != 0) {
                        return fail(op, "index entries do not cover the window's fragments");
                    }
                    st.last_index_program = op.id;
                    st.index_consumed     = false;
                    st.windows_seen++;
                    break;
                }
                case potal_paired_op_kind::load_residual_a: {
                    const potal_paired_index_window & win = panel.windows[op.window];
                    if (op.a_offset_tiles != tile.residual_a_offset_tiles ||
                        op.a_sp_begin != layout.activation_begin + tile.residual_a_offset_tiles * D ||
                        op.a_sp_rows != win.a_rows || op.a_sp_begin + op.a_sp_rows > layout.activation_end ||
                        st.load_a == no_index || op.a_sp_begin < st.main_a_end || op.i_tiles != tile.residual_row_tiles ||
                        op.k_tiles != win.k_tiles) {
                        return fail(op, "Residual A region overlaps Main A or leaves the activation bank");
                    }
                    if (st.last_residual_gemm != no_index && !has_dep(op, st.last_residual_gemm, true)) {
                        return fail(op, "Residual A reloaded before the previous window's gemm completed");
                    }
                    if (op.residency >= potal_paired_pairs) {
                        const size_t prev = op.residency - potal_paired_pairs;
                        if (!rs[prev].retired || !has_dep(op, plan.residencies[prev].retire_op, false)) {
                            return fail(op, "Residual A loaded before the previous residency retired");
                        }
                    }
                    break;
                }
                case potal_paired_op_kind::residual_gemm: {
                    const potal_paired_index_window & win = panel.windows[op.window];
                    if (st.windows_seen != op.window + 1 || st.index_consumed || st.last_index_program == no_index ||
                        plan.ops[st.last_index_program].window != op.window || !has_dep(op, st.last_index_program, false)) {
                        return fail(op, "Indexed GEMM without its own programmed window");
                    }
                    size_t load_r = no_index;
                    for (size_t o = st.last_index_program; o < op.id; ++o) {
                        const potal_paired_op & x = plan.ops[o];
                        if (x.kind == potal_paired_op_kind::load_residual_a && x.residency == op.residency && x.window == op.window) {
                            load_r = o;
                        }
                    }
                    if (load_r == no_index || !has_dep(op, load_r, false) || st.load_b == no_index ||
                        !has_dep(op, st.load_b, false)) {
                        return fail(op, "Indexed GEMM before its loads");
                    }
                    if (op.scale_window >= plan.scale_windows.size() || window_state[op.scale_window] != 1 ||
                        !plan.scale_windows[op.scale_window].residual ||
                        plan.scale_windows[op.scale_window].window != op.window ||
                        plan.scale_windows[op.scale_window].residency != op.residency ||
                        !has_dep(op, plan.scale_windows[op.scale_window].program_op, false)) {
                        return fail(op, "Indexed GEMM without its live Residual scale window");
                    }
                    if (op.i_tiles != tile.residual_row_tiles || op.j_tiles != j_tiles_g || op.k_tiles != win.k_tiles ||
                        op.pad_i != tile.residual_pad_I || op.pad_j != pad_j || op.pad_k != win.pad_k ||
                        op.b_sp_begin != st.b_begin || op.b_sp_rows != st.b_rows || op.index_buffer != op.pair ||
                        op.acc_bank != 1 || op.acc_epoch != op.j_group || op.work_ids != op.i_tiles * op.j_tiles ||
                        op.work_ids > hw.work_ids || op.i_tiles * op.j_tiles * D > hw.acc_rows / 2) {
                        return fail(op, "Indexed GEMM geometry / ACC1 / work IDs");
                    }
                    acc_identity_state & a = acc1[op.j_group];
                    if (op.first != (a.contributions == 0) || a.last_op != no_index) {
                        return fail(op, "ACC1 first / last flags");
                    }
                    a.contributions++;
                    a.final_op = op.id;
                    if (op.last) {
                        a.last_op = op.id;
                    }
                    window_consumer[op.scale_window] = op.id;
                    st.index_consumed                = true;
                    st.last_residual_gemm            = op.id;
                    st.residual_gemms.push_back(op.id);
                    buffer_last_gemm[op.pair] = op.id;
                    break;
                }
                case potal_paired_op_kind::acc_complete: {
                    acc_identity_state & a = op.acc_bank == 0 ? acc0[op.j_group] : acc1[op.j_group];
                    if (op.acc_bank > 1 || op.acc_epoch != op.j_group || a.last_op == no_index ||
                        a.complete_op != no_index || !has_dep(op, a.last_op, false) ||
                        op.reconstruction_required != (op.acc_bank == 1)) {
                        return fail(op, "ACC completion without a last contribution / twice / reconstruction flag");
                    }
                    a.complete_op = op.id;
                    break;
                }
                case potal_paired_op_kind::pair_retire: {
                    if (!st.seen || st.retired || st.main == no_index || !has_dep(op, st.main, true) ||
                        pair_owner[op.pair] != op.residency || plan.residencies.size() <= op.residency ||
                        plan.residencies[op.residency].retire_op != op.id) {
                        return fail(op, "retire of a residency that is not resident or already retired");
                    }
                    if (st.windows_seen != panel.windows.size() || st.residual_gemms.size() != panel.windows.size()) {
                        return fail(op, "retire before every residual window of the panel was executed");
                    }
                    if (st.residual_gemms.size() >= 2 &&
                        std::is_sorted(op.deps.begin(), op.deps.end(),
                                       [](const potal_paired_dep & a, const potal_paired_dep & b) { return a.op < b.op; })) {
                        auto dep = op.deps.begin();
                        // Residual GEMMs were recorded in op-id order. Duplicate dependencies
                        // retain has_dep's existential completion semantics.
                        for (size_t gemm : st.residual_gemms) {
                            while (dep != op.deps.end() && dep->op < gemm) {
                                ++dep;
                            }
                            bool complete = false;
                            while (dep != op.deps.end() && dep->op == gemm) {
                                complete |= dep->complete;
                                ++dep;
                            }
                            if (!complete) {
                                return fail(op, "retire without completion of residual gemm " + num(gemm));
                            }
                        }
                    } else {
                        for (size_t gemm : st.residual_gemms) {
                            if (!has_dep(op, gemm, true)) {
                                return fail(op, "retire without completion of residual gemm " + num(gemm));
                            }
                        }
                    }
                    st.retired          = true;
                    pair_free[op.pair]  = true;
                    pair_owner[op.pair] = no_index;
                    break;
                }
            }
        }

        // Whole-plan accounting.
        if (next_residency != total_residencies) {
            return fail("missing residencies: " + num(next_residency) + " of " + num(total_residencies));
        }
        for (size_t r = 0; r < total_residencies; ++r) {
            if (!rs[r].retired || rs[r].main == no_index) {
                return fail("residency " + num(r) + " never retired or without Main contribution");
            }
        }
        for (size_t o = 0; o < plan.scale_windows.size(); ++o) {
            if (window_state[o] != 2) {
                return fail("scale window " + num(o) + " never programmed or never released");
            }
        }
        for (size_t g = 0; g < tile.j_groups; ++g) {
            const acc_identity_state & a = acc0[g];
            if (a.contributions != tile.k_panels || a.last_op == no_index || a.last_op != a.final_op || a.complete_op == no_index) {
                return fail("ACC0 epoch " + num(g) + ": contributions " + num(a.contributions) + " of " +
                            num(tile.k_panels) + ", last / completion missing or not final");
            }
            const acc_identity_state & b = acc1[g];
            if (b.contributions != tile.residual_windows ||
                (tile.residual_windows != 0 && (b.last_op == no_index || b.last_op != b.final_op || b.complete_op == no_index)) ||
                (tile.residual_windows == 0 && b.complete_op != no_index)) {
                return fail("ACC1 epoch " + num(g) + ": contributions " + num(b.contributions) + " of " +
                            num(tile.residual_windows) + ", last / completion missing or not final");
            }
        }
        if (plan.main_gemms != total_residencies || plan.residual_gemms != tile.j_groups * tile.residual_windows ||
            plan.pair_retires != total_residencies || plan.weight_loads != total_residencies) {
            return fail("op counts do not match the tile plan");
        }
        return true;
    }
};

// GGML_POTAL_PLAN_LIVE_SCAN, read once per process: ON or 1 enables the live-window
// Scale-overlap scan; unset, OFF, 0 and any other value keep the full scan.
bool plan_live_scan_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_POTAL_PLAN_LIVE_SCAN");
        return v != nullptr && (std::strcmp(v, "ON") == 0 || std::strcmp(v, "1") == 0);
    }();
    return enabled;
}

// GGML_POTAL_WINDOW_SCALE_ISSUE, read once per process: OFF or 0 selects the
// per-column baseline. The checked window path is otherwise the default.
bool window_scale_issue_enabled() {
    static const bool enabled = [] {
        const char * v = std::getenv("GGML_POTAL_WINDOW_SCALE_ISSUE");
        return v == nullptr || (std::strcmp(v, "OFF") != 0 && std::strcmp(v, "0") != 0);
    }();
    return enabled;
}

potal_paired_status validate_execution_plan(const potal_paired_execution_plan & plan,
                                            const residual::decoded_packet * residual, std::string * why,
                                            const potal_paired_geometry & hw, bool live_scan) try {
    if (why != nullptr) {
        why->clear();
    }
    validator v(plan, residual, hw, why, live_scan);
    return v.run() ? potal_paired_status::ok : potal_paired_status::invalid_execution_plan;
} catch (const std::bad_alloc &) {
    explain(why, "out of memory");
    return potal_paired_status::allocation_failure;
}

} // namespace

potal_paired_status potal_validate_execution_plan(const potal_paired_execution_plan & plan,
                                                  const residual::decoded_packet * residual, std::string * why,
                                                  const potal_paired_geometry & hw) {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Scope planning_validation(planning_profile::Site::execution_validate, planning_profile::Component::validation);
#endif
    return validate_execution_plan(plan, residual, why, hw, plan_live_scan_enabled());
}

potal_paired_status potal_validate_execution_plan_mode(const potal_paired_execution_plan & plan,
                                                       const residual::decoded_packet * residual, std::string * why,
                                                       const potal_paired_geometry & hw, bool live_scan) {
    return validate_execution_plan(plan, residual, why, hw, live_scan);
}

// ---- execution (H3-2B) -------------------------------------------------------------------

potal_paired_staging::~potal_paired_staging() {
    std::free(buffer_);
}

void potal_paired_staging::abandon() {
    buffer_ = nullptr; // leaked on purpose: the accelerator may still read it
    bytes_  = 0;
}

potal_paired_staging::potal_paired_staging(potal_paired_staging && other) noexcept :
    windows(std::move(other.windows)), op_windows(std::move(other.op_windows)),
    rows(other.rows), buffer_(other.buffer_), bytes_(other.bytes_) {
    other.buffer_ = nullptr;
    other.bytes_  = 0;
    other.rows    = 0;
    other.windows.clear();
}

potal_paired_staging & potal_paired_staging::operator=(potal_paired_staging && other) noexcept {
    if (this != &other) {
        std::free(buffer_);
        windows       = std::move(other.windows);
        op_windows    = std::move(other.op_windows);
        rows          = other.rows;
        buffer_       = other.buffer_;
        bytes_        = other.bytes_;
        other.buffer_ = nullptr;
        other.bytes_  = 0;
        other.rows    = 0;
        other.windows.clear();
    }
    return *this;
}

namespace {

// K-tile Scale reuse: the physical Main owner of every logical Residual Scale window
// (itself when not aliased). Plan-only; computed before issue.
std::vector<size_t> compute_scale_owner(const potal_paired_execution_plan & plan, const potal_paired_tile_plan & tile) {
    std::vector<size_t> scale_owner(plan.scale_windows.size());
    for (const auto & w : plan.scale_windows) {
        scale_owner[w.index] = w.index;
        if (!w.residual) continue;
        const auto & residency = plan.residencies[w.residency];
        const size_t owner = plan.ops[residency.main_gemm_op].scale_window;
        const auto & main = plan.scale_windows[owner];
        const auto & panel = tile.panels[residency.panel];
        const auto & window = panel.windows[w.window];
        const size_t first = tile.fragments[window.fragment_begin].block_id;
        if (main.residency != w.residency || main.j_tiles != w.j_tiles ||
            main.program_op >= w.program_op || main.release_op <= w.release_op ||
            first < panel.block_begin) continue;
        const size_t offset = first - panel.block_begin;
        if (offset > main.blocks || w.blocks > main.blocks - offset) continue;
        bool consecutive = window.fragment_end - window.fragment_begin == w.blocks;
        for (size_t f = window.fragment_begin; consecutive && f < window.fragment_end; ++f) {
            consecutive = tile.fragments[f].block_id == first + f - window.fragment_begin;
        }
        size_t slot_offset = 0, slots = 0, base = 0, end = 0;
        if (!consecutive || !mul(offset, w.j_tiles, slot_offset) ||
            !mul(w.blocks, w.j_tiles, slots) || !add(main.slot_base, slot_offset, base) ||
            !add(base, slots, end) || end > main.slot_base + main.slots ||
            end > POTAL_HW_SCALE_ENTRIES) continue;
        scale_owner[w.index] = owner;
    }
    return scale_owner;
}

} // namespace

potal_paired_status potal_paired_pack_residual(const potal_paired_execution_plan & plan,
                                               const residual::decoded_packet & residual, potal_paired_staging & out,
                                               std::string * why, const potal_paired_geometry & hw, bool fixed_pitch) try {
    const potal_paired_tile_plan & tile = plan.tile;
    const size_t                   D    = hw.dim;
    out.windows.clear();
    out.op_windows.assign(plan.ops.size(), potal_paired_no_index);
    out.rows = 0;
    std::free(out.buffer_);
    out.buffer_ = nullptr;
    out.bytes_  = 0;
    if (!tile.residual || residual.rows.size() != tile.residual_lane_rows || residual.digits.empty() ||
        residual.digits.size() != residual.rows.size() * residual.k_compact) {
        explain(why, "staging: no residual in the plan or no digits in the packet");
        return potal_paired_status::invalid_argument;
    }
    // One matrix per window: physical row pitch is DMA-aligned, lda bytes
    // for INT8 or lda/2 bytes for packed INT4.
    size_t pitch = 0;
    if (fixed_pitch) {
        for (const auto & panel : tile.panels)
            for (const auto & window : panel.windows)
#if defined(POTAL_W4A4)
                pitch = std::max(pitch, 2 * align_up(potal_int4_row_bytes(window.k_tiles * D), POTAL_HW_MAX_BYTES));
#else
                pitch = std::max(pitch, align_up(window.k_tiles * D, POTAL_HW_MAX_BYTES));
#endif
    }
    size_t bytes = 0;
    std::vector<size_t> panel_windows;
    panel_windows.reserve(tile.panels.size());
    for (const potal_paired_k_panel & panel : tile.panels) {
        panel_windows.push_back(out.windows.size());
        for (const potal_paired_index_window & w : panel.windows) {
            potal_paired_staging::window sw;
            sw.panel  = panel.index;
            sw.index  = w.index;
            sw.cols   = w.k_tiles * D;
#if defined(POTAL_W4A4)
            sw.lda    = fixed_pitch ? pitch : 2 * align_up(potal_int4_row_bytes(sw.cols), POTAL_HW_MAX_BYTES);
#else
            sw.lda    = fixed_pitch ? pitch : align_up(sw.cols, POTAL_HW_MAX_BYTES);
#endif
            sw.offset = bytes;
            size_t rows_bytes = 0;
#if defined(POTAL_W4A4)
            if (!mul(residual.rows.size(), sw.lda / 2, rows_bytes) || !add(bytes, rows_bytes, bytes)) {
#else
            if (!mul(residual.rows.size(), sw.lda, rows_bytes) || !add(bytes, rows_bytes, bytes)) {
#endif
                explain(why, "staging: size overflow");
                return potal_paired_status::invalid_argument;
            }
            out.windows.push_back(sw);
        }
    }
    if (out.windows.size() != tile.residual_windows) {
        explain(why, "staging: window count differs from the plan");
        return potal_paired_status::invalid_argument;
    }
    for (const auto & op : plan.ops) {
        if (op.kind != potal_paired_op_kind::index_program &&
            op.kind != potal_paired_op_kind::residual_gemm) continue;
        if (op.id >= out.op_windows.size() || op.panel >= tile.panels.size() ||
            op.window >= tile.panels[op.panel].windows.size()) {
            explain(why, "staging: index window not in the plan's panels");
            return potal_paired_status::invalid_argument;
        }
        const size_t wi = panel_windows[op.panel] + op.window;
        if (out.windows[wi].panel != op.panel || out.windows[wi].index != op.window) {
            explain(why, "staging: index window not in the plan's panels");
            return potal_paired_status::invalid_argument;
        }
        out.op_windows[op.id] = wi;
    }
    out.rows    = residual.rows.size();
    out.buffer_ = static_cast<int8_t *>(dma_alloc(bytes == 0 ? POTAL_HW_MAX_BYTES : bytes)); // zeroed
    if (out.buffer_ == nullptr) {
        explain(why, "staging: out of memory");
        return potal_paired_status::allocation_failure;
    }
    out.bytes_ = bytes;
    // Columns from the plan's entries (J group 0: every group shares the packed digits).
    size_t packed = 0;
    for (const potal_paired_op & op : plan.ops) {
        if (op.kind != potal_paired_op_kind::index_program || op.j_group != 0) {
            continue;
        }
        const size_t wi = out.op_windows[op.id];
        const potal_paired_staging::window & sw = out.windows[wi];
#if defined(POTAL_W4A4)
        size_t values = 0;
        if (!mul(out.rows, sw.cols, values)) {
            explain(why, "staging: logical size overflow");
            return potal_paired_status::invalid_argument;
        }
        std::vector<int8_t> logical(values, 0);
#endif
        for (size_t e = op.entry_begin; e < op.entry_end; ++e) {
            const potal_paired_index_entry & en = plan.index_entries[e];
            if (en.slot >= sw.cols) {
                explain(why, "staging: entry slot beyond the window");
                return potal_paired_status::invalid_argument;
            }
            if (en.filler) {
                continue; // zero digits: no contribution through the filler's resident row
            }
            if (en.compact_k >= residual.k_compact) {
                explain(why, "staging: entry beyond the packet's compact K");
                return potal_paired_status::invalid_argument;
            }
            for (size_t r = 0; r < out.rows; ++r) {
#if defined(POTAL_W4A4)
                logical[r * sw.cols + en.slot] = residual.digits[r * residual.k_compact + en.compact_k];
#else
                out.buffer_[sw.offset + r * sw.lda + en.slot] = residual.digits[r * residual.k_compact + en.compact_k];
#endif
            }
            ++packed;
#if defined(POTAL_W4A4)
        }
        if (potal_int4_pack_rows(reinterpret_cast<uint8_t *>(out.buffer_) + sw.offset,
                                out.rows * (sw.lda / 2), sw.lda / 2, logical.data(), sw.cols,
                                out.rows, sw.cols) != POTAL_OK) {
            explain(why, "staging: invalid INT4 digits");
            return potal_paired_status::invalid_argument;
#endif
        }
    }
    if (packed + tile.residual_filler_slots != plan.index_writes / tile.j_groups) {
        explain(why, "staging: packed columns differ from the plan's entries");
        return potal_paired_status::invalid_argument;
    }
    return potal_paired_status::ok;
} catch (const std::bad_alloc &) {
    explain(why, "out of memory");
    return potal_paired_status::allocation_failure;
}

namespace {

using exec_clock = std::chrono::steady_clock;

double seconds_since(exec_clock::time_point t0) {
    if (t0 == exec_clock::time_point{}) return 0;
    return std::chrono::duration<double>(exec_clock::now() - t0).count();
}

inline uint64_t index_profile_cycles() {
#if defined(__riscv) && __riscv_xlen == 64
    uint64_t value;
    // Compiler ordering only: no CPU fence, clock syscall or RoCC command.
    asm volatile("rdcycle %0" : "=r"(value) :: "memory");
    return value;
#else
    // Native command-model tests do not claim target CPU cycle measurements.
    return 0;
#endif
}

struct executor {
    const potal_paired_request &  req;
    potal_paired_session *        session;
    potal_paired_report &         report;
    const potal_paired_geometry & hw;
    potal_paired_staging          staging;
    std::vector<uint32_t>         hw_generation; // per scale window
    std::vector<size_t>           scale_owner; // opt-in: physical Main owner of a logical Residual window
    bool                         index_queue = false;
    bool                         strict      = false; // req.prepared: record issuer.wait_hw around drains
    bool                         window_scale = false; // Scale windows through the window calls of potal.h
    std::vector<uint32_t>         queue_entries; // prepared before issue
    std::vector<potal_paired_loop_ws> loops; // producer-prepared immutable descriptor fields
    // Read once on the executing thread: unregistered threads (serial route) record nothing,
    // and per-entry spans exist only in the detail profile.
    const bool                    tl_on     = ::potal::timeline::active();
    const bool                    tl_detail = ::potal::timeline::detail_profile();

    // One aggregated span per Scale/release window, Index op, LOOP_WS op or readback op.
    // END.work = entries issued inside it (counter delta, or fixed); status 1 unless done().
    struct op_span {
        ::potal::timeline::scoped_span span;
        const uint64_t *               counter;
        uint64_t                       before;
        op_span(const executor & ex, int stage, size_t op, const uint64_t * c, uint64_t fixed_work) :
            span(ex.tl_on && !::potal::timeline::detail::g_coarse && stage != 0, static_cast<::potal::timeline::stage>(stage), uint32_t(ex.req.run_id),
                 ::potal::timeline::no_id, uint32_t(ex.req.stripe_id),
                 op == no_index ? ::potal::timeline::no_id : uint32_t(op)),
            counter(c), before(c ? *c : 0) {
            span.status = 1;
            span.work   = fixed_work;
        }
        void done() { span.status = 0; }
        void finish() {
            if (counter) span.work = *counter - before;
            counter = nullptr;
            span.close();
        }
        ~op_span() { finish(); }
    };

    template<class F>
    potal_status timeline_call(::potal::timeline::stage stage, size_t op, uint64_t work, F && call,
                              const uint32_t *reply_status = nullptr) {
        if (!tl_on || ::potal::timeline::detail::g_coarse) return call(); // acc.* spans: not in coarse
        const uint32_t tile = op == no_index ? ::potal::timeline::no_id : uint32_t(op);
        const uint32_t pair = op == no_index ? ::potal::timeline::no_id : uint32_t(report.plan.ops[op].pair);
        ::potal::timeline::record(stage, ::potal::timeline::event::begin, 0, uint32_t(req.run_id),
            ::potal::timeline::no_id, uint32_t(req.stripe_id), tile, pair, 0, work);
        const potal_status status = call();
        ::potal::timeline::record(stage, ::potal::timeline::event::end,
            uint8_t(reply_status ? *reply_status : uint32_t(status)), uint32_t(req.run_id),
            ::potal::timeline::no_id, uint32_t(req.stripe_id), tile, pair, 0, work);
        return status;
    }

    potal_status issue_fence() {
        if (hwt.on) hwt.fence_before = potal_paired_hw_cycle();
        const potal_status st = timeline_call(::potal::timeline::stage::acc_fence, current_op, 0,
            [&] { return potal_paired_fence(session); });
        if (hwt.on) hwt.fence_after = potal_paired_hw_cycle();
        return st;
    }

    // H3-8I-25AC GGML_POTAL_STRICT_HW_TIMELINE: one early-event window per Fence. A window opens at a
    // drained point and the next accepted Fence freezes it, so every command issued in between owns
    // it. Reads and the next arm run after that Fence reply and before the next original command.
    struct hw_timeline_state {
        bool     on = false, open = false;
        uint64_t arm_before = 0, arm_after = 0, fence_before = 0, fence_after = 0, stripe_begin = 0;
        uint32_t seq = 0, windows = 0;
        size_t   first_op = 0;
        uint64_t main_loops = 0, residual_loops = 0, readbacks = 0, scale_writes = 0, scale_releases = 0,
                 index_configs = 0, index_writes = 0;
        int      cpu = -1;
    } hwt;

    void hw_disable(const char * stage, potal_status status) {
        hwt.on   = false;
        hwt.open = false;
        ::potal::hw_window::note_failure(stage, int(status));
    }

    void hw_stripe_begin() {
        namespace hwn = ::potal::hw_window;
        if (!req.hw_timeline || hwn::disabled()) return;
        if (!strict || streaming() || req.next_k_prefetch || req.early_k_prefetch || index_queue || hw.dim != POTAL_HW_DIM) {
            hw_disable("route", POTAL_ERR_UNSUPPORTED);
            return;
        }
        const bool probe = hwn::take_probe();
        potal_status st = potal_paired_hw_trace_enable(session, req.hw_counter, probe ? 1 : 0);
        hwn::count_commands(probe ? 2 : 0);
        if (st != POTAL_OK) {
            hw_disable("enable", st);
            return;
        }
        uint64_t ignored = 0;
        if (hwn::take_counter_config()) {
            for (uint32_t i = 0; st == POTAL_OK && i < hwn::counter_count; ++i) {
                st = potal_paired_hw_counter(session, (uint64_t(hwn::counter_events[i]) << 12) | (uint64_t(i) << 4) | 8, &ignored);
                hwn::count_commands(1);
            }
        }
        if (st == POTAL_OK) st = potal_paired_hw_counter(session, 1, &ignored);
        hwn::count_commands(1);
        if (st != POTAL_OK) {
            hw_disable("counter_setup", st);
            return;
        }
        hwt.on = true;
        hwt.stripe_begin = potal_paired_hw_cycle();
#if defined(__linux__)
        hwt.cpu = sched_getcpu();
#endif
        hw_arm();
    }

    void hw_arm() {
        const potal_status st = potal_paired_hw_trace_arm(session, &hwt.arm_before, &hwt.arm_after);
        ::potal::hw_window::count_commands(1);
        if (st != POTAL_OK) {
            hw_disable("arm", st);
            return;
        }
        const potal_paired_counts & c = report.counts;
        hwt.open = true;
        hwt.first_op = last_op;
        hwt.main_loops = c.main_loop_ws;
        hwt.residual_loops = c.residual_loop_ws;
        hwt.readbacks = c.readbacks;
        hwt.scale_writes = c.scale_writes;
        hwt.scale_releases = c.scale_releases;
        hwt.index_configs = c.index_configs;
        hwt.index_writes = c.index_writes;
    }

    // Identity and composition of the open window, from the plan and the commands issued since its arm.
    void hw_fill_window(::potal::hw_window::record & r) const {
        namespace hwn = ::potal::hw_window;
        const potal_paired_counts & c = report.counts;
        r.node_id = req.hw_node;
        r.timeline_run = req.hw_timeline_run;
        r.layer_id = req.hw_layer;
        r.stripe_id = uint32_t(req.stripe_id);
        r.window_seq = hwt.seq;
        r.phase = req.hw_phase;
        r.cpu = hwt.cpu;
        r.first_op = uint32_t(hwt.first_op);
        r.last_op = uint32_t(last_op);
        r.j_group = hwn::no_id;
        r.panel = hwn::no_id;
        r.main_loops = uint32_t(c.main_loop_ws - hwt.main_loops);
        r.residual_loops = uint32_t(c.residual_loop_ws - hwt.residual_loops);
        r.readbacks = uint32_t(c.readbacks - hwt.readbacks);
        r.scale_writes = uint32_t(c.scale_writes - hwt.scale_writes);
        r.scale_releases = uint32_t(c.scale_releases - hwt.scale_releases);
        r.index_configs = uint32_t(c.index_configs - hwt.index_configs);
        r.index_writes = uint32_t(c.index_writes - hwt.index_writes);
        r.cycle_arm_before = hwt.arm_before;
        r.cycle_arm_after = hwt.arm_after;
        uint32_t planned_main = 0, planned_residual = 0;
        for (size_t i = hwt.first_op; i < last_op && i < report.plan.ops.size(); ++i) {
            const potal_paired_op & op = report.plan.ops[i];
            const bool is_main = op.kind == potal_paired_op_kind::main_gemm;
            if (!is_main && op.kind != potal_paired_op_kind::residual_gemm) continue;
            planned_main += is_main ? 1 : 0;
            planned_residual += is_main ? 0 : 1;
            if (r.panel == hwn::no_id) {
                r.panel = uint32_t(op.panel);
                r.j_group = uint32_t(op.j_group);
                r.pair = uint8_t(op.pair);
            }
        }
        const bool agrees = planned_main == r.main_loops && planned_residual == r.residual_loops;
        const hwn::window_label label = hwn::label_window(r.main_loops, r.residual_loops, agrees);
        r.kind = uint8_t(label.k);
        r.confidence = uint8_t(label.c);
    }

    potal_status hw_read_fields(::potal::hw_window::record & r) {
        namespace hwn = ::potal::hw_window;
        uint32_t reads = 0;
        potal_status read_status = POTAL_OK;
        const auto read = [&](uint32_t position, uint32_t field) {
            ++reads;
            read_status = potal_paired_hw_trace_read(session, field, &r.field[position]);
            if (read_status != POTAL_OK) return false;
            r.read_mask = uint16_t(r.read_mask | (1u << position));
            return true;
        };
        bool ok = read(hwn::f_flags, hwn::trace_flags);
        if (ok) {
            const uint64_t flags = r.field[hwn::f_flags];
            if ((flags & hwn::flag_armed) != 0 || (flags & hwn::flag_seen_fence_accept) == 0) r.status |= hwn::st_not_frozen;
            if ((flags & hwn::flag_overflow) != 0) r.status |= hwn::st_overflow;
            const uint64_t pair0 = hwn::flag_seen_mac0 | hwn::flag_seen_b0 | hwn::flag_seen_dma0;
            const uint64_t pair1 = hwn::flag_seen_mac1 | hwn::flag_seen_b1 | hwn::flag_seen_dma1;
            if (r.panel == hwn::no_id && (flags & pair1) != 0 && (flags & pair0) == 0) r.pair = 1;
            if ((flags & (r.pair != 0 ? pair0 : pair1)) != 0) r.status |= hwn::st_other_pair;
            const hwn::field_map & m = hwn::pair_fields[r.pair != 0 ? 1 : 0];
            ok = read(hwn::f_start, hwn::trace_start) && read(hwn::f_end, hwn::trace_end);
            if (ok && (flags & hwn::flag_seen_busy) != 0)
                ok = read(hwn::f_busy_first, hwn::trace_busy_first) && read(hwn::f_busy_last, hwn::trace_busy_last);
            if (ok && (flags & (r.pair != 0 ? hwn::flag_seen_mac1 : hwn::flag_seen_mac0)) != 0)
                ok = read(hwn::f_mac_first, m.mac_first) && read(hwn::f_mac_last, m.mac_last) &&
                     read(hwn::f_mac_cycles, m.mac_cycles);
            if (ok && (flags & (r.pair != 0 ? hwn::flag_seen_b1 : hwn::flag_seen_b0)) != 0)
                ok = read(hwn::f_bwrite_first, m.bwrite_first) && read(hwn::f_bwrite_last, m.bwrite_last);
            if (ok && (flags & (r.pair != 0 ? hwn::flag_seen_dma1 : hwn::flag_seen_dma0)) != 0)
                ok = read(hwn::f_bdma_first, m.bdma_first) && read(hwn::f_bdma_last, m.bdma_last);
        }
        hwn::count_commands(reads);
        return read_status;
    }

    void hw_close_window() {
        namespace hwn = ::potal::hw_window;
        hwt.open = false;
        hwn::record * r = hwn::acquire_window();
        if (r == nullptr) {
            hwt.on = false;
            return;
        }
        *r = hwn::record{};
        hw_fill_window(*r);
        r->cycle_fence_before = hwt.fence_before;
        r->cycle_fence_after = hwt.fence_after;
        ++hwt.seq;
        ++hwt.windows;
        const potal_status read_status = hw_read_fields(*r);
        r->cycle_read_end = potal_paired_hw_cycle();
        if (read_status != POTAL_OK) {
            r->status |= hwn::st_read_failed;
            hw_disable("read", read_status);
        }
    }

    void hw_stripe_end() {
        namespace hwn = ::potal::hw_window;
        hwt.on = false;
        hwn::stripe_record * s = hwn::acquire_stripe();
        if (s == nullptr) return;
        *s = hwn::stripe_record{};
        s->node_id = req.hw_node;
        s->timeline_run = req.hw_timeline_run;
        s->stripe_id = uint32_t(req.stripe_id);
        s->windows = hwt.windows;
        s->cycle_begin = hwt.stripe_begin;
        uint64_t ignored = 0;
        potal_status st = potal_paired_hw_counter(session, 4, &ignored);
        hwn::count_commands(1);
        for (uint32_t i = 0; st == POTAL_OK && i < hwn::counter_count; ++i) {
            st = potal_paired_hw_counter(session, uint64_t(i) << 4, &s->counter[i]);
            hwn::count_commands(1);
        }
        if (st == POTAL_OK) {
            st = potal_paired_hw_counter(session, 2, &ignored);
            hwn::count_commands(1);
        }
        s->cycle_end = potal_paired_hw_cycle();
        if (st != POTAL_OK) {
            s->status = 1;
            hw_disable("counter_read", st);
        }
    }

    void hw_after_fence(bool final_drain) {
        if (hwt.open) hw_close_window();
        if (!hwt.on) return;
        if (final_drain) {
            hw_stripe_end();
        } else {
            hw_arm();
        }
    }

    potal_status issue_readback(const potal_acc_readback & r, size_t op) {
        return timeline_call(::potal::timeline::stage::acc_readback, op,
            uint64_t(r.i_tiles * hw.dim - r.pad_i) * (r.j_tiles * hw.dim - r.pad_j) * sizeof(int32_t),
            [&] { return potal_paired_acc_readback_issue(session, &r); });
    }

    potal_status issue_scale_write(uint32_t slot, uint32_t generation, uint32_t column, uint32_t carrier) {
        if (!tl_detail) return potal_paired_scale_write(session, slot, generation, column, carrier);
        return timeline_call(::potal::timeline::stage::acc_scale_write, current_op, 1,
            [&] { return potal_paired_scale_write(session, slot, generation, column, carrier); });
    }

    potal_status issue_scale_release(uint32_t slot, uint32_t generation, uint32_t column) {
        if (!tl_detail) return potal_paired_scale_release(session, slot, generation, column);
        return timeline_call(::potal::timeline::stage::acc_scale_release, current_op, 1,
            [&] { return potal_paired_scale_release(session, slot, generation, column); });
    }

    potal_status issue_stream_release(potal_h2_ref ref, uint32_t slot, uint32_t generation, uint32_t column) {
        if (!tl_detail) return potal_paired_stream_scale_release(session, ref, slot, generation, column);
        return timeline_call(::potal::timeline::stage::acc_scale_release, current_op, 1,
            [&] { return potal_paired_stream_scale_release(session, ref, slot, generation, column); });
    }
    struct managed_panel {
        potal_h2_ref reference{};
        bool prefetched = false, retired = false;
    };
    std::vector<managed_panel> panels;
    enum class stream_action_kind { declare_panel, prefetch_panel, scale, index, loop, wait_pair, retire_panel, release, fence, readback };
    struct stream_action {
        stream_action_kind kind;
        size_t index;
    };
    std::vector<stream_action> stream_actions;
    std::vector<size_t> stream_scale_base;
    std::vector<bool> stream_panel_retired;
    struct index_profile_sample {
        size_t op = no_index, ordinal = no_index, scale_window = no_index, residual_op = no_index;
        uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0, writes = 0;
        bool complete = false, issue_sampled = false;
    } index_profile;
    enum class window_kind { index_config, index_write, descriptor, residual_issue,
                             alias_fence, completion_fence, final_drain };
    struct window_record {
        window_kind kind{};
        size_t op = no_index, window = no_index, entries = 0, calls = 0;
        uint64_t start = 0, end = 0;
        potal_status status = POTAL_OK;
    };
    bool window_profile = false;
    std::vector<window_record> window_records;
    std::vector<size_t> op_to_window;
    size_t window_used = 0, current_op = no_index;

    bool prepare_window_profile() {
        if (!window_profile) return true;
        // At most four window spans, two local drains and all dependency drains
        // per op, plus the terminal drain. Checked arithmetic bounds storage.
        size_t capacity = 0;
        if (!mul(report.plan.ops.size(), size_t(6), capacity) || !add(capacity, 1, capacity)) return false;
        for (const auto & op : report.plan.ops)
            if (!add(capacity, op.deps.size(), capacity)) return false;
        window_records.resize(capacity);
        op_to_window.assign(report.plan.ops.size(), no_index);
        size_t ordinal = 0;
        for (const auto & index : report.plan.ops) {
            if (index.kind != potal_paired_op_kind::index_program) continue;
            for (const auto & op : report.plan.ops)
                if (op.residency == index.residency && op.window == index.window)
                    op_to_window[op.id] = ordinal;
            ++ordinal;
        }
        return true;
    }
    window_record * window_begin(window_kind kind, size_t op, size_t calls = 1) {
        if (!window_profile) return nullptr;
        auto & r = window_records[window_used++];
        r.kind = kind;
        r.op = op;
        r.window = op == no_index ? no_index : op_to_window[op];
        r.calls = calls;
        if (r.window != no_index) {
            const auto & p = report.plan.ops[op];
            r.entries = report.tile.panels[p.panel].windows[p.window].active_rows;
        }
        r.start = index_profile_cycles();
        return &r;
    }
    void window_end(window_record * r, potal_status status) {
        if (!r) return;
        r->end = index_profile_cycles();
        r->status = status;
    }
    void print_window_profile() const {
        static const char * names[] = {"index_config", "index_write", "descriptor", "residual_issue",
                                      "alias_fence", "completion_fence", "final_drain"};
#if defined(__riscv) && __riscv_xlen == 64
        constexpr unsigned supported = 1;
#else
        constexpr unsigned supported = 0;
#endif
        for (size_t i = 0; i < window_used; ++i) {
            const auto & r = window_records[i];
            const auto * op = r.op == no_index ? nullptr : &report.plan.ops[r.op];
            std::fprintf(stderr, "[POTAL_INDEX_WINDOW] kind=%s run=%" PRIu64
                " stripe=%zu op=%zu window=%zu group=%zu panel=%zu pair=%zu entries=%zu calls=%zu"
                " status=%u start=%" PRIu64 " end=%" PRIu64 " cycle_supported=%u final_checked=1\n",
                names[size_t(r.kind)], req.run_id, req.stripe_id, r.op, r.window,
                op ? op->j_group : no_index, op ? op->panel : no_index, op ? op->pair : no_index,
                r.entries, r.calls, unsigned(r.status), r.start, r.end, supported);
        }
    }
    enum cost_kind { cost_prepare, cost_declare, cost_prefetch, cost_scale, cost_release,
                     cost_index, cost_main, cost_residual, cost_wait, cost_retire,
                     cost_fence, cost_readback, cost_begin, cost_end, cost_deps, cost_other, cost_count };
    bool cost_profile = false;
    uint64_t cost_cycles[cost_count] = {}, cost_calls[cost_count] = {};
    uint64_t cost_start = 0, cost_stop = 0, cost_clock_before = 0, cost_clock_after = 0;
    exec_clock::time_point cost_wall_start, cost_wall_stop;
    uint64_t cost_now() const { return cost_profile ? index_profile_cycles() : 0; }
    void cost_add(cost_kind kind, uint64_t before) {
        if (!cost_profile) return;
        cost_cycles[kind] += index_profile_cycles() - before;
        ++cost_calls[kind];
    }
    void cost_begin_clock() {
        if (!cost_profile) return;
        // Session is idle here, before BEGIN / ordinary playback.
        cost_clock_before = index_profile_cycles();
        cost_wall_start = exec_clock::now();
        cost_start = index_profile_cycles();
    }
    void cost_end_clock() {
        if (!cost_profile) return;
        // Only after successful END / final checked Fence.
        cost_stop = index_profile_cycles();
        cost_wall_stop = exec_clock::now();
        cost_clock_after = index_profile_cycles();
    }
    void print_cost_profile() const {
        if (!cost_profile) return;
        const uint64_t total = cost_stop - cost_start;
        static const char * names[] = {"prepare", "declare", "prefetch", "scale", "release",
            "index", "main", "residual", "wait", "retire", "fence", "readback",
            "begin", "end", "deps", "other"};
        uint64_t sum = 0;
        for (size_t i = cost_declare; i < cost_count; ++i) sum += cost_cycles[i];
        std::fprintf(stderr, "[POTAL_GRAPH_CPU] mode=%s total=%" PRIu64 " bucket_sum=%" PRIu64
            " unbucketed=%" PRIu64 " pair_waits=%" PRIu64
            " hardware_waiting=0 primary_performance=0\n",
            streaming() ? "early" : "ktile", total, sum, total - sum, report.counts.stream_pair_waits);
        std::fprintf(stderr, "[POTAL_GRAPH_CLOCK] cpu_min=%" PRIu64 " cpu_max=%" PRIu64
            " monotonic_ns=%" PRId64 " endpoints_drained=1 hardware_waiting=0 primary_performance=0\n",
            total, cost_clock_after - cost_clock_before,
            std::chrono::duration_cast<std::chrono::nanoseconds>(cost_wall_stop - cost_wall_start).count());
        for (size_t i = 0; i < cost_count; ++i)
            std::fprintf(stderr, "[POTAL_GRAPH_BUCKET] kind=%s calls=%" PRIu64 " cpu_cycles=%" PRIu64 "\n",
                names[i], cost_calls[i], cost_cycles[i]);
    }
    size_t                        drained_upto = 0; // every op with id < drained_upto completed
    size_t                        last_op      = 0; // ops [0, last_op) were handled
    size_t                        pending_readback[2] = { potal_paired_no_index, potal_paired_no_index };
    bool                          window_diag = false;
    std::vector<int32_t>           window_expected; // original lane rows x N, separate J-group prefixes
    std::unique_ptr<int32_t, decltype(&std::free)> window_snapshot{ nullptr, &std::free };
    size_t                        window_ldc = 0;
    size_t                        window_fences = 0, window_readbacks = 0, window_readback_tiles = 0;

    bool profile = false;
    bool measure = true;
    bool early_trace = false;
    bool residual_trace = false;
    exec_clock::time_point plan_start;
    double plan_s = 0, pack_s = 0, scale_write_s = 0, scale_release_s = 0;
    double index_s = 0, main_issue_s = 0, residual_issue_s = 0, readback_s = 0;

    ~executor() {
        if (hwt.open) {
            namespace hwn = ::potal::hw_window;
            hwt.open = false;
            if (hwn::record * r = hwn::acquire_window()) {
                *r = hwn::record{};
                hw_fill_window(*r);
                r->status = hwn::st_aborted;
            }
        }
        if (!profile) return;
        if (plan_start != exec_clock::time_point{}) plan_s += seconds_since(plan_start);
        std::fprintf(stderr,
                     "[POTAL_PROFILE] run_id=%" PRIu64 " stripe=%zu status=%s plan_ms=%.6f pack_ms=%.6f "
                     "scale_write_ms=%.6f scale_release_ms=%.6f index_ms=%.6f main_issue_ms=%.6f "
                     "residual_issue_ms=%.6f residual_prefetch_issue_ms=%.6f readback_ms=%.6f fence_ms=%.6f "
                     "main_prefetch_issue_ms=%.6f\n",
                     req.run_id, req.stripe_id, potal_paired_status_name(report.status), plan_s * 1e3, pack_s * 1e3,
                     scale_write_s * 1e3, scale_release_s * 1e3, index_s * 1e3, main_issue_s * 1e3,
                     residual_issue_s * 1e3, report.counts.residual_prefetch_issue_s * 1e3,
                     readback_s * 1e3, report.counts.fence_s * 1e3, report.counts.main_prefetch_issue_s * 1e3);
        if (req.next_k_prefetch) {
            const auto q = potal_paired_h2_query(session);
            std::fprintf(stderr,
                         "[POTAL_COMPLETION] run_id=%" PRIu64 " stripe=%zu enabled=%u "
                         "calls=%" PRIu64 " reused=%" PRIu64 " bookkeeping=%" PRIu64
                         " cpu_fences=%" PRIu64 " raw_commands=%" PRIu64 "\n",
                         req.run_id, req.stripe_id, q.completion_reuse, q.completion_calls,
                         q.completion_reuses, q.completion_bookkeeping,
                         q.completion_cpu_fences, q.core.commands);
        }
    }

    executor(const potal_paired_request & r, potal_paired_session * s, potal_paired_report & rep,
             const potal_paired_geometry & g) :
        req(r),
        session(s),
        report(rep),
        hw(g) {}

    bool streaming() const { return req.stream != potal_paired_stream_mode::off; }
    exec_clock::time_point time_now() const { return measure ? exec_clock::now() : exec_clock::time_point{}; }

    // Compile metadata lifetimes before publication. The immutable H2 manifest
    // remains the numerical authority; only its completion/metadata schedule
    // changes. No allocation, timer, or source mutation belongs in playback.
    potal_paired_status prepare_stream() {
        const char * indexed_option = std::getenv("POTAL_STREAM_PREPARE_INDEXED");
        const bool indexed = indexed_option && std::strcmp(indexed_option, "1") == 0;
        const auto & plan = report.plan;
        // Keep the default legacy search. The opt-in lists retain validated op
        // IDs in original Plan order and affect only pre-publication discovery.
        std::vector<std::vector<size_t>> residency_ops(indexed ? plan.residencies.size() : 0);
        std::vector<std::vector<size_t>> readback_ops(indexed ? report.tile.j_groups : 0);
        std::vector<std::vector<size_t>> alias_windows(indexed ? plan.residencies.size() : 0);
        if (indexed) {
            for (const auto & op : plan.ops) {
                if (op.kind == potal_paired_op_kind::index_program ||
                    op.kind == potal_paired_op_kind::main_gemm ||
                    op.kind == potal_paired_op_kind::residual_gemm)
                    residency_ops[op.residency].push_back(op.id);
                else if (op.kind == potal_paired_op_kind::acc_complete)
                    readback_ops[op.j_group].push_back(op.id);
            }
        }
        hw_generation.assign(plan.scale_windows.size(), 0);
        stream_scale_base.resize(plan.scale_windows.size());
        panels.resize(plan.residencies.size());
        stream_panel_retired.assign(plan.residencies.size(), false);
        std::vector<std::vector<size_t>> allocations(plan.residencies.size());
        for (const auto & w : plan.scale_windows) {
            if (scale_owner[w.index] == w.index) allocations[w.residency].push_back(w.index);
            else if (indexed) alias_windows[w.residency].push_back(w.index);
        }
        std::vector<size_t> slot_owner(hw.scale_entries, no_index);
        bool live_generation[POTAL_GENERATION_MAX + 1] = {};
        size_t live_pair[potal_paired_pairs] = {no_index, no_index};
        uint32_t generation = *req.generation;
        const auto action = [&](stream_action_kind kind, size_t id) { stream_actions.push_back({kind, id}); };
        const auto retire = [&](size_t r, bool global) {
            if (global) action(stream_action_kind::fence, r);
            else action(stream_action_kind::wait_pair, r);
            for (const size_t id : allocations[r]) {
                action(stream_action_kind::release, id);
                const auto & w = plan.scale_windows[id];
                for (size_t s = 0; s < w.slots; ++s) slot_owner[stream_scale_base[id] + s] = no_index;
                live_generation[hw_generation[id]] = false;
            }
            action(stream_action_kind::retire_panel, r);
            live_pair[plan.residencies[r].pair] = no_index;
        };
        const auto reserve = [&](size_t r) {
            // First-fit uses the entire physical live set, not fixed halves.
            // Revert only this dry-run reservation on failure; no command exists.
            auto trial = slot_owner;
            for (const size_t id : allocations[r]) {
                const auto & w = plan.scale_windows[id];
                size_t start = 0, span = 0;
                for (; start + span < trial.size() && span < w.slots; ) {
                    if (trial[start + span] == no_index) ++span;
                    else { start += span + 1; span = 0; }
                }
                if (span != w.slots) return false;
                stream_scale_base[id] = start;
                for (size_t s = 0; s < span; ++s) trial[start + s] = id;
            }
            slot_owner = std::move(trial);
            return true;
        };
        for (size_t group = 0; group < report.tile.j_groups; ++group) {
            const size_t begin = group * report.tile.k_panels;
            const size_t end = begin + report.tile.k_panels;
            for (size_t r = begin; r < end; ++r) {
                const auto & residency = plan.residencies[r];
                if (req.stream == potal_paired_stream_mode::bounded && (r - begin) % 2 == 0 && r != begin) {
                    action(stream_action_kind::fence, r);
                    ++report.counts.stream_batches;
                    for (size_t pair = 0; pair < potal_paired_pairs; ++pair)
                        if (live_pair[pair] != no_index) retire(live_pair[pair], false);
                }
                if (live_pair[residency.pair] != no_index) retire(live_pair[residency.pair], false);
                if (!reserve(r)) {
                    // Both earlier panels have submitted every consumer. A
                    // capacity boundary releases only these sealed allocations.
                    ++report.counts.stream_capacity_boundaries;
                    if (req.stream == potal_paired_stream_mode::bounded) action(stream_action_kind::fence, r);
                    for (size_t pair = 0; pair < potal_paired_pairs; ++pair)
                        if (live_pair[pair] != no_index) retire(live_pair[pair], false);
                    if (!reserve(r))
                        return fail(potal_paired_status::scale_window_capacity, "stream_scale_capacity",
                                    "one panel's unique Scale live set exceeds hardware capacity", POTAL_ERR_CAPACITY);
                }
                action(stream_action_kind::declare_panel, r);
                live_pair[residency.pair] = r;
                for (const size_t id : allocations[r]) {
                    uint32_t attempts = 0;
                    do { generation = generation % POTAL_GENERATION_MAX + 1; ++attempts; }
                    while (live_generation[generation] && attempts <= POTAL_GENERATION_MAX);
                    if (live_generation[generation])
                        return fail(potal_paired_status::scale_window_capacity, "stream_generation",
                                    "all hardware generations remain live", POTAL_ERR_CAPACITY);
                    live_generation[generation] = true;
                    hw_generation[id] = generation;
                    action(stream_action_kind::scale, id);
                }
                const auto alias = [&](const potal_paired_scale_window & w) {
                    const size_t owner = scale_owner[w.index];
                    const auto & panel = report.tile.panels[residency.panel];
                    const auto & window = panel.windows[w.window];
                    const size_t first = report.tile.fragments[window.fragment_begin].block_id;
                    hw_generation[w.index] = hw_generation[owner];
                    stream_scale_base[w.index] = stream_scale_base[owner] +
                        (first - panel.block_begin) * plan.scale_windows[owner].j_tiles;
                    ++report.counts.scale_reused_windows;
                    report.counts.scale_reused_columns += w.blocks * residency.cols;
                };
                if (indexed) {
                    for (const size_t id : alias_windows[r]) alias(plan.scale_windows[id]);
                } else {
                    for (const auto & w : plan.scale_windows)
                        if (w.residency == r && scale_owner[w.index] != w.index) alias(w);
                }
                const auto emit_op = [&](const potal_paired_op & op) {
                    if (op.kind == potal_paired_op_kind::index_program) {
                        if (op.window != 0) {
                            action(req.stream == potal_paired_stream_mode::bounded ?
                                   stream_action_kind::fence : stream_action_kind::wait_pair, r);
                        }
                        action(stream_action_kind::index, op.id);
                    } else if (op.kind == potal_paired_op_kind::main_gemm ||
                               op.kind == potal_paired_op_kind::residual_gemm) {
                        action(stream_action_kind::loop, op.id);
                    }
                };
                if (indexed) {
                    for (const size_t id : residency_ops[r]) emit_op(plan.ops[id]);
                } else {
                    for (const auto & op : plan.ops)
                        if (op.residency == r) emit_op(op);
                }
            }
            // Until full readback producer ordering is proven, retain this
            // output-epoch drain. It is not a per-K-panel barrier.
            action(stream_action_kind::fence, end - 1);
            ++report.counts.stream_batches;
            if (indexed) {
                for (const size_t id : readback_ops[group]) action(stream_action_kind::readback, id);
            } else {
                for (const auto & op : plan.ops)
                    if (op.j_group == group && op.kind == potal_paired_op_kind::acc_complete)
                        action(stream_action_kind::readback, op.id);
            }
            action(stream_action_kind::fence, end - 1);
            for (size_t pair = 0; pair < potal_paired_pairs; ++pair)
                if (live_pair[pair] != no_index) retire(live_pair[pair], false);
        }
        if (req.stream == potal_paired_stream_mode::bounded) {
            // Both panels' Scale live sets were reserved without overlap.
            // Front-load the second panel's metadata when no retirement was
            // needed to make it fit. Keep every compute and Index op in order.
            for (size_t i = 0; i < stream_actions.size(); ++i) {
                if (stream_actions[i].kind != stream_action_kind::declare_panel) continue;
                const size_t r = stream_actions[i].index;
                if (report.plan.residencies[r].panel % 2 == 0) continue;
                size_t first = i;
                bool independent = true;
                while (first > 0 && stream_actions[first - 1].kind != stream_action_kind::declare_panel) {
                    --first;
                    const auto kind = stream_actions[first].kind;
                    if (kind == stream_action_kind::release || kind == stream_action_kind::retire_panel)
                        independent = false;
                }
                if (!independent || first == 0 || stream_actions[first - 1].index + 1 != r) continue;
                while (first < i && stream_actions[first].kind == stream_action_kind::scale) ++first;
                size_t last = i + 1;
                while (last < stream_actions.size() && stream_actions[last].kind == stream_action_kind::scale) ++last;
                std::rotate(stream_actions.begin() + first, stream_actions.begin() + i, stream_actions.begin() + last);
                i = last - 1;
            }
        }
        if (req.stream == potal_paired_stream_mode::continuous_early) {
            // Move only a free next panel's declaration and B producer.
            // Existing release/retirement, Scale, Index and compute order stay
            // fixed; no drain is inserted to make a busy pair eligible.
            std::vector<stream_action> early_actions;
            early_actions.reserve(stream_actions.size());
            std::vector<bool> predeclared(plan.residencies.size(), false);
            size_t declared_pair[potal_paired_pairs] = {no_index, no_index};
            for (const auto & item : stream_actions) {
                if (item.kind == stream_action_kind::declare_panel) {
                    if (predeclared[item.index]) continue;
                    declared_pair[plan.residencies[item.index].pair] = item.index;
                } else if (item.kind == stream_action_kind::retire_panel) {
                    declared_pair[plan.residencies[item.index].pair] = no_index;
                }
                early_actions.push_back(item);
                if (item.kind != stream_action_kind::loop) continue;
                const auto & op = plan.ops[item.index];
                if (op.kind != potal_paired_op_kind::main_gemm) continue;
                const size_t next = op.residency + 1;
                if (next == plan.residencies.size()) continue;
                const auto & target = plan.residencies[next];
                if (target.j_group != op.j_group || target.panel != op.panel + 1 ||
                    target.pair == op.pair || declared_pair[target.pair] != no_index) continue;
                early_actions.push_back({stream_action_kind::declare_panel, next});
                early_actions.push_back({stream_action_kind::prefetch_panel, next});
                predeclared[next] = true;
                declared_pair[target.pair] = next;
            }
            stream_actions = std::move(early_actions);
        }
        report.last_generation = generation;
        report.counts.residual_staging_bytes = staging.bytes();
        for (const auto & window : staging.windows) {
#if defined(POTAL_W4A4)
            report.counts.residual_pitch_padding_bytes += staging.rows * (window.lda / 2 - potal_int4_row_bytes(window.cols));
#else
            report.counts.residual_pitch_padding_bytes += staging.rows * (window.lda - window.cols);
#endif
            const auto & w = report.tile.panels[window.panel].windows[window.index];
#if defined(POTAL_W4A4)
            report.counts.residual_load_bytes_declared += staging.rows * potal_int4_row_bytes(w.active_rows) * report.tile.j_groups;
        }
        // Staging is shared across J groups. Count group 0's useful packed
        // bytes, for both shared and caller-supplied expanded entry storage.
        for (const auto & op : plan.ops) {
            if (op.kind != potal_paired_op_kind::index_program || op.j_group != 0) continue;
            for (size_t e = op.entry_begin; e < op.entry_end; ++e) {
                const auto & entry = plan.index_entries[e];
                if (entry.filler) continue;
                const bool previous_low = entry.slot % 2 != 0 && e != op.entry_begin &&
                    plan.index_entries[e - 1].slot + 1 == entry.slot && !plan.index_entries[e - 1].filler;
                if (!previous_low) report.counts.residual_valid_bytes += staging.rows;
            }
        }
#else
            report.counts.residual_load_bytes_declared += staging.rows * w.active_rows * report.tile.j_groups;
        }
        for (const auto & entry : plan.index_entries)
            if (!entry.filler) report.counts.residual_valid_bytes += staging.rows;
        report.counts.residual_valid_bytes /= report.tile.j_groups;
#endif
        const char * manifest = std::getenv("POTAL_STREAM_MANIFEST");
        if (manifest && std::strcmp(manifest, "1") == 0) {
            size_t ordinal = 0;
            for (const auto & item : stream_actions) {
                const bool prefetch = item.kind == stream_action_kind::prefetch_panel;
                if (item.kind != stream_action_kind::loop && !prefetch) continue;
                const auto & op = plan.ops[prefetch ? plan.residencies[item.index].main_gemm_op : item.index];
                std::fprintf(stderr,
                    "[POTAL_STREAM_MANIFEST] run=%" PRIu64 " stripe=%zu group=%zu panel=%zu pair=%zu "
                    "ordinal=%zu path=%s window=%zu generation=%u I=%zu J=%zu K=%zu "
                    "a_sp=%zu b_sp=%zu acc=%zu mode=%s\n",
                    req.run_id, req.stripe_id, op.j_group, op.panel, op.pair, ordinal++,
                    prefetch ? "b_prefetch" : op.kind == potal_paired_op_kind::main_gemm ? "main" : "residual",
                    op.window, prefetch ? 0 : hw_generation[op.scale_window],
                    prefetch ? size_t(1) : op.i_tiles, op.j_tiles, op.k_tiles,
                    prefetch ? no_index : op.a_sp_begin, op.b_sp_begin, prefetch ? no_index : op.acc_bank,
                    req.stream == potal_paired_stream_mode::bounded ? "bounded" :
                    req.stream == potal_paired_stream_mode::continuous_early ? "continuous_early" : "continuous");
            }
        }
        const char * audit = std::getenv("POTAL_STREAM_PREPARE_AUDIT");
        if (audit && std::strcmp(audit, "1") == 0) {
            for (size_t i = 0; i < stream_actions.size(); ++i)
                std::fprintf(stderr, "[POTAL_STREAM_PREPARE_ACTION] ordinal=%zu kind=%u id=%zu\n",
                    i, unsigned(stream_actions[i].kind), stream_actions[i].index);
            for (size_t i = 0; i < plan.scale_windows.size(); ++i)
                std::fprintf(stderr, "[POTAL_STREAM_PREPARE_SCALE] window=%zu owner=%zu base=%zu generation=%u\n",
                    i, scale_owner[i], stream_scale_base[i], hw_generation[i]);
        }
        return potal_paired_status::ok;
    }

    void prepare_index_profile() {
        const char * option = std::getenv("POTAL_INDEX_PROFILE");
        if (req.stripe_id != 0 || !option || std::strcmp(option, "1") != 0 ||
            (streaming() ? req.stream != potal_paired_stream_mode::continuous_early :
                           !req.ktile_scale_reuse || req.next_k_prefetch)) return;
        size_t ordinal = 0;
        const auto select = [&](const potal_paired_op & op) {
            if (op.j_group != 0 || op.panel != 0 || op.window != 0) return;
            if (op.kind == potal_paired_op_kind::index_program) index_profile.op = op.id;
            if (op.kind == potal_paired_op_kind::residual_gemm) {
                index_profile.ordinal = ordinal;
                index_profile.scale_window = op.scale_window;
                index_profile.residual_op = op.id;
            }
        };
        if (streaming()) {
            for (const auto & action : stream_actions) {
                if (action.kind == stream_action_kind::index || action.kind == stream_action_kind::loop)
                    select(report.plan.ops[action.index]);
                if (action.kind == stream_action_kind::loop ||
                    action.kind == stream_action_kind::prefetch_panel) ++ordinal;
            }
        } else {
            for (const auto & op : report.plan.ops) {
                select(op);
                if (op.kind == potal_paired_op_kind::main_gemm ||
                    op.kind == potal_paired_op_kind::residual_gemm) ++ordinal;
            }
        }
    }

    // Called only after normal playback completion: STREAM_END or final K-tile Fence.
    // Hash immutable descriptor/entry values here, never in the measured issue loop.
    void print_index_profile() const {
        if (!index_profile.complete || !index_profile.issue_sampled) return;
        const auto & op = report.plan.ops[index_profile.op];
        const auto & panel = report.tile.panels[op.panel];
        uint64_t contents = UINT64_C(14695981039346656037);
        for (size_t e = op.entry_begin; e < op.entry_end; ++e) {
            const auto & entry = report.plan.index_entries[e];
            contents = (contents ^ entry.slot) * UINT64_C(1099511628211);
            contents = (contents ^ entry.resident_k) * UINT64_C(1099511628211);
        }
#if defined(__riscv) && __riscv_xlen == 64
        constexpr unsigned cycle_supported = 1;
#else
        constexpr unsigned cycle_supported = 0;
#endif
        std::fprintf(stderr,
            "[POTAL_INDEX_PROFILE] run=%" PRIu64 " stripe=%zu group=%zu panel=%zu window=%zu "
            "pair=%zu ordinal=%zu generation=%u entries=%zu config_issued=1 write_issued=%" PRIu64
            " config_status=%u write_status=%u t0=%" PRIu64 " t1=%" PRIu64 " t2=%" PRIu64
            " config_cpu_cycles=%" PRIu64 " writes_cpu_cycles=%" PRIu64 " total_cpu_cycles=%" PRIu64
            " cycle_supported=%u software_only=%u rtl_waiting=0 primary_performance=0"
            " mode=%s end=%s weight_k_begin=%zu weight_k_rows=%zu weight_col_begin=%zu weight_cols=%zu"
            " weight_ldb=%zu b_sp=%zu j_tiles=%zu active_rows=%zu index_hash=%016" PRIx64
            " t3=%" PRIu64 " residual_prepare_cpu_cycles=%" PRIu64
            " t4=%" PRIu64 " residual_api_cpu_cycles=%" PRIu64 " residual_issued=1 residual_api=%s\n",
            req.run_id, req.stripe_id, op.j_group, op.panel, op.window, op.index_buffer,
            index_profile.ordinal, hw_generation[index_profile.scale_window], op.entry_end - op.entry_begin,
            index_profile.writes, unsigned(POTAL_OK), unsigned(POTAL_OK),
            index_profile.t0, index_profile.t1, index_profile.t2,
            index_profile.t1 - index_profile.t0, index_profile.t2 - index_profile.t1,
            index_profile.t2 - index_profile.t0, cycle_supported,
            unsigned(req.stream_counter != nullptr), streaming() ? "continuous_early" : "ktile",
            streaming() ? "stream_end" : "final_fence",
            panel.k_begin, panel.k_rows, op.j_group * report.tile.tile_J * hw.dim,
            group_j_tiles(op.j_group) * hw.dim - group_pad_j(op.j_group),
            req.weight->ldb, op.index_b_base, op.index_j_tiles, op.index_active_rows, contents,
            index_profile.t3, index_profile.t3 - index_profile.t2,
            index_profile.t4, index_profile.t4 - index_profile.t3,
            streaming() ? "potal_paired_stream_loop_issue" : "potal_paired_loop_ws_issue");
    }

    potal_paired_status run_stream() {
        potal_stream_config config{};
        config.continuous = req.stream != potal_paired_stream_mode::bounded;
        config.early_b_only = req.stream == potal_paired_stream_mode::continuous_early;
        size_t prefix = 0, bytes = 0;
#if defined(POTAL_W4A4)
        if (!mul(req.k - 1, req.weight->ldb / 2, prefix) || !add(prefix, potal_int4_row_bytes(req.n), bytes))
#else
        if (!mul(req.k - 1, req.weight->ldb, prefix) || !add(prefix, req.n, bytes))
#endif
            return fail(potal_paired_status::invalid_argument, "stream_source", "B extent overflow", POTAL_OK);
        config.weight = {req.weight->b, req.k, req.n, req.weight->ldb, bytes};
#if defined(POTAL_W4A4)
        if (!mul(req.rows - 1, req.lda / 2, prefix) || !add(prefix, potal_int4_row_bytes(req.k), bytes))
#else
        if (!mul(req.rows - 1, req.lda, prefix) || !add(prefix, req.k, bytes))
#endif
            return fail(potal_paired_status::invalid_argument, "stream_source", "A extent overflow", POTAL_OK);
#if defined(POTAL_W4A4)
        config.main = {req.a, bytes, req.lda / 2};
#else
        config.main = {req.a, bytes, req.lda};
#endif
        if (!staging.windows.empty())
#if defined(POTAL_W4A4)
            config.residual = {staging.a(0), staging.bytes(), staging.windows.front().lda / 2};
#else
            config.residual = {staging.a(0), staging.bytes(), staging.windows.front().lda};
#endif
        config.counter = req.stream_counter;
        const char * counters = std::getenv("POTAL_STREAM_COUNTERS");
        const bool diagnostic = counters && std::strcmp(counters, "1") == 0;
        const char * admission = std::getenv("POTAL_STREAM_ADMISSION_PROFILE");
        const bool profile_admission = config.early_b_only && admission && std::strcmp(admission, "1") == 0;
        const char * release_option = std::getenv("POTAL_STREAM_RELEASE_FAST");
        const bool release_fast = release_option && std::strcmp(release_option, "1") == 0;
        const char * write_option = std::getenv("POTAL_STREAM_WRITE_FAST");
        const bool write_fast = write_option && std::strcmp(write_option, "1") == 0;
        // Separate diagnostic only. Allocate before BEGIN; print after END.
        std::vector<double> admission_ms(profile_admission ? panels.size() : 0);
        cost_begin_clock();
        potal_status st = potal_paired_stream_begin(session, &config);
        cost_add(cost_begin, cost_start);
        if (st != POTAL_OK) return hw_fail("stream_begin", st, nullptr);
        report.issued = true;
        if (diagnostic) {
            st = potal_paired_stream_counters_begin(session);
            if (st != POTAL_OK) return hw_fail("stream_counters_begin", st, nullptr);
        }
        for (const auto & action : stream_actions) {
            const size_t id = action.index;
            current_op = no_index;
            if (action.kind == stream_action_kind::scale || action.kind == stream_action_kind::release)
                current_op = action.kind == stream_action_kind::scale ?
                    report.plan.scale_windows[id].program_op : report.plan.scale_windows[id].release_op;
            else if (action.kind == stream_action_kind::index || action.kind == stream_action_kind::loop ||
                     action.kind == stream_action_kind::readback)
                current_op = id;
            const uint64_t cost_before = cost_now();
            cost_kind bucket = cost_other;
            switch (action.kind) {
                case stream_action_kind::declare_panel: bucket = cost_declare; break;
                case stream_action_kind::prefetch_panel: bucket = cost_prefetch; break;
                case stream_action_kind::scale: bucket = cost_scale; break;
                case stream_action_kind::release: bucket = cost_release; break;
                case stream_action_kind::index: bucket = cost_index; break;
                case stream_action_kind::loop:
                    bucket = report.plan.ops[id].kind == potal_paired_op_kind::main_gemm ? cost_main : cost_residual;
                    break;
                case stream_action_kind::wait_pair: bucket = cost_wait; break;
                case stream_action_kind::retire_panel: bucket = cost_retire; break;
                case stream_action_kind::fence: bucket = cost_fence; break;
                case stream_action_kind::readback: bucket = cost_readback; break;
            }
            op_span window(*this,
                action.kind == stream_action_kind::scale    ? 45 :
                action.kind == stream_action_kind::release  ? 46 :
                action.kind == stream_action_kind::index    ? 47 :
                action.kind == stream_action_kind::loop     ? 48 :
                action.kind == stream_action_kind::readback ? 49 : 0, current_op,
                action.kind == stream_action_kind::scale   ? &report.counts.scale_writes :
                action.kind == stream_action_kind::release ? &report.counts.scale_releases : nullptr,
                action.kind == stream_action_kind::index ?
                    uint64_t(report.plan.ops[id].entry_end - report.plan.ops[id].entry_begin) : 1);
            switch (action.kind) {
                case stream_action_kind::declare_panel: {
                    const auto & r = report.plan.residencies[id];
                    const auto result = declare_panel(id, report.plan.ops[r.main_gemm_op]);
                    if (result != potal_paired_status::ok) return result;
                    break;
                }
                case stream_action_kind::prefetch_panel: {
                    const auto & r = report.plan.residencies[id];
                    const auto before = profile_admission ? exec_clock::now() : exec_clock::time_point{};
                    st = timeline_call(::potal::timeline::stage::acc_prefetch_issue, r.main_gemm_op,
                        uint64_t(report.tile.panels[r.panel].k_rows) * r.cols,
                        [&] { return potal_paired_stream_panel_prefetch(session, panels[id].reference); });
                    if (profile_admission)
                        admission_ms[id] = std::chrono::duration<double, std::milli>(exec_clock::now() - before).count();
                    if (st != POTAL_OK) return hw_fail("stream_b_prefetch", st, &report.plan.ops[r.main_gemm_op]);
                    panels[id].prefetched = true;
                    ++report.counts.prefetch_loads;
                    ++report.counts.prefetch_ldb_only;
#if defined(POTAL_W4A4)
                    report.counts.prefetch_bytes_declared += uint64_t(report.tile.panels[r.panel].k_rows) * potal_int4_row_bytes(r.cols);
#else
                    report.counts.prefetch_bytes_declared += uint64_t(report.tile.panels[r.panel].k_rows) * r.cols;
#endif
                    break;
                }
                case stream_action_kind::release:
                    if (release_fast) {
                        const auto & w = report.plan.scale_windows[id];
                        const size_t blocks = w.blocks, j_tiles = w.j_tiles;
                        const size_t dim = hw.dim;
                        const size_t pad_j = group_pad_j(report.plan.residencies[w.residency].j_group);
                        const size_t base = stream_scale_base[id];
                        const uint32_t generation = hw_generation[id];
                        // Only immutable caller metadata is cached. Every column
                        // still passes through its original checked C11 API.
                        if (req.stream == potal_paired_stream_mode::bounded) {
                            for (size_t b = 0; b < blocks; ++b) {
                                for (size_t j = 0; j < j_tiles; ++j) {
                                    const uint32_t slot = uint32_t(base + b * j_tiles + j);
                                    const size_t valid = dim - (j + 1 == j_tiles ? pad_j : 0);
                                    for (size_t c = 0; c < valid; ++c) {
                                        st = issue_scale_release(slot, generation, uint32_t(c));
                                        if (st != POTAL_OK) return hw_fail("stream_scale_release", st, nullptr);
                                        ++report.counts.scale_releases;
                                    }
                                }
                            }
                        } else {
                            const potal_h2_ref reference = panels[w.residency].reference;
                            for (size_t b = 0; b < blocks; ++b) {
                                for (size_t j = 0; j < j_tiles; ++j) {
                                    const uint32_t slot = uint32_t(base + b * j_tiles + j);
                                    const size_t valid = dim - (j + 1 == j_tiles ? pad_j : 0);
                                    for (size_t c = 0; c < valid; ++c) {
                                        st = issue_stream_release(reference, slot, generation, uint32_t(c));
                                        if (st != POTAL_OK) return hw_fail("stream_scale_release", st, nullptr);
                                        ++report.counts.scale_releases;
                                        ++report.counts.stream_local_releases;
                                    }
                                }
                            }
                        }
                        break;
                    }
                    [[fallthrough]];
                case stream_action_kind::scale: {
                    const auto & w = report.plan.scale_windows[id];
                    const auto & residency = report.plan.residencies[w.residency];
                    const auto & panel = report.tile.panels[residency.panel];
                    const size_t col_base = residency.j_group * report.tile.tile_J * hw.dim;
                    if (write_fast && action.kind == stream_action_kind::scale) {
                        const size_t blocks = w.blocks, j_tiles = w.j_tiles;
                        const size_t dim = hw.dim, pad_j = group_pad_j(residency.j_group);
                        const size_t base = stream_scale_base[id];
                        const uint32_t generation = hw_generation[id];
                        const size_t cstride = req.weight->cstride;
                        const uint32_t * const carriers = req.weight->carriers;
                        // Prepared carriers are immutable. Cache only caller
                        // addressing; retain every checked per-column Write.
                        for (size_t b = 0; b < blocks; ++b) {
                            const size_t block = w.residual ?
                                report.tile.fragments[panel.windows[w.window].fragment_begin + b].block_id :
                                panel.block_begin + b;
                            for (size_t j = 0; j < j_tiles; ++j) {
                                const uint32_t slot = uint32_t(base + b * j_tiles + j);
                                const size_t valid = dim - (j + 1 == j_tiles ? pad_j : 0);
                                const uint32_t * const row = carriers + block * cstride + col_base + j * dim;
                                for (size_t c = 0; c < valid; ++c) {
                                    st = issue_scale_write(slot, generation, uint32_t(c), row[c]);
                                    if (st != POTAL_OK) return hw_fail("stream_scale_write", st, nullptr);
                                    ++report.counts.scale_writes;
                                }
                            }
                        }
                        *req.generation = generation;
                        break;
                    }
                    for (size_t b = 0; b < w.blocks; ++b) {
                        const size_t block = w.residual ?
                            report.tile.fragments[panel.windows[w.window].fragment_begin + b].block_id :
                            panel.block_begin + b;
                        for (size_t j = 0; j < w.j_tiles; ++j) {
                            const size_t valid = hw.dim - (j + 1 == w.j_tiles ? group_pad_j(residency.j_group) : 0);
                            for (size_t c = 0; c < valid; ++c) {
                                const uint32_t slot = uint32_t(stream_scale_base[id] + b * w.j_tiles + j);
                                if (action.kind == stream_action_kind::scale) {
                                    const uint32_t carrier = req.weight->carriers[
                                        block * req.weight->cstride + col_base + j * hw.dim + c];
                                    st = issue_scale_write(slot, hw_generation[id], uint32_t(c), carrier);
                                    if (st == POTAL_OK) ++report.counts.scale_writes;
                                } else {
                                    st = req.stream == potal_paired_stream_mode::bounded ?
                                        issue_scale_release(slot, hw_generation[id], uint32_t(c)) :
                                        issue_stream_release(panels[w.residency].reference,
                                                                         slot, hw_generation[id], uint32_t(c));
                                    if (st == POTAL_OK) {
                                        ++report.counts.scale_releases;
                                        if (req.stream != potal_paired_stream_mode::bounded)
                                            ++report.counts.stream_local_releases;
                                    }
                                }
                                if (st != POTAL_OK) return hw_fail(
                                    action.kind == stream_action_kind::scale ? "stream_scale_write" : "stream_scale_release",
                                    st, nullptr);
                            }
                        }
                    }
                    if (action.kind == stream_action_kind::scale) *req.generation = hw_generation[id];
                    break;
                }
                case stream_action_kind::index: {
                    const auto result = index_program(report.plan.ops[id]);
                    if (result != potal_paired_status::ok) return result;
                    break;
                }
                case stream_action_kind::loop: {
                    const auto & op = report.plan.ops[id];
                    if (op.kind == potal_paired_op_kind::main_gemm && panels[op.residency].prefetched) {
                        st = potal_paired_stream_wait_pair(session, panels[op.residency].reference);
                        if (st != POTAL_OK) return hw_fail("stream_prefetch_wait", st, &op);
                        ++report.counts.stream_pair_waits;
                    }
                    const auto result = op.kind == potal_paired_op_kind::main_gemm ? main_gemm(op) : residual_gemm(op);
                    if (result != potal_paired_status::ok) return result;
                    ++report.counts.ops;
                    break;
                }
                case stream_action_kind::wait_pair:
                    st = potal_paired_stream_wait_pair(session, panels[id].reference);
                    if (st != POTAL_OK) return hw_fail("stream_wait_pair", st, nullptr);
                    ++report.counts.stream_pair_waits;
                    break;
                case stream_action_kind::retire_panel:
                    st = potal_paired_stream_panel_retire(session, panels[id].reference);
                    if (st != POTAL_OK) return hw_fail("stream_panel_retire", st, nullptr);
                    stream_panel_retired[id] = true;
                    break;
                case stream_action_kind::fence:
                    st = issue_fence();
                    if (st != POTAL_OK) return hw_fail("fence", st, nullptr);
                    ++report.counts.fences;
                    ++report.counts.drains;
                    break;
                case stream_action_kind::readback: {
                    const auto & op = report.plan.ops[id];
                    const auto & tile = report.tile;
                    potal_acc_readback r{};
                    r.acc_bank = uint32_t(op.acc_bank);
                    r.i_tiles = uint32_t(op.acc_bank == 0 ? tile.tile_I : tile.residual_row_tiles);
                    r.j_tiles = uint32_t(group_j_tiles(op.j_group));
                    r.pad_i = uint32_t(op.acc_bank == 0 ? tile.pad_I : tile.residual_pad_I);
                    r.pad_j = uint32_t(group_pad_j(op.j_group));
                    r.c = (op.acc_bank == 0 ? req.c_main : req.c_residual) + op.j_group * tile.tile_J * hw.dim;
                    r.ldc = op.acc_bank == 0 ? req.ldc_main : req.ldc_residual;
                    st = issue_readback(r, op.id);
                    if (st != POTAL_OK) return hw_fail("stream_readback", st, &op);
                    ++report.counts.readbacks;
                    report.counts.readback_tiles += uint64_t(r.i_tiles) * r.j_tiles;
                    break;
                }
            }
            window.done();
            cost_add(bucket, cost_before);
        }
        uint64_t events[POTAL_STREAM_COUNTER_FIELDS] = {};
        if (diagnostic) {
            st = potal_paired_stream_counters_end(session, events);
            if (st != POTAL_OK) return hw_fail("stream_counters_end", st, nullptr);
        }
        const uint64_t end_before = cost_now();
        current_op = no_index;
        st = timeline_call(::potal::timeline::stage::acc_fence, no_index, 0,
            [&] { return potal_paired_stream_end(session); });
        cost_add(cost_end, end_before);
        if (st == POTAL_OK) cost_end_clock();
        if (st == POTAL_OK) print_cost_profile();
        if (st == POTAL_OK) print_index_profile();
        if (st == POTAL_OK && profile_admission) {
            for (const auto & r : report.plan.residencies) {
                if (!panels[r.index].prefetched) continue;
                std::fprintf(stderr, "[POTAL_STREAM_ADMISSION] run=%" PRIu64 " stripe=%zu group=%zu panel=%zu "
                    "pair=%zu cpu_api_ms=%.9f includes_staging=1 hardware_waiting=0 primary_performance=0\n",
                    req.run_id, req.stripe_id, r.j_group, r.panel, r.pair, admission_ms[r.index]);
            }
        }
        if (st == POTAL_OK && diagnostic) {
            std::fprintf(stderr, "[POTAL_STREAM_COUNTERS] run=%" PRIu64 " stripe=%zu mode=%u "
                "load_sp_req_wait=%" PRIu64 " rdma_tlb_miss=%" PRIu64
                " rdma_tl_wait=%" PRIu64 " rs_full=%" PRIu64 " preload_hazard=%" PRIu64
                " sp_a_wait=%" PRIu64 " sp_d_wait=%" PRIu64 " target_cycle_events=%u software_only=%u additive=0\n",
                req.run_id, req.stripe_id, unsigned(req.stream), events[0], events[1], events[2], events[3],
                events[4], events[5], events[6],
                unsigned(req.stream_counter == nullptr), unsigned(req.stream_counter != nullptr));
        }
        return st == POTAL_OK ? potal_paired_status::ok : hw_fail("stream_end", st, nullptr);
    }

    // After a failure with commands issued: an answered failure is cleaned (drain and
    // release this call's scale entries) so the accelerator is known idle again; a
    // failed fence is never retried. Allocation-free: also the exception path.
    void settle(potal_status hw_st, bool fence_failed) noexcept {
        if (!report.issued) {
            return;
        }
        const bool managed = (req.next_k_prefetch && potal_paired_h2_query(session).active) ||
                             (streaming() && potal_paired_stream_query(session).active);
        if (!fence_failed && (hw_st != POTAL_ERR_NO_HARDWARE || managed)) {
            report.cleaned = potal_paired_session_cleanup(session) == POTAL_OK;
        }
        const potal_paired_session_status q = potal_paired_session_query(session);
        report.fatal = q.outstanding_loops != 0 || q.outstanding_readbacks != 0 || q.live_scale_slots != 0 ||
                       (q.failed != 0 && !report.cleaned);
        if (req.next_k_prefetch) {
            const auto managed = potal_paired_h2_query(session);
            report.fatal = report.fatal || managed.pending_b || managed.source_pending ||
                           managed.control_pending || managed.unknown_completion || managed.quarantined;
        }
        if (streaming()) {
            const auto state = potal_paired_stream_query(session);
            report.fatal = report.fatal || state.quarantined || state.control_pending;
        }
        if (!managed && hw_st == POTAL_ERR_NO_HARDWARE && q.outstanding_loops == 0 && q.outstanding_readbacks == 0 &&
            q.live_scale_slots == 0) {
            report.fatal = false; // nothing reached any hardware
        }
        if (report.fatal) {
            staging.abandon();
            (void) window_snapshot.release(); // outstanding diagnostic DMA must keep its destination alive
        }
    }

    potal_paired_status fail(potal_paired_status st, const char * stage, std::string detail, potal_status hw_st) {
        report.status    = st;
        report.stage     = stage;
        report.hw_status = hw_st;
        settle(hw_st, std::strcmp(stage, "fence") == 0); // before anything that may allocate
        report.detail = std::move(detail);
        if (report.issued && !report.cleaned && !report.fatal && hw_st != POTAL_ERR_NO_HARDWARE &&
            std::strcmp(stage, "fence") != 0) {
            report.detail += "; cleanup failed";
        }
        return st;
    }

    // An exception (out of memory while formatting a failure, ...) after commands may
    // have been issued: the same settlement as fail(), nothing allocated.
    potal_paired_status on_exception(potal_paired_status st, const char * stage) noexcept {
        report.status = st;
        report.stage  = stage;
        const potal_paired_session_status q = potal_paired_session_query(session);
        settle(POTAL_OK, q.failed != 0 && q.error_stage != nullptr && std::strcmp(q.error_stage, "fence") == 0);
        return st;
    }

    potal_paired_status hw_fail(const char * stage, potal_status hw_st, const potal_paired_op * op) {
        return fail(potal_paired_status::execution_failed, stage,
                    std::string("POTAL_") + potal_status_name(hw_st) + (op != nullptr ? " at " + potal_paired_op_text(*op) : ""),
                    hw_st);
    }

    uint32_t next_generation() {
        *req.generation = *req.generation % POTAL_GENERATION_MAX + 1; // 1..255
        report.last_generation = *req.generation;
        return *req.generation;
    }

    // Columns of J group g: tiles and the valid columns of its last tile.
    size_t group_j_tiles(size_t g) const {
        const potal_paired_tile_plan & t = report.tile;
        return g + 1 == t.j_groups ? t.j_tiles - (t.j_groups - 1) * t.tile_J : t.tile_J;
    }
    size_t group_pad_j(size_t g) const { return g + 1 == report.tile.j_groups ? report.tile.pad_J : 0; }

    // Strict issuer: the issuer is blocked until the accelerator drains (wait events, direct stamps).
    void hw_wait(::potal::timeline::event e) const {
        if (strict && tl_on)
            ::potal::timeline::record(::potal::timeline::stage::issuer_wait_hw, e, 0, uint32_t(req.run_id),
                ::potal::timeline::no_id, uint32_t(req.stripe_id), ::potal::timeline::no_id,
                ::potal::timeline::no_id, 0, 0);
    }

    potal_status fence_now(window_kind kind = window_kind::completion_fence) {
        const auto         t  = time_now();
        auto * record = window_begin(kind, current_op);
        hw_wait(::potal::timeline::event::wait_begin);
        const potal_status st = issue_fence();
        hw_wait(::potal::timeline::event::wait_end);
        window_end(record, st);
        report.counts.fence_s += seconds_since(t);
        if (st != POTAL_OK) {
            return st;
        }
        report.counts.fences++;
        report.counts.drains++;
        drained_upto = last_op;
        if (hwt.on) hw_after_fence(kind == window_kind::final_drain);
        return POTAL_OK;
    }

    // Explicit fence when a completion is required that no drain point covered yet.
    potal_status ensure_complete(size_t dep_op) { return dep_op < drained_upto ? POTAL_OK : fence_now(); }

    // Conservative fences: everything issued so far completes first.
    potal_status drain_all() { return req.conservative_fences && drained_upto < last_op ? fence_now() : POTAL_OK; }

    void prepare_scale_reuse() {
        if (!req.ktile_scale_reuse) return;
        scale_owner = compute_scale_owner(report.plan, report.tile);
    }

    potal_paired_status prepare_prefetch() {
        if (!req.next_k_prefetch) return potal_paired_status::ok;
        size_t prefix = 0, bytes = 0;
#if defined(POTAL_W4A4)
        if (!mul(req.k - 1, req.weight->ldb / 2, prefix) || !add(prefix, potal_int4_row_bytes(req.n), bytes)) {
#else
        if (!mul(req.k - 1, req.weight->ldb, prefix) || !add(prefix, req.n, bytes)) {
#endif
            return fail(potal_paired_status::invalid_argument, "h2_begin", "weight extent overflow", POTAL_OK);
        }
        panels.resize(report.plan.residencies.size());
        const potal_h2_weight weight{req.weight->b, req.k, req.n, req.weight->ldb, bytes};
        const potal_status st = potal_paired_h2_begin(session, &weight);
        if (st != POTAL_OK) return hw_fail("h2_begin", st, nullptr);
        if (req.early_k_prefetch) {
            const potal_status enabled = potal_paired_h2_early_enable(session, req.early_counter);
            if (enabled != POTAL_OK) return hw_fail("h2_early_capability", enabled, nullptr);
            const char * trace = std::getenv("POTAL_EARLY_TRACE");
            early_trace = trace && std::strcmp(trace, "1") == 0;
            residual_trace = trace && std::strcmp(trace, "2") == 0;
        }
        return potal_paired_status::ok;
    }

    potal_paired_status declare_panel(size_t residency, const potal_paired_op & op) {
        const auto & r = report.plan.residencies[residency];
        const auto & panel = report.tile.panels[r.panel];
        potal_h2_panel declaration{};
        declaration.residency_index = r.index;
        declaration.k_begin = panel.k_begin;
        declaration.j_begin = r.j_group * report.tile.tile_J * hw.dim;
        declaration.pair = uint32_t(r.pair);
        declaration.k_tiles = uint32_t(panel.k_tiles);
        declaration.j_tiles = uint32_t(r.j_tiles);
        declaration.pad_j = uint32_t(group_pad_j(r.j_group));
        declaration.main_i_tiles = uint32_t(report.tile.tile_I);
        declaration.main_pad_i = uint32_t(report.tile.pad_I);
        declaration.readers = uint32_t(r.consumers);
        const potal_status st = streaming() ?
            potal_paired_stream_panel_begin(session, &declaration, &panels[residency].reference) :
            potal_paired_h2_panel_begin(session, &declaration, 0, &panels[residency].reference);
        return st == POTAL_OK ? potal_paired_status::ok : hw_fail("h2_panel_begin", st, &op);
    }

    potal_paired_status prefetch_next(const potal_paired_op & op) {
        const size_t next = op.residency + 1;
        const auto & future = report.plan.residencies[next];
        const potal_status st = timeline_call(::potal::timeline::stage::acc_prefetch_issue, op.id,
            uint64_t(report.tile.panels[future.panel].k_rows) * future.cols,
            [&] { return potal_paired_h2_panel_prefetch(session, panels[next].reference); });
        report.issued = true;
        // Fresh session, exclusive prefetch ownership: cumulative attempts.
        const auto state = potal_paired_h2_query(session);
        report.counts.prefetch_mvins = state.attempted_b_mvins;
        report.counts.prefetch_ldb_only = state.attempted_ldb_only;
        if (st != POTAL_OK) return hw_fail("b_prefetch", st, &op);
        panels[next].prefetched = true;
        report.counts.prefetch_loads++;
        const auto & r = report.plan.residencies[next];
#if defined(POTAL_W4A4)
        report.counts.prefetch_bytes_declared += uint64_t(report.tile.panels[r.panel].k_rows) * potal_int4_row_bytes(r.cols);
#else
        report.counts.prefetch_bytes_declared += uint64_t(report.tile.panels[r.panel].k_rows) * r.cols;
#endif
        return potal_paired_status::ok;
    }

    potal_paired_status prepare_window_diag() {
        const char * enabled = std::getenv("POTAL_PAIRED_WINDOW_DIAG");
        window_diag = enabled != nullptr && std::strcmp(enabled, "1") == 0 && report.plan.residual_gemms != 0;
        if (!window_diag) {
            return potal_paired_status::ok;
        }
        const potal_paired_tile_plan & t = report.tile;
        size_t elements = 0, bytes = 0, rounded = 0;
        window_ldc = t.tile_J * hw.dim;
        if (!mul(t.residual_lane_rows, req.n, elements) || !mul(elements, sizeof(int32_t), bytes) ||
            !mul(t.residual_row_tiles * hw.dim, window_ldc, bytes) || !mul(bytes, sizeof(int32_t), bytes) ||
            !add(bytes, POTAL_HW_MAX_BYTES - 1, rounded)) {
            return fail(potal_paired_status::invalid_argument, "window_diag", "diagnostic buffer size overflow", POTAL_OK);
        }
        window_expected.assign(elements, 0);
        window_snapshot.reset(static_cast<int32_t *>(dma_alloc(bytes)));
        if (!window_snapshot) {
            return fail(potal_paired_status::allocation_failure, "window_diag", "diagnostic buffer allocation failed", POTAL_OK);
        }
        return potal_paired_status::ok;
    }

    potal_paired_status diagnose_window(const potal_paired_op & op) {
        // Keep these commands out of performance counts and leave the plan's drain bookkeeping unchanged.
        potal_status st = issue_fence();
        if (st != POTAL_OK) {
            return hw_fail("fence", st, &op);
        }
        ++window_fences;
        potal_acc_readback r = {};
        r.acc_bank = 1;
        r.i_tiles  = (uint32_t) op.i_tiles;
        r.j_tiles  = (uint32_t) op.j_tiles;
        r.pad_i    = (uint32_t) op.pad_i;
        r.pad_j    = (uint32_t) op.pad_j;
        r.c        = window_snapshot.get();
        r.ldc      = window_ldc;
        st = issue_readback(r, op.id);
        if (st != POTAL_OK) {
            return hw_fail("window_diag_readback", st, &op);
        }
        ++window_readbacks;
        window_readback_tiles += (size_t) r.i_tiles * r.j_tiles;
        st = issue_fence();
        if (st != POTAL_OK) {
            return hw_fail("fence", st, &op);
        }
        ++window_fences;

        namespace mxintref = ggml::npu::quants::mxint;
        const residual::decoded_packet & d = *req.residual;
        const potal_paired_k_panel & pan = report.tile.panels[op.panel];
        const potal_paired_index_window & win = pan.windows[op.window];
        const size_t col_begin = op.j_group * report.tile.tile_J * hw.dim;
        const size_t cols = op.j_tiles * hw.dim - op.pad_j;
        // Never use staged A or Index entries here: either mapping may be the source of the mismatch.
        for (size_t f = win.fragment_begin; f < win.fragment_end; ++f) {
            const potal_paired_fragment & fr = report.tile.fragments[f];
            const residual::run & run = d.runs[fr.run];
            for (size_t row = 0; row < d.rows.size(); ++row) {
                const int8_t * digits = d.digits.data() + row * d.k_compact + fr.compact_begin;
                for (size_t c = 0; c < cols; ++c) {
                    const size_t col = col_begin + c;
                    int32_t partial = 0;
                    for (size_t x = 0; x < fr.count; ++x) {
                        const size_t k = (size_t) run.block_id * hw.block_k + run.local_k[fr.local_begin + x];
#if defined(POTAL_W4A4)
                        partial += (int32_t) digits[x] * potal_int4_get(
                            reinterpret_cast<const uint8_t *>(req.weight->b) + k * (req.weight->ldb / 2), col);
#else
                        partial += (int32_t) digits[x] * req.weight->b[k * req.weight->ldb + col];
#endif
                    }
                    const uint32_t carrier = req.weight->carriers[(size_t) run.block_id * req.weight->cstride + col];
                    const int32_t value = mxintref::apply_validated(partial, carrier);
                    int32_t & acc = window_expected[row * req.n + col];
                    acc = op.first && f == win.fragment_begin ? value : mxintref::accumulate(acc, value);
                }
            }
        }
        size_t bad = 0;
        size_t mismatch_row[4], mismatch_col[4];
        for (size_t row = 0; row < d.rows.size(); ++row) {
            for (size_t c = 0; c < cols; ++c) {
                if (r.c[row * r.ldc + c] != window_expected[row * req.n + col_begin + c]) {
                    if (bad < 4) {
                        mismatch_row[bad] = row;
                        mismatch_col[bad] = c;
                    }
                    ++bad;
                }
            }
        }
        std::fprintf(stderr,
                     "[POTAL_WINDOW_DIAG] j_group=%zu panel=%zu window=%zu pair=%zu active_rows=%zu pad_k=%zu "
                     "fragment_begin=%zu fragment_end=%zu prefix_bad=%zu prefix_total=%zu "
                     "i_tiles=%zu j_tiles=%zu k_tiles=%zu pad_i=%zu pad_j=%zu col_begin=%zu "
                     "fragments_per_window=%zu passes_per_block=1 index_entries=%zu "
                     "run_id=%" PRIu64 " stripe_id=%zu row_begin=%zu "
                     "diag_fences=%zu diag_readbacks=%zu diag_readback_tiles=%zu\n",
                     op.j_group, op.panel, op.window, op.pair, win.active_rows, op.pad_k,
                     win.fragment_begin, win.fragment_end, bad, d.rows.size() * cols,
                     op.i_tiles, op.j_tiles, op.k_tiles, op.pad_i, op.pad_j, col_begin,
                     report.tile.fragments_per_window, hw.index_entries,
                     req.run_id, req.stripe_id, req.row_begin,
                     window_fences, window_readbacks, window_readback_tiles);
        std::fflush(stderr);
        for (size_t i = 0; i < std::min<size_t>(bad, 4); ++i) {
            const size_t row = mismatch_row[i], c = mismatch_col[i];
            std::fprintf(stderr,
                         "[POTAL_WINDOW_MISMATCH] j_group=%zu panel=%zu window=%zu lane_row=%zu "
                         "source_row=%zu col=%zu got=%" PRId32 " expected=%" PRId32 " lane=%u\n",
                         op.j_group, op.panel, op.window, row, (size_t) d.rows[row].source_row, col_begin + c,
                         r.c[row * r.ldc + c], window_expected[row * req.n + col_begin + c],
                         (unsigned) d.rows[row].lane);
            std::fflush(stderr);
        }
        const potal_paired_op * index = nullptr;
        for (const potal_paired_dep & dep : op.deps) {
            if (report.plan.ops[dep.op].kind == potal_paired_op_kind::index_program) {
                index = &report.plan.ops[dep.op];
                break;
            }
        }
        for (size_t f = win.fragment_begin; f < std::min(win.fragment_end, win.fragment_begin + 4); ++f) {
            const potal_paired_fragment & fr = report.tile.fragments[f];
            const residual::run & run = d.runs[fr.run];
            const size_t slot = (f - win.fragment_begin) * hw.dim;
            const size_t sample_k = std::min<size_t>(fr.count, hw.index_entries == 16 ? 16 : 8);
            std::fprintf(stderr,
                         "[POTAL_WINDOW_INPUT] j_group=%zu panel=%zu window=%zu pair=%zu fragment=%zu "
                         "block=%u slot_begin=%zu count=%u original_k=",
                         op.j_group, op.panel, op.window, op.pair, f, (unsigned) run.block_id, slot, (unsigned) fr.count);
            for (size_t x = 0; x < sample_k; ++x) {
                std::fprintf(stderr, "%s%zu", x == 0 ? "" : ",",
                             (size_t) run.block_id * hw.block_k + run.local_k[fr.local_begin + x]);
            }
            std::fprintf(stderr, " resident_k=");
            if (index != nullptr) {
                for (size_t x = 0; x < sample_k; ++x) {
                    std::fprintf(stderr, "%s%zu", x == 0 ? "" : ",",
                                 report.plan.index_entries[index->entry_begin + slot + x].resident_k);
                }
            }
            std::fprintf(stderr, " carriers_col_begin=%zu carriers=", col_begin);
            for (size_t c = 0; c < std::min<size_t>(cols, 4); ++c) {
                std::fprintf(stderr, "%s0x%08" PRIx32, c == 0 ? "" : ",",
                             req.weight->carriers[(size_t) run.block_id * req.weight->cstride + col_begin + c]);
            }
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        return potal_paired_status::ok;
    }

    // The window calls' descriptor, when this window can use them: the empty and
    // out-of-range shapes keep the per-column loops.
    bool scale_columns(const potal_paired_scale_window & w, size_t pad_j, uint32_t generation,
                       potal_paired_scale_columns & columns) const {
        if (!window_scale || w.blocks == 0 || w.blocks > POTAL_SCALE_ENTRIES || w.j_tiles == 0 ||
            w.j_tiles > POTAL_SCALE_ENTRIES || w.slot_base >= POTAL_SCALE_ENTRIES || pad_j >= hw.dim) {
            return false;
        }
        columns = { uint32_t(w.slot_base), uint32_t(w.blocks), uint32_t(w.j_tiles), uint32_t(hw.dim - pad_j), generation };
        return true;
    }

    potal_paired_status scale_program(const potal_paired_op & op) {
        const potal_paired_scale_window & w   = report.plan.scale_windows[op.scale_window];
        const potal_paired_k_panel &      pan = report.tile.panels[op.panel];
        const uint32_t                    gen = next_generation();
        hw_generation[w.index]                = gen;
        if (req.ktile_scale_reuse && scale_owner[w.index] != w.index) {
            // The immutable plan proves identical original K/J/weight identity,
            // and the owning Main allocation remains live through this window.
            hw_generation[w.index] = hw_generation[scale_owner[w.index]];
            report.counts.scale_reused_windows++;
            report.counts.scale_reused_columns += w.blocks * (w.j_tiles * hw.dim - group_pad_j(op.j_group));
            return potal_paired_status::ok;
        }
        const size_t col_base = op.j_group * report.tile.tile_J * hw.dim;
        const size_t pad_j    = group_pad_j(op.j_group);
        const auto   t        = time_now();
        potal_paired_scale_columns columns;
        if (scale_columns(w, pad_j, gen, columns)) {
            const uint32_t * block_carriers[POTAL_SCALE_ENTRIES];
            for (size_t b = 0; b < w.blocks; ++b) {
                const size_t block = w.residual ? report.tile.fragments[pan.windows[op.window].fragment_begin + b].block_id
                                                : pan.block_begin + b;
                block_carriers[b] = req.weight->carriers + block * req.weight->cstride + col_base;
            }
            uint64_t written = 0;
            const potal_status st = potal_paired_scale_write_columns(session, &columns, block_carriers, &written);
            report.issued = true;
            report.counts.scale_writes += written;
            const double elapsed = seconds_since(t);
            report.counts.scale_s += elapsed;
            if (profile) scale_write_s += elapsed;
            return st == POTAL_OK ? potal_paired_status::ok : hw_fail("scale_write", st, &op);
        }
        for (size_t b = 0; b < w.blocks; ++b) {
            // Main: scale block of the panel; Residual: the fragment's original block.
            const size_t block = w.residual ? report.tile.fragments[pan.windows[op.window].fragment_begin + b].block_id
                                            : pan.block_begin + b;
            for (size_t j = 0; j < w.j_tiles; ++j) {
                const size_t valid = hw.dim - (j + 1 == w.j_tiles ? pad_j : 0);
                for (size_t c = 0; c < valid; ++c) {
                    const uint32_t carrier = req.weight->carriers[block * req.weight->cstride + col_base + j * hw.dim + c];
                    const potal_status st  = issue_scale_write((uint32_t) (w.slot_base + b * w.j_tiles + j),
                                                                      gen, (uint32_t) c, carrier);
                    report.issued = true;
                    if (st != POTAL_OK) {
                        const double elapsed = seconds_since(t);
                        report.counts.scale_s += elapsed;
                        if (profile) scale_write_s += elapsed;
                        return hw_fail("scale_write", st, &op);
                    }
                    report.counts.scale_writes++;
                }
            }
        }
        const double elapsed = seconds_since(t);
        report.counts.scale_s += elapsed;
        if (profile) scale_write_s += elapsed;
        return potal_paired_status::ok;
    }

    potal_paired_status scale_release(const potal_paired_op & op) {
        if (req.ktile_scale_reuse && scale_owner[op.scale_window] != op.scale_window) {
            // An alias owns no allocation to release. Preserve the exact global
            // drain boundary, including stores and the other pair's readers.
            const potal_status st = fence_now(window_kind::alias_fence);
            return st == POTAL_OK ? potal_paired_status::ok : hw_fail("fence", st, &op);
        }
        const potal_status ds = drain_all();
        if (ds != POTAL_OK) {
            return hw_fail("fence", ds, &op);
        }
        const potal_paired_scale_window & w     = report.plan.scale_windows[op.scale_window];
        const size_t                      pad_j = group_pad_j(op.j_group);
        const auto                        t     = time_now();
        potal_paired_scale_columns columns;
        if (scale_columns(w, pad_j, hw_generation[w.index], columns)) {
            // The window's first release is accepted only after every older command drained.
            hw_wait(::potal::timeline::event::wait_begin);
            potal_status st = issue_scale_release(columns.slot_base, columns.generation, 0);
            hw_wait(::potal::timeline::event::wait_end);
            if (st == POTAL_OK) {
                report.counts.scale_releases++;
                uint64_t released = 0;
                st = potal_paired_scale_release_columns(session, &columns, 1, &released);
                report.counts.scale_releases += released;
            }
            const double elapsed = seconds_since(t);
            report.counts.scale_s += elapsed;
            if (profile) scale_release_s += elapsed;
            if (st != POTAL_OK) {
                return hw_fail("scale_release", st, &op);
            }
            report.counts.drains++;
            drained_upto = last_op;
            return potal_paired_status::ok;
        }
        for (size_t b = 0; b < w.blocks; ++b) {
            for (size_t j = 0; j < w.j_tiles; ++j) {
                const size_t valid = hw.dim - (j + 1 == w.j_tiles ? pad_j : 0);
                for (size_t c = 0; c < valid; ++c) {
                    // The window's first release is accepted only after every older command drained.
                    const bool first = b == 0 && j == 0 && c == 0;
                    if (first) hw_wait(::potal::timeline::event::wait_begin);
                    const potal_status st = issue_scale_release((uint32_t) (w.slot_base + b * w.j_tiles + j),
                                                                       hw_generation[w.index], (uint32_t) c);
                    if (first) hw_wait(::potal::timeline::event::wait_end);
                    if (st != POTAL_OK) {
                        const double elapsed = seconds_since(t);
                        report.counts.scale_s += elapsed;
                        if (profile) scale_release_s += elapsed;
                        return hw_fail("scale_release", st, &op);
                    }
                    report.counts.scale_releases++;
                }
            }
        }
        const double elapsed = seconds_since(t);
        report.counts.scale_s += elapsed;
        if (profile) scale_release_s += elapsed;
        // The hardware accepted the releases only after every older command drained.
        report.counts.drains++;
        drained_upto = last_op;
        return potal_paired_status::ok;
    }

    potal_paired_status issue_loop(const potal_paired_loop_ws & l, const char * stage, const potal_paired_op & op) {
        const bool sample = index_profile.complete && op.id == index_profile.residual_op;
        if (streaming()) {
            const uint32_t ordinal = op.kind == potal_paired_op_kind::main_gemm ? 0 : uint32_t(op.window + 1);
            const uint64_t t3 = sample ? index_profile_cycles() : 0;
            const potal_status st = timeline_call(op.kind == potal_paired_op_kind::main_gemm ?
                ::potal::timeline::stage::acc_main_issue : ::potal::timeline::stage::acc_residual_issue, op.id, 1,
                [&] { return potal_paired_stream_loop_issue(session, panels[op.residency].reference, ordinal, &l); });
            const uint64_t t4 = sample ? index_profile_cycles() : 0;
            if (sample) { index_profile.t3 = t3; index_profile.t4 = t4; index_profile.issue_sampled = true; }
            if (st != POTAL_OK) return hw_fail(stage, st, &op);
            if (op.kind == potal_paired_op_kind::residual_gemm) ++report.counts.residual_loop_ws;
            return potal_paired_status::ok;
        }
        const bool combined = req.next_k_prefetch &&
            (req.early_k_prefetch ? op.kind == potal_paired_op_kind::main_gemm :
             op.kind == potal_paired_op_kind::residual_gemm &&
             op.id == report.plan.residencies[op.residency].last_residual_op) &&
            op.panel + 1 < report.tile.k_panels;
        if (combined) {
            const auto & current = report.plan.residencies[op.residency];
            const size_t next = current.index + 1;
            const auto & successor = report.plan.residencies[next];
            if (successor.j_group != current.j_group || successor.panel != current.panel + 1 ||
                successor.pair == current.pair || panels[next].reference.owner ||
                (next >= potal_paired_pairs && !panels[next - potal_paired_pairs].retired)) {
                return fail(potal_paired_status::invalid_execution_plan, "b_prefetch",
                            "successor pair is not retired for the next K panel", POTAL_OK);
            }
            const auto prepared = declare_panel(next, op);
            if (prepared != potal_paired_status::ok) return prepared;
        }
        const bool trace_residual = residual_trace && req.early_k_prefetch &&
                                    op.kind == potal_paired_op_kind::residual_gemm;
        const bool trace_main = req.early_k_prefetch &&
            ((early_trace && op.kind == potal_paired_op_kind::main_gemm) || trace_residual);
        if (trace_residual) {
            // Separate diagnostic pass: isolate this Residual without changing
            // primary timing or Main-to-prefetch issue order.
            const potal_status drained = issue_fence();
            if (drained != POTAL_OK) return hw_fail("h2_residual_trace_fence", drained, &op);
            report.counts.fences++;
            report.counts.drains++;
        }
        if (trace_main) {
            const potal_status trace = potal_paired_h2_early_trace_begin(session);
            if (trace != POTAL_OK) return hw_fail("h2_early_trace_begin", trace, &op);
        }
        const auto         t  = time_now();
        const uint32_t reader = op.kind == potal_paired_op_kind::main_gemm ? 0 : uint32_t(op.window + 1);
        const uint64_t t3 = sample ? index_profile_cycles() : 0;
        auto * record = op.kind == potal_paired_op_kind::residual_gemm ?
            window_begin(window_kind::residual_issue, op.id) : nullptr;
        const potal_status st = timeline_call(op.kind == potal_paired_op_kind::main_gemm ?
            ::potal::timeline::stage::acc_main_issue : ::potal::timeline::stage::acc_residual_issue, op.id, 1,
            [&] { return req.next_k_prefetch ?
            potal_paired_h2_loop_issue(session, panels[op.residency].reference, reader, &l) :
            potal_paired_loop_ws_issue(session, &l); });
        window_end(record, st);
        const uint64_t t4 = sample ? index_profile_cycles() : 0;
        if (sample) { index_profile.t3 = t3; index_profile.t4 = t4; index_profile.issue_sampled = true; }
        report.issued = true;
        if (st != POTAL_OK && req.next_k_prefetch) return hw_fail(stage, st, &op);
        potal_paired_status prefetched = potal_paired_status::ok;
        if (st == POTAL_OK) {
            if (op.kind == potal_paired_op_kind::residual_gemm) report.counts.residual_loop_ws++;
            // CLOCK_MONOTONIC's RISC-V VDSO uses CPU fences, which Rocket
            // stalls on RoCC busy. Keep all clock reads outside this pair.
            if (combined) prefetched = prefetch_next(op);
            if (combined && req.early_k_prefetch && prefetched == potal_paired_status::ok) {
                const potal_status drained = issue_fence();
                if (drained != POTAL_OK) return hw_fail("h2_early_fence", drained, &op);
                report.counts.fences++;
                report.counts.drains++;
                // Publish the future B without replacing any existing manifest
                // drain boundary. Keep drained_upto unchanged deliberately.
            }
            if (trace_main && !combined) {
                // Diagnostic-only final-panel snapshot. Primary timing never
                // enables this extra Fence or any trace command.
                const potal_status drained = issue_fence();
                if (drained != POTAL_OK) return hw_fail("h2_trace_fence", drained, &op);
                report.counts.fences++;
                report.counts.drains++;
            }
        }
        if (prefetched != potal_paired_status::ok && report.fatal) return prefetched;
        const double elapsed = seconds_since(t);
        report.counts.issue_s += elapsed;
        if (combined && req.early_k_prefetch) report.counts.main_prefetch_issue_s += elapsed;
        else if (combined) report.counts.residual_prefetch_issue_s += elapsed;
        else if (profile) (op.kind == potal_paired_op_kind::main_gemm ? main_issue_s : residual_issue_s) += elapsed;
        if (trace_main && prefetched == potal_paired_status::ok) {
            uint64_t values[POTAL_LDB_ONLY_TRACE_FIELDS];
            const potal_status trace = potal_paired_h2_early_trace_end(session, values);
            if (trace != POTAL_OK) return hw_fail("h2_early_trace_end", trace, &op);
            const uint32_t current_pair = uint32_t(op.pair);
            std::fprintf(stderr,
                "[%s] run_id=%" PRIu64 " stripe=%zu panel=%zu current_pair=%u "
                "generation=%" PRIu64 " flags=%" PRIu64 " start_clock=%" PRIu64
                " end_clock=%" PRIu64 " current_mac_first=%" PRIu64 " current_mac_last=%" PRIu64
                " mac_active_cycles=%" PRIu64 " window=%zu\n",
                trace_residual ? "POTAL_EARLY_RESIDUAL" : "POTAL_EARLY_MAIN",
                req.run_id, req.stripe_id, op.panel, current_pair,
                panels[op.residency].reference.generation, values[0], values[22], values[23],
                values[current_pair ? 9 : 7], values[current_pair ? 10 : 8],
                values[current_pair ? 14 : 13], op.window);
            if (!combined) return st == POTAL_OK ? prefetched : hw_fail(stage, st, &op);
            const auto & next = panels[op.residency + 1].reference;
            const uint32_t target = next.pair;
            std::fprintf(stderr,
                "[POTAL_EARLY_TRACE] run_id=%" PRIu64 " stripe=%zu panel=%zu current_pair=%u "
                "next_pair=%u generation=%" PRIu64 " flags=%" PRIu64 " start_clock=%" PRIu64
                " end_clock=%" PRIu64 " scheduler_admission=%" PRIu64 " current_mac_first=%" PRIu64
                " current_mac_last=%" PRIu64 " next_b_first=%" PRIu64 " next_b_last=%" PRIu64
                " cross_pair_cycles=%" PRIu64 " fence_request=%" PRIu64 " fence_accept=%" PRIu64
                " next_dma_request_first=%" PRIu64 " next_dma_request_last=%" PRIu64 "\n",
                req.run_id, req.stripe_id, op.panel, current_pair, target, next.generation, values[0],
                values[22], values[23], values[2], values[current_pair ? 9 : 7],
                values[current_pair ? 10 : 8], values[target ? 5 : 3], values[target ? 6 : 4],
                values[current_pair ? 16 : 15], values[18], values[19],
                values[target ? 26 : 24], values[target ? 27 : 25]);
        }
        return st == POTAL_OK ? prefetched : hw_fail(stage, st, &op);
    }

    potal_paired_status main_gemm(const potal_paired_op & op) {
        POTAL_ISSUER_SCOPE(POTAL_ISSUER_MAIN_OP);
        const potal_paired_tile_plan & t   = report.tile;
        const potal_paired_k_panel &   pan = t.panels[op.panel];
        if (op.first && pending_readback[0] != potal_paired_no_index) {
            const potal_status st = ensure_complete(pending_readback[0]); // ACC0 of the previous epoch read back
            if (st != POTAL_OK) {
                return hw_fail("fence", st, &op);
            }
        }
        potal_paired_loop_ws l   = strict ? loops[op.id] : potal_paired_loop_ws{};
        if (!strict) {
#if defined(POTAL_W4A4)
            l.loop.a                 = req.a + pan.k_begin / 2;
            l.loop.b                 = req.weight->b + (pan.k_begin * req.weight->ldb + op.j_group * t.tile_J * hw.dim) / 2;
#else
            l.loop.a                 = req.a + pan.k_begin;
            l.loop.b                 = req.weight->b + pan.k_begin * req.weight->ldb + op.j_group * t.tile_J * hw.dim;
#endif
            l.loop.c                 = nullptr;
            l.loop.lda               = req.lda;
            l.loop.ldb               = req.weight->ldb;
            l.loop.ldc               = 0;
            l.loop.i_tiles           = (uint32_t) op.i_tiles;
            l.loop.j_tiles           = (uint32_t) op.j_tiles;
            l.loop.k_tiles           = (uint32_t) op.k_tiles;
            l.loop.pad_i             = (uint32_t) op.pad_i;
            l.loop.pad_j             = (uint32_t) op.pad_j;
            l.loop.pad_k             = (uint32_t) op.pad_k;
            l.loop.passes_per_block  = t.passes_per_block;
            l.loop.flags             = op.first ? 0 : POTAL_GEMM_ACCUMULATE;
            l.path                   = POTAL_PAIRED_MAIN;
            l.pair                   = (uint32_t) op.pair;
            l.a_offset_tiles         = 0;
            l.resident_b             = 0;
            l.indexed                = 0;
        }
        l.loop.scale_base        = (uint32_t) (streaming() ? stream_scale_base[op.scale_window] :
                                              report.plan.scale_windows[op.scale_window].slot_base);
        l.loop.scale_generation  = hw_generation[op.scale_window];
        const potal_paired_status st = issue_loop(l, "main_loop_ws", op);
        if (st == potal_paired_status::ok) {
            report.counts.main_loop_ws++;
            if ((req.next_k_prefetch || streaming()) && panels[op.residency].prefetched)
                report.counts.resident_main_loop_ws++;
        }
        return st;
    }

    potal_paired_status index_program(const potal_paired_op & op) {
        const bool sample = index_profile.op == op.id;
        const uint64_t t0 = sample ? index_profile_cycles() : 0;
        const uint64_t writes_before = sample ? report.counts.index_writes : 0;
        potal_index_config cfg;
        cfg.pair          = (uint32_t) op.index_buffer;
        cfg.b_sp_base     = (uint32_t) op.index_b_base;
        cfg.j_tiles       = (uint32_t) op.index_j_tiles;
        cfg.source_k_rows = (uint32_t) op.index_source_k_rows;
        cfg.active_rows   = (uint32_t) op.index_active_rows;
        if (index_queue) {
            potal_index_queue_result result{};
            const uint64_t commands = potal_paired_session_query(session).commands;
            const potal_status st = timeline_call(::potal::timeline::stage::acc_queue_install, op.id, cfg.active_rows,
                [&] { return potal_index_queue_install(session, &cfg, queue_entries.data() + op.entry_begin,
                                                       op.entry_end - op.entry_begin, &result); }, &result.reply.status);
            report.counts.queue_allocations += result.allocations;
            report.issued = report.issued || potal_paired_session_query(session).commands != commands;
            return st == POTAL_OK ? potal_paired_status::ok : hw_fail("index_queue", st, &op);
        }
        const auto   t    = time_now();
        if (!tl_detail && !window_profile && index_profile.op == no_index &&
            !window_diag && !streaming() && !req.next_k_prefetch) {
            uint64_t written = 0;
            const potal_status st = timeline_call(::potal::timeline::stage::acc_index_scalar, op.id, cfg.active_rows,
                [&] { return potal_paired_index_window_issue(session, &cfg, queue_entries.data() + op.entry_begin,
                                                            op.entry_end - op.entry_begin, &written); });
            report.issued = true;
            report.counts.index_writes += written;
            // CONFIG opens the transaction only after its successful reply. The
            // failed-call query preserves the scalar failure stage and counters.
            const bool configured = st == POTAL_OK ||
                potal_paired_session_query(session).index_transaction_open != 0;
            if (configured) ++report.counts.index_configs;
            const double elapsed = seconds_since(t);
            report.counts.issue_s += elapsed;
            if (profile) index_s += elapsed;
            return st == POTAL_OK ? potal_paired_status::ok :
                hw_fail(configured ? "index_write" : "index_config", st, &op);
        }
        auto * config_record = window_begin(window_kind::index_config, op.id);
        potal_status st   = timeline_call(::potal::timeline::stage::acc_index_scalar, op.id, cfg.active_rows,
            [&] { return potal_paired_index_config(session, &cfg); });
        window_end(config_record, st);
        report.issued     = true;
        if (st != POTAL_OK) {
            const double elapsed = streaming() ? 0 : seconds_since(t);
            report.counts.issue_s += elapsed;
            if (profile) index_s += elapsed;
            return hw_fail("index_config", st, &op);
        }
        const uint64_t t1 = sample ? index_profile_cycles() : 0;
        report.counts.index_configs++;
        auto * write_record = window_begin(window_kind::index_write, op.id, 0);
        for (size_t e = op.entry_begin; e < op.entry_end; ++e) {
            const potal_paired_index_entry & en = report.plan.index_entries[e];
            potal_index_write                w  = { (uint32_t) en.slot, (uint32_t) en.resident_k };
            st = tl_detail ? timeline_call(::potal::timeline::stage::acc_index_scalar, op.id, 1,
                                 [&] { return potal_paired_index_write(session, &w); }) :
                             potal_paired_index_write(session, &w);
            if (write_record) ++write_record->calls;
            if (st != POTAL_OK) {
                window_end(write_record, st);
                const double elapsed = streaming() ? 0 : seconds_since(t);
                report.counts.issue_s += elapsed;
                if (profile) index_s += elapsed;
                return hw_fail("index_write", st, &op);
            }
            report.counts.index_writes++;
        }
        window_end(write_record, st);
        const uint64_t t2 = sample ? index_profile_cycles() : 0;
        if (sample) {
            index_profile.t0 = t0;
            index_profile.t1 = t1;
            index_profile.t2 = t2;
            index_profile.writes = report.counts.index_writes - writes_before;
            index_profile.complete = true;
        }
        const double elapsed = streaming() ? 0 : seconds_since(t);
        report.counts.issue_s += elapsed;
        if (profile) index_s += elapsed;
        return potal_paired_status::ok;
    }

    potal_paired_status residual_gemm(const potal_paired_op & op) {
        POTAL_ISSUER_SCOPE(POTAL_ISSUER_RESIDUAL_OP);
        if (op.first && pending_readback[1] != potal_paired_no_index) {
            const potal_status st = ensure_complete(pending_readback[1]);
            if (st != POTAL_OK) {
                return hw_fail("fence", st, &op);
            }
        }
        const potal_status ds = drain_all(); // conservative: the resident B and every older command complete
        if (ds != POTAL_OK) {
            return hw_fail("fence", ds, &op);
        }
        auto * descriptor_record = window_begin(window_kind::descriptor, op.id, 0);
        const size_t wi = staging.op_windows[op.id];
        potal_paired_loop_ws l   = strict ? loops[op.id] : potal_paired_loop_ws{};
        if (!strict) {
            l.loop.a                 = staging.a(wi);
            l.loop.b                 = nullptr;
            l.loop.c                 = nullptr;
            l.loop.lda               = staging.windows[wi].lda;
            l.loop.ldb               = 0;
            l.loop.ldc               = 0;
            l.loop.i_tiles           = (uint32_t) op.i_tiles;
            l.loop.j_tiles           = (uint32_t) op.j_tiles;
            l.loop.k_tiles           = (uint32_t) op.k_tiles;
            l.loop.pad_i             = (uint32_t) op.pad_i;
            l.loop.pad_j             = (uint32_t) op.pad_j;
            l.loop.pad_k             = (uint32_t) op.pad_k;
            l.loop.passes_per_block  = 1; // one carrier per fragment
            l.loop.flags             = op.first ? 0 : POTAL_GEMM_ACCUMULATE;
            l.path                   = POTAL_PAIRED_RESIDUAL;
            l.pair                   = (uint32_t) op.pair;
            l.a_offset_tiles         = (uint32_t) op.a_offset_tiles;
            l.resident_b             = 1;
            l.indexed                = 1;
        }
        l.loop.scale_base        = (uint32_t) (streaming() ? stream_scale_base[op.scale_window] :
                                              report.plan.scale_windows[op.scale_window].slot_base);
        l.loop.scale_generation  = hw_generation[op.scale_window];
        if (!streaming() && req.ktile_scale_reuse && scale_owner[op.scale_window] != op.scale_window) {
            const auto & main = report.plan.scale_windows[scale_owner[op.scale_window]];
            const auto & panel = report.tile.panels[op.panel];
            const auto & window = panel.windows[op.window];
            const size_t first = report.tile.fragments[window.fragment_begin].block_id;
            l.loop.scale_base = (uint32_t) (main.slot_base + (first - panel.block_begin) * main.j_tiles);
        }
        window_end(descriptor_record, POTAL_OK);
        const potal_paired_status st = issue_loop(l, "residual_loop_ws", op);
        if (st == potal_paired_status::ok) {
            if (window_diag) {
                return diagnose_window(op);
            }
        }
        return st;
    }

    potal_paired_status acc_complete(const potal_paired_op & op) {
        const potal_status ds = drain_all(); // conservative: the epoch's last contribution complete
        if (ds != POTAL_OK) {
            return hw_fail("fence", ds, &op);
        }
        const potal_paired_tile_plan & t = report.tile;
        potal_acc_readback r;
        r.acc_bank = (uint32_t) op.acc_bank;
        r.i_tiles  = (uint32_t) (op.acc_bank == 0 ? t.tile_I : t.residual_row_tiles);
        r.j_tiles  = (uint32_t) group_j_tiles(op.j_group);
        r.pad_i    = (uint32_t) (op.acc_bank == 0 ? t.pad_I : t.residual_pad_I);
        r.pad_j    = (uint32_t) group_pad_j(op.j_group);
        const size_t col = op.j_group * t.tile_J * hw.dim;
        r.c   = (op.acc_bank == 0 ? req.c_main : req.c_residual) + col;
        r.ldc = op.acc_bank == 0 ? req.ldc_main : req.ldc_residual;
        const auto         tm = time_now();
        const potal_status st = issue_readback(r, op.id);
        const double elapsed = seconds_since(tm);
        report.counts.issue_s += elapsed;
        if (profile) readback_s += elapsed;
        report.issued = true;
        if (st != POTAL_OK) {
            return hw_fail("acc_readback", st, &op);
        }
        report.counts.readbacks++;
        report.counts.readback_tiles += (uint64_t) r.i_tiles * r.j_tiles;
        pending_readback[op.acc_bank] = op.id;
        return potal_paired_status::ok;
    }

    potal_paired_status run() {
        const potal_paired_execution_plan & plan = report.plan;
        cost_begin_clock();
        hw_generation.assign(plan.scale_windows.size(), 0);
        for (const potal_paired_op & op : plan.ops) {
            current_op = op.id;
            const uint64_t deps_before = cost_now();
            if (req.next_k_prefetch && op.kind == potal_paired_op_kind::scale_program &&
                !plan.scale_windows[op.scale_window].residual) {
                if (!panels[op.residency].reference.owner) {
                    const auto declared = declare_panel(op.residency, op);
                    if (declared != potal_paired_status::ok) return declared;
                } else {
                    const auto ready = potal_paired_h2_panel_get(session, panels[op.residency].reference);
                    if (ready != POTAL_OK) return hw_fail("b_publication", ready, &op);
                }
            }
            // Completion the plan requires before this op (retire, residual A reuse): a
            // drain point already passed, or an explicit fence.
            if (op.kind != potal_paired_op_kind::scale_release) { // the release is held by the hardware itself
                for (const potal_paired_dep & d : op.deps) {
                    if (d.complete) {
                        const potal_status st = ensure_complete(d.op);
                        if (st != POTAL_OK) {
                            return hw_fail("fence", st, &op);
                        }
                    }
                }
            }
            cost_add(cost_deps, deps_before);
            const uint64_t cost_before = cost_now();
            cost_kind bucket = cost_other;
            switch (op.kind) {
                case potal_paired_op_kind::scale_program: bucket = cost_scale; break;
                case potal_paired_op_kind::scale_release: bucket = cost_release; break;
                case potal_paired_op_kind::main_gemm: bucket = cost_main; break;
                case potal_paired_op_kind::index_program: bucket = cost_index; break;
                case potal_paired_op_kind::residual_gemm: bucket = cost_residual; break;
                case potal_paired_op_kind::acc_complete: bucket = cost_readback; break;
                default: break;
            }
            potal_paired_status st = potal_paired_status::ok;
            op_span window(*this,
                op.kind == potal_paired_op_kind::scale_program ? 45 :
                op.kind == potal_paired_op_kind::scale_release ? 46 :
                op.kind == potal_paired_op_kind::index_program ? 47 :
                op.kind == potal_paired_op_kind::main_gemm || op.kind == potal_paired_op_kind::residual_gemm ? 48 :
                op.kind == potal_paired_op_kind::acc_complete ? 49 : 0, op.id,
                op.kind == potal_paired_op_kind::scale_program ? &report.counts.scale_writes :
                op.kind == potal_paired_op_kind::scale_release ? &report.counts.scale_releases : nullptr,
                op.kind == potal_paired_op_kind::index_program ? uint64_t(op.entry_end - op.entry_begin) : 1);
            switch (op.kind) {
                case potal_paired_op_kind::scale_program:   st = scale_program(op); break;
                case potal_paired_op_kind::scale_release:   st = scale_release(op); break;
                case potal_paired_op_kind::main_gemm:       st = main_gemm(op); break;
                case potal_paired_op_kind::index_program:   st = index_program(op); break;
                case potal_paired_op_kind::residual_gemm:   st = residual_gemm(op); break;
                case potal_paired_op_kind::acc_complete:    st = acc_complete(op); break;
                case potal_paired_op_kind::load_main_a:     // the Main LOOP_WS loads it
                case potal_paired_op_kind::load_weight:     // the Main LOOP_WS loads it
                case potal_paired_op_kind::load_residual_a: // the Indexed LOOP_WS loads it
                case potal_paired_op_kind::pair_retire:     // its completion deps were ensured above
                    break;
            }
            if (st == potal_paired_status::ok) window.done();
            window.finish(); // END before the post-op retire bookkeeping
            cost_add(bucket, cost_before);
            if (st != potal_paired_status::ok) {
                return st;
            }
            if (req.next_k_prefetch && op.kind == potal_paired_op_kind::scale_release &&
                !plan.scale_windows[op.scale_window].residual) {
                const auto retired = potal_paired_h2_panel_retire(session, panels[op.residency].reference);
                if (retired != POTAL_OK) return hw_fail("h2_retire", retired, &op);
                panels[op.residency].retired = true;
            }
            if (req.next_k_prefetch && op.kind == potal_paired_op_kind::pair_retire &&
                !panels[op.residency].retired) {
                return fail(potal_paired_status::invalid_execution_plan, "h2_retire",
                            "logical retirement has no matching physical retirement receipt", POTAL_OK);
            }
            report.counts.ops++;
            last_op = op.id + 1;
        }
        // Every readback DMA must have landed before the CPU reads c_main / c_residual.
        const uint64_t fence_before = cost_now();
        current_op = no_index;
        const potal_status st = fence_now(window_kind::final_drain);
        cost_add(cost_fence, fence_before);
        if (st != POTAL_OK) {
            return hw_fail("fence", st, nullptr);
        }
        if (req.next_k_prefetch) {
            const auto state = potal_paired_h2_query(session);
            if (state.pending_b || state.source_pending || state.control_pending || state.quarantined ||
                state.panel[0].declared || state.panel[1].declared) {
                return hw_fail("h2_complete", POTAL_ERR_BUSY, nullptr);
            }
        }
        cost_end_clock();
        print_cost_profile();
        print_index_profile();
        print_window_profile();
        return potal_paired_status::ok;
    }
};

bool aligned_to(const void * p, size_t to) {
    return p != nullptr && reinterpret_cast<uintptr_t>(p) % to == 0;
}

} // namespace

potal_paired_status potal_paired_plan_stripe(const potal_tile_plan & main, size_t rows, size_t n, size_t k,
                                             const residual::decoded_packet * residual, potal_paired_tile_plan & tile,
                                             potal_paired_execution_plan & plan, std::string * why,
                                             const potal_paired_geometry & hw) {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Root planning_root(planning_profile::Phase::route, rows, n, k);
#endif
    potal_paired_status st;
    {
        ::potal::timeline::scoped_span span(::potal::timeline::active(), ::potal::timeline::stage::plan_tile, 0, 0,
                                            ::potal::timeline::no_id, ::potal::timeline::no_id);
        st = potal_make_tile_plan(main, rows, n, k, residual, tile, why, hw);
    }
    if (st != potal_paired_status::ok) {
        return st;
    }
    ::potal::timeline::scoped_span span(::potal::timeline::active(), ::potal::timeline::stage::plan_exec, 0, 0,
                                        ::potal::timeline::no_id, ::potal::timeline::no_id);
    return potal_make_execution_plan(tile, tile.residual ? residual : nullptr, plan, why, hw);
}

potal_paired_status potal_paired_select_jk(
    const potal_tile_plan & producer, size_t rows, size_t n, size_t k,
    const residual::decoded_packet * residual, bool reuse,
    potal_tile_plan & selected_main, potal_paired_tile_plan & tile,
    potal_paired_execution_plan & execution, std::string * why,
    potal_paired_jk_report * report, const potal_paired_geometry & hw) try {
    if (why) { why->clear(); }
    const auto refuse = [&](potal_paired_status s, const char * text) {
        explain(why, text);
        return s;
    };
    const auto invalid = [&](const char * text) {
        return refuse(potal_paired_status::invalid_argument, text);
    };
    const auto physical = potal_paired_hw_geometry();
    const size_t D = hw.dim, BK = hw.block_k;
    if (D != physical.dim || BK != residual::rmd::kBlockSize || !D || !BK || BK % D ||
        hw.bank_num != physical.bank_num || hw.bank_rows > physical.bank_rows ||
        hw.acc_rows > physical.acc_rows || hw.index_entries > physical.index_entries ||
        hw.scale_entries > physical.scale_entries || hw.work_ids > physical.work_ids ||
        !hw.bank_rows || hw.acc_rows < 2 || !hw.scale_entries || !hw.work_ids ||
        (reuse && (D != 32 || BK != 32))) {
        return invalid("selector: unsupported physical geometry or mode");
    }
    const size_t ppb = BK / D;
    if (!rows || !n || !k || k % BK || k > UINT32_MAX || ppb > UINT32_MAX ||
        producer.passes_per_block != ppb) {
        return invalid("selector: invalid shape, K narrowing or passes_per_block");
    }
    const size_t I = tiles_of(rows, D), T = tiles_of(n, D), U = k / D;
    if (I > producer.tile_I || producer.tile_I > loop_ws_field_max || !I) {
        return invalid("selector: producer does not cover stripe I");
    }
    // Checked arithmetic is also used for costs: no wrapped/saturated ranking.
    bool arithmetic_ok = true;
    const auto product = [&](size_t a, size_t b) {
        size_t v = 0;
        if (!mul(a, b, v)) { arithmetic_ok = false; }
        return v;
    };
    const auto sum = [&](size_t a, size_t b) {
        size_t v = 0;
        if (!add(a, b, v)) { arithmetic_ok = false; }
        return v;
    };
    const size_t padded_rows = product(I, D), padded_n = product(T, D);
    product(product(padded_rows, padded_n), sizeof(int32_t));
    product(padded_rows, k);
    product(k, padded_n);
    if (!arithmetic_ok) { return invalid("selector: padded extent overflow"); }

    std::vector<potal_paired_fragment> fragments;
    size_t skipped = 0, L = 0;
    if (residual) {
        if ((residual->rows.empty() || residual->runs.empty()) &&
            (!residual->rows.empty() || !residual->runs.empty() || residual->k_compact ||
             !residual->digits.empty())) {
            return invalid("selector: noncanonical empty residual");
        }
        if (!residual->rows.empty() && residual->digits.empty()) {
            return invalid("selector: nonempty residual requires digits");
        }
        const auto status = potal_paired_fragments(*residual, rows, k, hw, fragments, why, &skipped);
        if (status != potal_paired_status::ok) { return status; }
        L = residual->rows.size();
        if (L && fragments.empty()) { return invalid("selector: no surviving residual fragments"); }
    }
    const size_t R = tiles_of(L, D), F = fragments.size();
    const size_t E = std::min(hw.index_entries / D, F);
    const size_t AR = product(product(R, E), D);
    product(product(product(R, D), padded_n), sizeof(int32_t));
    product(L, product(F, D));
    if (!arithmetic_ok) { return invalid("selector: residual extent overflow"); }

    // The minimum pair witnesses capacity failure, in the documented order.
    if (I > (hw.acc_rows / 2) / D || I > hw.work_ids) {
        return refuse(potal_paired_status::main_acc_capacity, "selector: Main ACC capacity");
    }
    if (R > loop_ws_field_max || R > (hw.acc_rows / 2) / D || R > hw.work_ids) {
        return refuse(potal_paired_status::residual_acc_capacity, "selector: Residual ACC capacity");
    }
    if (F && !E) { return refuse(potal_paired_status::index_window_capacity, "selector: Index capacity"); }
    if (ppb > hw.bank_rows / D) {
        return refuse(potal_paired_status::weight_bank_capacity, "selector: B capacity");
    }
    if (AR > hw.bank_rows || ppb > (hw.bank_rows - AR) / (I * D)) {
        return refuse(potal_paired_status::activation_bank_capacity, "selector: A capacity");
    }
    if (E >= hw.scale_entries) {
        return refuse(potal_paired_status::scale_window_capacity, "selector: Scale capacity");
    }
    potal_paired_jk_report local;
    const size_t lattice_J = std::min(T, loop_ws_field_max);
    const size_t lattice_K = floor_to(std::min(U, loop_ws_field_max), ppb);
    local.considered = product(lattice_J, lattice_K / ppb);
    size_t Jmax = std::min({lattice_J, (hw.acc_rows / 2) / D / I, hw.work_ids / I,
                           (size_t(POTAL_HW_ACC_ROWS) / 2) / D / I,
                           size_t(POTAL_WORK_IDS_PER_LOOP) / I});
    if (R) { Jmax = std::min({Jmax, (hw.acc_rows / 2) / D / R, hw.work_ids / R}); }
    const auto kmax = [&](size_t J) {
        if (E * J >= hw.scale_entries) { return size_t(0); }
        return floor_to(std::min({lattice_K, hw.bank_rows / (J * D),
            (hw.bank_rows - AR) / (I * D), ppb * ((hw.scale_entries - E * J) / J),
            (size_t(POTAL_HW_BANK_NUM) * POTAL_HW_BANK_ROWS / 2) / (D * (I + J)),
            ppb * (size_t(scale_window_slots) / J)}), ppb);
    };
    struct candidate {
        size_t J = 0, K = 0;
        potal_paired_jk_cost cost;
    } best, second;
    const auto key = [](const candidate & a, const candidate & b) {
        for (size_t i = 0; i < 6; ++i) {
            if (a.cost.rank[i] != b.cost.rank[i]) { return i; }
        }
        return a.J != b.J ? size_t(6) : size_t(7);
    };
    const auto better = [&](const candidate & a, const candidate & b) {
        if (!b.J) { return true; }
        const size_t i = key(a, b);
        return i < 6 ? a.cost.rank[i] < b.cost.rank[i] : i == 6 ? a.J > b.J : a.K > b.K;
    };
    // One scalar summary per K. No per-candidate packet, Index or op vectors.
    for (size_t K = ppb, end = kmax(1); K <= end; K += ppb) {
        size_t W = 0, A = 0, staging = 0, Wa = 0, Fa = 0;
        for (size_t f = 0; f < F;) {
            const size_t panel = fragments[f].block_id / (K / ppb);
            size_t panel_end = f;
            while (panel_end < F && fragments[panel_end].block_id / (K / ppb) == panel) { ++panel_end; }
            while (f < panel_end) {
                const size_t end_f = std::min(f + E, panel_end), count = end_f - f;
                ++W;
                A = sum(A, sum(product(count - 1, D), fragments[end_f - 1].count));
                const size_t width = product(count, D);
#if defined(POTAL_W4A4)
                staging = sum(staging, product(L, product(tiles_of(potal_int4_row_bytes(width), POTAL_HW_MAX_BYTES), POTAL_HW_MAX_BYTES)));
#else
                staging = sum(staging, product(L, product(tiles_of(width, POTAL_HW_MAX_BYTES), POTAL_HW_MAX_BYTES)));
#endif
                bool alias = reuse;
                for (size_t x = f; x < end_f; ++x) {
                    alias = alias && fragments[x].block_id == fragments[f].block_id + x - f;
                }
                // Consecutive fragments within this panel imply owner containment.
                if (alias) { ++Wa; Fa = sum(Fa, count); }
                f = end_f;
            }
        }
        const size_t P = tiles_of(U, K);
        for (size_t J = 1; J <= Jmax && K <= kmax(J); ++J) {
            candidate c;
            c.J = J; c.K = K;
            auto & cost = c.cost;
            const size_t G = tiles_of(T, J);
            cost.main_loops = product(G, P);
            cost.residual_loops = product(G, W);
            cost.index_writes = product(G, A);
            cost.scalar_writes = product(n, sum(k / BK, F - Fa));
            cost.scalar_releases = cost.scalar_writes;
            cost.alias_windows = product(G, Wa);
            cost.staging_bytes = staging;
            const size_t loops = sum(cost.main_loops, cost.residual_loops);
            cost.fence_markers = sum(sum(loops, product(G, 1 + (L != 0))), 1);
            cost.rank[0] = loops;
            cost.rank[1] = cost.scalar_writes;
            cost.rank[2] = cost.index_writes;
            cost.rank[3] = staging;
            cost.rank[4] = cost.main_loops;
            cost.rank[5] = cost.fence_markers;
            // Preflight vector counts/bytes and the builder's unchecked counters.
            const size_t ops = sum(sum(product(6, cost.main_loops), product(5, cost.residual_loops)),
                                   product(G, 1 + (L != 0)));
            product(ops, sizeof(potal_paired_op));
            product(product(ops, 8), sizeof(potal_paired_dep));
            product(cost.index_writes, sizeof(potal_paired_index_entry));
            product(loops, sizeof(potal_paired_scale_window));
            product(cost.main_loops, sizeof(potal_paired_residency));
            product(sum(product(I, product(T, P)), product(R, product(T, W))), D);
            product(product(G, rows), k);
            product(product(G, L), A);
            if (!arithmetic_ok) { return invalid("selector: count or byte overflow"); }
            ++local.feasible;
            if (better(c, best)) { second = best; best = c; }
            else if (better(c, second)) { second = c; }
        }
    }
    if (!arithmetic_ok) { return invalid("selector: lattice overflow"); }
    if (!best.J) { return invalid("selector: compiled limits admit no J/K pair"); }
    local.selected = best.cost;
    local.runner_up = second.cost;
    local.runner_up_J = second.J; local.runner_up_K = second.K;
    local.deciding_key = second.J ? key(best, second) : 8;
    potal_tile_plan main;
    const auto frozen = potal_frozen_plan(rows, n, k, I, best.J, best.K, ppb, &main);
    if (frozen != POTAL_OK) {
        explain(why, std::string("selector frozen winner: ") + potal_status_name(frozen));
        return potal_paired_status::invalid_execution_plan;
    }
    potal_paired_tile_plan built;
    potal_paired_execution_plan planned;
    const auto status = potal_paired_plan_stripe(main, rows, n, k, residual, built, planned, why, hw);
    if (status != potal_paired_status::ok) { return status; }
    size_t scalar_writes = 0, aliases = 0, staged_bytes = 0;
    for (const auto & w : planned.scale_windows) {
        const auto & residency = planned.residencies[w.residency];
        bool alias = reuse && w.residual;
        if (alias) {
            const auto & panel = built.panels[residency.panel];
            const auto & window = panel.windows[w.window];
            const size_t first = built.fragments[window.fragment_begin].block_id;
            const auto & owner = planned.scale_windows[planned.ops[residency.main_gemm_op].scale_window];
            alias = owner.residency == w.residency && owner.j_tiles == w.j_tiles &&
                owner.program_op < w.program_op && owner.release_op > w.release_op &&
                first >= panel.block_begin && first - panel.block_begin + w.blocks <= owner.blocks &&
                product(first - panel.block_begin + w.blocks, w.j_tiles) <= POTAL_HW_SCALE_ENTRIES;
            for (size_t f = window.fragment_begin; f < window.fragment_end; ++f) {
                alias = alias && built.fragments[f].block_id == first + f - window.fragment_begin;
            }
        }
        if (alias) { ++aliases; }
        else { scalar_writes = sum(scalar_writes, product(w.blocks, residency.cols)); }
    }
    for (const auto & panel : built.panels) {
        for (const auto & w : panel.windows) {
            staged_bytes = sum(staged_bytes,
#if defined(POTAL_W4A4)
                product(L, product(tiles_of(potal_int4_row_bytes(product(w.k_tiles, D)), POTAL_HW_MAX_BYTES), POTAL_HW_MAX_BYTES)));
#else
                product(L, product(tiles_of(product(w.k_tiles, D), POTAL_HW_MAX_BYTES), POTAL_HW_MAX_BYTES)));
#endif
        }
    }
    if (built.tile_K != best.K || built.tile_K_main != best.K || built.tile_J != best.J ||
        planned.main_gemms != best.cost.main_loops || planned.residual_gemms != best.cost.residual_loops ||
        planned.index_writes != best.cost.index_writes ||
        !arithmetic_ok || scalar_writes != best.cost.scalar_writes || aliases != best.cost.alias_windows ||
        staged_bytes != best.cost.staging_bytes ||
        planned.scale_releases + planned.acc_completes + 1 != best.cost.fence_markers) {
        return refuse(potal_paired_status::invalid_execution_plan, "selector: winner estimate/build mismatch");
    }
    selected_main = main;
    tile = std::move(built);
    execution = std::move(planned);
    if (report) { *report = local; }
    return potal_paired_status::ok;
} catch (const std::bad_alloc &) {
    explain(why, "selector: out of memory");
    return potal_paired_status::allocation_failure;
}

bool potal_paired_capacity_refusal(potal_paired_status s) {
    switch (s) {
        case potal_paired_status::main_acc_capacity:
        case potal_paired_status::index_window_capacity:
        case potal_paired_status::residual_acc_capacity:
        case potal_paired_status::weight_bank_capacity:
        case potal_paired_status::activation_bank_capacity:
        case potal_paired_status::scale_window_capacity: return true;
        default: return false;
    }
}

potal_paired_status run_paired_on_owner(const potal_paired_request & req, uint32_t * generation, bool on_owner_cpu,
                                        potal_paired_report & report) {
    if (!on_owner_cpu) {
        report        = potal_paired_report{};
        report.status = potal_paired_status::execution_failed;
        report.stage  = "affinity";
        report.detail = "paired stripe off the accelerator owner's CPU";
        report.fatal  = true;
        return report.status;
    }
    potal_paired_request r = req;
    r.generation           = generation;
    return potal_paired_run_session(r, nullptr, report);
}

potal_paired_status potal_paired_run_session(const potal_paired_request & req, const potal_paired_sink * sink,
                                             potal_paired_report & report) {
    report                       = potal_paired_report{};
    potal_paired_session * s     = nullptr;
#ifdef GGML_POTAL_PROTOCOL
    const potal_status open = production_session_open(sink, &s);
#else
    const potal_status open = potal_paired_session_open(sink, &s);
#endif
    if (open != POTAL_OK) {
        report.status    = potal_paired_status::execution_failed;
        report.stage     = "session_open";
        report.hw_status = open;
        report.detail    = std::string("potal_paired_session_open POTAL_") + potal_status_name(open);
        return report.status;
    }
    const potal_paired_status st = potal_paired_matmul_auto(req, s, report);
    // Not fatal: drained (or cleaned), the accelerator is free. Fatal: close keeps it
    // owned when work may be outstanding; the owner treats the accelerator as unknown.
    const bool managed = req.next_k_prefetch && potal_paired_h2_query(s).active;
#ifdef GGML_POTAL_PROTOCOL
    const potal_status closed = production_session_close(&s, managed);
#else
    const potal_status closed = managed ?
        potal_paired_h2_close(&s) : potal_paired_session_close(s);
#endif
    if (managed && s != nullptr) report.fatal = true;
    if (st == potal_paired_status::ok && closed != POTAL_OK) {
        report.status = potal_paired_status::execution_failed;
        report.stage = "h2_close";
        report.hw_status = closed;
        report.detail = "checked H2 session close refused";
        return report.status;
    }
    return st;
}

potal_paired_status potal_paired_matmul_auto(const potal_paired_request & req, potal_paired_session * session,
                                             potal_paired_report & report) {
    POTAL_ISSUER_SCOPE(POTAL_ISSUER_REQUEST);
#if defined(POTAL_PLANNING_DIAGNOSTICS)
    planning_profile::Root planning_root(planning_profile::Phase::executor, req.rows, req.n, req.k);
#endif
    report = potal_paired_report{};
    const potal_paired_geometry hw = req.hw != nullptr ? *req.hw : potal_paired_hw_geometry();
    executor                    ex(req, session, report, hw); // outlives the try: the staging is settled on any exit
    const uint32_t tl_run = uint32_t(req.run_id), tl_stripe = uint32_t(req.stripe_id);
    ::potal::timeline::scoped_span setup_span(ex.tl_on, ::potal::timeline::stage::exec_setup, tl_run,
                                              ::potal::timeline::no_id, tl_stripe, ::potal::timeline::no_id);
    const char * graph_cpu = std::getenv("POTAL_GRAPH_CPU");
    ex.cost_profile = graph_cpu && std::strcmp(graph_cpu, "1") == 0;
    const char * profile = std::getenv("POTAL_PAIRED_PROFILE");
    ex.profile = profile != nullptr && std::strcmp(profile, "1") == 0;
    const char * timing = std::getenv("POTAL_PAIRED_TIMING");
    ex.measure = !ex.streaming() && !(timing && std::strcmp(timing, "0") == 0);
    const char * queue = std::getenv("GGML_POTAL_INDEX_QUEUE");
#if defined(POTAL_W4A4)
    if (queue && std::strcmp(queue, "ON") == 0) {
        return ex.fail(potal_paired_status::invalid_argument, "index_queue",
                       "W4A4 requires scalar Index commands", POTAL_ERR_UNSUPPORTED);
    }
#else
    ex.index_queue = queue && std::strcmp(queue, "ON") == 0;
#endif
    ex.strict = req.prepared != nullptr;
    ex.window_scale = req.window_scale_issue && window_scale_issue_enabled() && !ex.tl_detail && !ex.streaming() &&
                      hw.dim == POTAL_HW_DIM;
    const char * window_option = std::getenv("POTAL_INDEX_WINDOW_PROFILE");
    ex.window_profile = window_option && std::strcmp(window_option, "1") == 0;
    if (ex.window_profile) {
        ex.measure = false;
        if (!req.ktile_scale_reuse || ex.streaming() || req.next_k_prefetch || req.early_k_prefetch)
            return ex.fail(potal_paired_status::invalid_argument, "index_window_profile",
                           "requires K-tile nonstream nonprefetch", POTAL_ERR_UNSUPPORTED);
        for (const char * name : {"POTAL_PAIRED_PROFILE", "POTAL_GRAPH_CPU", "POTAL_INDEX_PROFILE",
                                 "POTAL_SCALE_CPU", "POTAL_RAW_TRACE", "POTAL_EARLY_TRACE",
                                 "POTAL_PAIRED_WINDOW_DIAG", "POTAL_RESIDUAL_TRACE"}) {
            if (std::getenv(name))
                return ex.fail(potal_paired_status::invalid_argument, "index_window_profile",
                               "incompatible profiling or tracing option", POTAL_ERR_UNSUPPORTED);
        }
    }
    if (ex.profile) ex.plan_start = exec_clock::now();
    try {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_profile::Scope planning_request(planning_profile::Site::executor_request, planning_profile::Component::validation);
#endif
        const prepared_weight * w = req.weight;
        // A packet with neither rows nor runs is no residual; an inconsistent one is the planner's refusal.
        const bool has_residual =
            req.residual != nullptr && !(req.residual->rows.empty() && req.residual->runs.empty());

        // 0. Request: pointers, alignment, the weight's geometry, the generation counter.
        if (session == nullptr || req.main_plan == nullptr || w == nullptr || req.a == nullptr || req.c_main == nullptr ||
            req.generation == nullptr || req.rows == 0 || req.n == 0 || req.k == 0 || hw.dim == 0) {
            return ex.fail(potal_paired_status::invalid_argument, "request", "missing operand, plan, session or generation", POTAL_OK);
        }
        if (w->b == nullptr || w->carriers == nullptr || w->scale == nullptr || w->n != req.n || w->k != req.k ||
            w->ldb < req.n || w->cstride < req.n) {
            return ex.fail(potal_paired_status::invalid_argument, "request", "prepared weight does not match n / k", POTAL_OK);
        }
#if defined(POTAL_W4A4)
        if (req.lda < req.k || (req.lda & 1) || (w->ldb & 1) ||
            !aligned_to(req.a, POTAL_HW_MAX_BYTES) || !aligned_to(w->b, POTAL_HW_MAX_BYTES) || req.ldc_main < req.n ||
#else
        if (req.lda < req.k || !aligned_to(req.a, hw.dim) || !aligned_to(w->b, hw.dim) || req.ldc_main < req.n ||
#endif
            !aligned_to(req.c_main, hw.dim * sizeof(int32_t))) {
            return ex.fail(potal_paired_status::invalid_argument, "request", "A / B / C alignment or stride", POTAL_OK);
#if defined(POTAL_W4A4)
        }
        size_t a_prefix = 0, b_prefix = 0, a_bytes = 0, b_bytes = 0;
        if (!mul(req.rows - 1, req.lda / 2, a_prefix) ||
            !add(a_prefix, potal_int4_row_bytes(req.k), a_bytes) ||
            !mul(req.k - 1, w->ldb / 2, b_prefix) ||
            !add(b_prefix, potal_int4_row_bytes(req.n), b_bytes) ||
            a_bytes > UINT64_C(0x100000000) || b_bytes > UINT64_C(0x100000000) ||
            a_bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(req.a) ||
            b_bytes > UINTPTR_MAX - reinterpret_cast<uintptr_t>(w->b)) {
            return ex.fail(potal_paired_status::invalid_argument, "request", "packed A / B extent overflow", POTAL_OK);
#endif
        }
        if (has_residual) {
            if (req.residual->digits.empty() || req.c_residual == nullptr || req.ldc_residual < req.n ||
                !aligned_to(req.c_residual, hw.dim * sizeof(int32_t))) {
                return ex.fail(potal_paired_status::invalid_argument, "request",
                               "residual digits or residual C missing / misaligned", POTAL_OK);
            }
        }
        if (*req.generation > POTAL_GENERATION_MAX) {
            return ex.fail(potal_paired_status::invalid_argument, "request", "generation counter beyond 8 bits", POTAL_OK);
        }
        if (req.ktile_scale_reuse && (POTAL_HW_DIM != 32 || hw.dim != 32 || hw.block_k != 32 ||
                                     req.main_plan->passes_per_block != 1)) {
            return ex.fail(potal_paired_status::invalid_argument, "ktile",
                           "K-tile Scale reuse requires physical DIM32 and K32", POTAL_ERR_UNSUPPORTED);
        }
        if (req.next_k_prefetch && !req.ktile_scale_reuse) {
            return ex.fail(potal_paired_status::invalid_argument, "prefetch",
                           "Next-K prefetch requires K-tile Scale reuse", POTAL_ERR_UNSUPPORTED);
        }
        if (req.early_k_prefetch && !req.next_k_prefetch) {
            return ex.fail(potal_paired_status::invalid_argument, "early_prefetch",
                           "Early LdB prefetch requires checked next-K prefetch", POTAL_ERR_UNSUPPORTED);
        }
        if (ex.streaming() &&
            ((req.stream != potal_paired_stream_mode::bounded && req.stream != potal_paired_stream_mode::continuous &&
              req.stream != potal_paired_stream_mode::continuous_early) ||
             !req.ktile_scale_reuse || req.next_k_prefetch || req.early_k_prefetch || req.conservative_fences)) {
            return ex.fail(potal_paired_status::invalid_argument, "stream",
                           "stream requires DIM32 K-tile without legacy prefetch or conservative fences", POTAL_ERR_UNSUPPORTED);
        }
        if (ex.streaming() && (ex.profile || std::getenv("POTAL_RAW_TRACE") ||
                              std::getenv("POTAL_EARLY_TRACE") || std::getenv("POTAL_PAIRED_WINDOW_DIAG"))) {
            return ex.fail(potal_paired_status::invalid_argument, "stream",
                           "stream hot region excludes legacy timers and serialized diagnostics", POTAL_ERR_UNSUPPORTED);
        }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_request.finish();
#endif
        // 1. Plans: Main-derived I/J, the common K, the ordered validated ops; or the caller's
        //    plan, validated again and checked against this request.
        std::string         why;
        potal_paired_status st = potal_paired_status::ok;
        if (req.prepared != nullptr) {
            // Strict issuer: the producer validated, planned and staged this request
            // (potal_paired_prepare). Only ownership moves here; the Queue budget is session state.
            potal_paired_prepared & p = *req.prepared;
            if (!p.ready || ex.streaming() || req.plan != nullptr ||
                p.main_a != req.a || p.main_lda != req.lda || p.weight != req.weight ||
                p.loops.size() != p.plan.ops.size()) {
                return ex.fail(potal_paired_status::invalid_argument, "prepared",
                               "prepared job not ready, incompatible mode, plan or descriptor operands", POTAL_OK);
            }
            p.ready      = false;
            report.plan  = std::move(p.plan);
            report.tile  = std::move(p.tile);
            ex.staging   = std::move(p.staging);
            ex.scale_owner = std::move(p.scale_owner);
            ex.loops = std::move(p.loops);
            ex.queue_entries = std::move(p.queue_entries);
            if (report.tile.rows != req.rows || report.tile.n != req.n || report.tile.k != req.k ||
                report.tile.residual != has_residual ||
                (req.ktile_scale_reuse && ex.scale_owner.size() != report.plan.scale_windows.size())) {
                return ex.fail(potal_paired_status::invalid_argument, "prepared",
                               "the prepared job describes another request", POTAL_OK);
            }
            if (ex.queue_entries.size() != report.plan.index_entries.size()) {
                return ex.fail(potal_paired_status::invalid_argument, "prepared",
                               "prepared Index entries differ from the plan", POTAL_OK);
            }
            if (ex.index_queue) {
                const uint32_t remaining = potal_index_queue_remaining();
                if (!remaining || p.index_windows > remaining)
                    return ex.fail(potal_paired_status::execution_failed, "index_queue_preflight",
                                   "request exceeds admitted process Queue budget", POTAL_ERR_CAPACITY);
            }
        } else {
        if (req.plan != nullptr) {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
            planning_profile::Scope planning_match(planning_profile::Site::supplied_match, planning_profile::Component::validation);
#endif
            const potal_paired_tile_plan & t       = req.plan->tile;
            const size_t                   i_tiles = (req.rows + hw.dim - 1) / hw.dim;
            if (t.rows != req.rows || t.n != req.n || t.k != req.k || t.tile_J != req.main_plan->tile_J ||
                t.tile_K_main != req.main_plan->tile_K || t.tile_I != std::min(req.main_plan->tile_I, i_tiles) ||
                t.residual != has_residual) {
                return ex.fail(potal_paired_status::invalid_argument, "plan", "the given plan describes another request", POTAL_OK);
            }
#if defined(POTAL_PLANNING_DIAGNOSTICS)
            planning_match.finish();
#endif
            st = potal_validate_execution_plan(*req.plan, has_residual ? req.residual : nullptr, &why, hw);
            if (st != potal_paired_status::ok) {
                return ex.fail(st, "plan", why, POTAL_OK);
            }
            ::potal::timeline::scoped_span copy_span(ex.tl_on, ::potal::timeline::stage::exec_plan_copy, tl_run,
                                                     ::potal::timeline::no_id, tl_stripe, ::potal::timeline::no_id);
            {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
                planning_profile::Scope planning_copy(planning_profile::Site::report_plan_copy, planning_profile::Component::copy);
#endif
                report.plan = *req.plan;
#if defined(POTAL_PLANNING_DIAGNOSTICS)
                planning_copy.finish();
                planning_profile::Scope inventory(planning_profile::Site::payload_inventory, planning_profile::Component::instrumentation);
                const planning_copy_extent extent = execution_copy_extent(report.plan);
                planning_copy.add_bytes(extent.bytes, extent.objects);
#endif
            }
            {
#if defined(POTAL_PLANNING_DIAGNOSTICS)
                planning_profile::Scope planning_copy(planning_profile::Site::report_tile_copy, planning_profile::Component::copy);
#endif
                report.tile = req.plan->tile;
#if defined(POTAL_PLANNING_DIAGNOSTICS)
                planning_copy.finish();
                planning_profile::Scope inventory(planning_profile::Site::payload_inventory, planning_profile::Component::instrumentation);
                const planning_copy_extent extent = tile_copy_extent(report.tile);
                planning_copy.add_bytes(extent.bytes, extent.objects);
#endif
            }
        } else {
            st = potal_paired_plan_stripe(*req.main_plan, req.rows, req.n, req.k, has_residual ? req.residual : nullptr,
                                          report.tile, report.plan, &why, hw);
            if (st != potal_paired_status::ok) {
                return ex.fail(st, "plan", why, POTAL_OK);
            }
        }

#if defined(POTAL_PLANNING_DIAGNOSTICS)
        planning_root.finish(); // No staging allocation or hardware issue is included.
#endif
        if (ex.profile) {
            ex.plan_s = seconds_since(ex.plan_start);
            ex.plan_start = exec_clock::time_point{};
        }
        const auto pack_start = ex.profile ? exec_clock::now() : exec_clock::time_point{};
        // Queue preflight covers every J group and panel of this entire request.
        // No FLUSH, capability query, Scale write or BEGIN precedes admission.
        if (ex.index_queue) {
            const size_t windows = std::count_if(report.plan.ops.begin(), report.plan.ops.end(),
                [](const potal_paired_op & op) { return op.kind == potal_paired_op_kind::index_program; });
            const uint32_t remaining = potal_index_queue_remaining();
            if (!remaining || windows > remaining)
                return ex.fail(potal_paired_status::execution_failed, "index_queue_preflight",
                               "request exceeds admitted process Queue budget", POTAL_ERR_CAPACITY);
        }
        ex.queue_entries.reserve(report.plan.index_entries.size());
        for (const auto & entry : report.plan.index_entries) ex.queue_entries.push_back(uint32_t(entry.resident_k));
        // 2. Residual staging (DMA-ready, slot order), before any command.
        if (report.tile.residual) {
            ::potal::timeline::scoped_span pack_span(ex.tl_on, ::potal::timeline::stage::exec_pack_residual, tl_run,
                                                     ::potal::timeline::no_id, tl_stripe, ::potal::timeline::no_id);
            st = potal_paired_pack_residual(report.plan, *req.residual, ex.staging, &why, hw, ex.streaming());
            if (st != potal_paired_status::ok) {
                return ex.fail(st, "pack", why, POTAL_OK);
            }
        }

        if (ex.profile) ex.pack_s = seconds_since(pack_start);
        }

        // 3. The session must be idle: nothing outstanding, no open Index transaction, not failed.
        const potal_paired_session_status q = potal_paired_session_query(session);
        if (q.failed || q.outstanding_loops != 0 || q.outstanding_readbacks != 0 || q.index_transaction_open != 0) {
            return ex.fail(potal_paired_status::invalid_argument, "session", "paired session busy or failed", q.error);
        }

        st = ex.prepare_window_diag();
        if (st != potal_paired_status::ok) {
            return st;
        }
#ifdef GGML_POTAL_PROTOCOL
        const auto bind = [&](const void *data, size_t rows, size_t stride, size_t columns,
                              unsigned bits, uint32_t access) {
            if (!rows || (rows > 1 && stride > (SIZE_MAX - columns) / (rows - 1)))
                return POTAL_ERR_INVALID_ARGUMENT;
            const size_t elements = (rows - 1) * stride + columns;
            if (elements > (SIZE_MAX - 7) / bits) return POTAL_ERR_INVALID_ARGUMENT;
            return production_bind_buffer(session, data, (elements * bits + 7) / 8, access);
        };
#ifdef POTAL_W4A4
        constexpr unsigned input_bits = 4;
#else
        constexpr unsigned input_bits = 8;
#endif
        auto binding = bind(req.a, req.rows, req.lda, req.k, input_bits, NPU_BUFFER_READ);
        if (binding == POTAL_OK)
            binding = bind(w->b, req.k, w->ldb, req.n, input_bits, NPU_BUFFER_READ);
        if (binding == POTAL_OK)
            binding = bind(req.c_main, req.rows, req.ldc_main, req.n, 32, NPU_BUFFER_WRITE);
        if (binding == POTAL_OK && !ex.staging.windows.empty()) {
            binding = production_bind_buffer(session, ex.staging.a(0), ex.staging.bytes(), NPU_BUFFER_READ);
            if (binding == POTAL_OK)
                binding = bind(req.c_residual, ex.staging.rows, req.ldc_residual, req.n, 32, NPU_BUFFER_WRITE);
        }
        if (binding != POTAL_OK)
            return ex.fail(potal_paired_status::invalid_argument, "protocol_buffers",
                           "DMA buffers must be registered before issuing the stripe", binding);
#endif

        // Specialize only Scale lowering, after validating the immutable H2 plan.
        // No allocation or alias proof is deferred until after command effects.
        if (req.prepared == nullptr) ex.prepare_scale_reuse();
        if (ex.streaming()) {
            const uint64_t before = ex.cost_now();
            st = ex.prepare_stream();
            ex.cost_add(executor::cost_prepare, before);
            if (st != potal_paired_status::ok) return st;
        }
        ex.prepare_index_profile();
        if (!ex.prepare_window_profile())
            return ex.fail(potal_paired_status::invalid_argument, "index_window_profile",
                           "record capacity overflow", POTAL_ERR_UNSUPPORTED);

        ex.hw_stripe_begin();
        // 4. TLB maintenance before the first DMA of this stripe (the session is drained).
        if (req.tlb_flush) {
            ::potal::timeline::scoped_span tlb_span(ex.tl_on, ::potal::timeline::stage::exec_tlb_flush, tl_run,
                                                    ::potal::timeline::no_id, tl_stripe, ::potal::timeline::no_id);
            const auto         t  = ex.time_now();
            const potal_status fs = potal_paired_tlb_flush(session);
            report.counts.issue_s += seconds_since(t);
            report.issued = true;
            if (fs != POTAL_OK) {
                return ex.hw_fail("tlb_flush", fs, nullptr);
            }
            report.counts.tlb_flushes++;
        }
        st = ex.prepare_prefetch();
        if (st != potal_paired_status::ok) return st;

        // 5. The plan's ops, then the final drain.
        setup_span.close();
        {
            ::potal::timeline::scoped_span run_span(ex.tl_on, ::potal::timeline::stage::exec_run, tl_run,
                                                    ::potal::timeline::no_id, tl_stripe, ::potal::timeline::no_id);
            st = ex.streaming() ? ex.run_stream() : ex.run();
            run_span.status = st == potal_paired_status::ok ? 0 : 1;
        }
        if (st != potal_paired_status::ok) {
            return st;
        }
        report.status = potal_paired_status::ok;
        report.stage  = nullptr;
        return potal_paired_status::ok;
    } catch (const std::bad_alloc &) {
        return ex.on_exception(potal_paired_status::allocation_failure, "allocation");
    } catch (...) {
        return ex.on_exception(potal_paired_status::execution_failed, "exception");
    }
}

potal_paired_status potal_paired_prepare(const potal_paired_request & req, potal_paired_execution_plan && plan,
                                         potal_paired_prepared & out, const char ** stage, std::string * why) {
    out.ready = false;
    const auto refuse = [&](potal_paired_status st, const char * s, std::string detail) {
        if (stage != nullptr) *stage = s;
        if (why != nullptr && why->empty()) *why = std::move(detail);
        return st;
    };
    try {
        const potal_paired_geometry hw = req.hw != nullptr ? *req.hw : potal_paired_hw_geometry();
        const bool has_residual =
            req.residual != nullptr && !(req.residual->rows.empty() && req.residual->runs.empty());
        if (req.stream != potal_paired_stream_mode::off) {
            return refuse(potal_paired_status::invalid_argument, "prepare", "stream mode prepares its own actions");
        }
        if (req.main_plan == nullptr || req.rows == 0 || req.n == 0 || req.k == 0 || hw.dim == 0) {
            return refuse(potal_paired_status::invalid_argument, "request", "missing plan or empty shape");
        }
        if (has_residual && req.residual->digits.empty()) {
            return refuse(potal_paired_status::invalid_argument, "request", "residual digits missing");
        }
        const potal_paired_tile_plan & t       = plan.tile;
        const size_t                   i_tiles = (req.rows + hw.dim - 1) / hw.dim;
        if (t.rows != req.rows || t.n != req.n || t.k != req.k || t.tile_J != req.main_plan->tile_J ||
            t.tile_K_main != req.main_plan->tile_K || t.tile_I != std::min(req.main_plan->tile_I, i_tiles) ||
            t.residual != has_residual) {
            return refuse(potal_paired_status::invalid_argument, "plan", "the given plan describes another request");
        }
        potal_paired_status st = potal_paired_status::ok;
        if (!req.plan_validated) {
            ::potal::timeline::scoped_span validate(::potal::timeline::active(), ::potal::timeline::stage::prep_validate,
                uint32_t(req.run_id), ::potal::timeline::no_id, uint32_t(req.stripe_id), ::potal::timeline::no_id);
            st = potal_validate_execution_plan(plan, has_residual ? req.residual : nullptr, why, hw);
        }
        if (st != potal_paired_status::ok) {
            return refuse(st, "plan", "plan validation");
        }
        out.tile = plan.tile;
        out.plan = std::move(plan);
        out.index_windows = size_t(std::count_if(out.plan.ops.begin(), out.plan.ops.end(), [](const potal_paired_op & op) {
            return op.kind == potal_paired_op_kind::index_program;
        }));
        out.queue_entries.clear();
        out.queue_entries.reserve(out.plan.index_entries.size());
        for (const auto & entry : out.plan.index_entries) out.queue_entries.push_back(uint32_t(entry.resident_k));
        out.staging = potal_paired_staging{};
        if (out.tile.residual) {
            ::potal::timeline::scoped_span pack(::potal::timeline::active(), ::potal::timeline::stage::exec_pack_residual,
                uint32_t(req.run_id), ::potal::timeline::no_id, uint32_t(req.stripe_id), ::potal::timeline::no_id);
            st = potal_paired_pack_residual(out.plan, *req.residual, out.staging, why, hw, false);
            if (st != potal_paired_status::ok) {
                return refuse(st, "pack", "residual staging");
            }
        }
        out.scale_owner.clear();
        if (req.ktile_scale_reuse) out.scale_owner = compute_scale_owner(out.plan, out.tile);
        if (req.a == nullptr || req.weight == nullptr || req.weight->b == nullptr) {
            return refuse(potal_paired_status::invalid_argument, "request", "missing descriptor operands");
        }
        out.main_a = req.a;
        out.main_lda = req.lda;
        out.weight = req.weight;
        out.loops.assign(out.plan.ops.size(), potal_paired_loop_ws{});
        for (const auto & op : out.plan.ops) {
            if (op.kind != potal_paired_op_kind::main_gemm &&
                op.kind != potal_paired_op_kind::residual_gemm) continue;
            auto & l = out.loops[op.id];
            l.loop.i_tiles = uint32_t(op.i_tiles);
            l.loop.j_tiles = uint32_t(op.j_tiles);
            l.loop.k_tiles = uint32_t(op.k_tiles);
            l.loop.pad_i = uint32_t(op.pad_i);
            l.loop.pad_j = uint32_t(op.pad_j);
            l.loop.pad_k = uint32_t(op.pad_k);
            l.loop.flags = op.first ? 0 : POTAL_GEMM_ACCUMULATE;
            l.pair = uint32_t(op.pair);
            if (op.kind == potal_paired_op_kind::main_gemm) {
                const auto & panel = out.tile.panels[op.panel];
#if defined(POTAL_W4A4)
                l.loop.a = req.a + panel.k_begin / 2;
                l.loop.b = req.weight->b + (panel.k_begin * req.weight->ldb +
                                           op.j_group * out.tile.tile_J * hw.dim) / 2;
#else
                l.loop.a = req.a + panel.k_begin;
                l.loop.b = req.weight->b + panel.k_begin * req.weight->ldb +
                           op.j_group * out.tile.tile_J * hw.dim;
#endif
                l.loop.lda = req.lda;
                l.loop.ldb = req.weight->ldb;
                l.loop.passes_per_block = out.tile.passes_per_block;
                l.path = POTAL_PAIRED_MAIN;
            } else {
                const size_t wi = out.staging.op_windows[op.id];
                l.loop.a = out.staging.a(wi);
                l.loop.lda = out.staging.windows[wi].lda;
                l.loop.passes_per_block = 1;
                l.path = POTAL_PAIRED_RESIDUAL;
                l.a_offset_tiles = uint32_t(op.a_offset_tiles);
                l.resident_b = 1;
                l.indexed = 1;
            }
        }
        out.ready = true;
        return potal_paired_status::ok;
    } catch (const std::bad_alloc &) {
        return refuse(potal_paired_status::allocation_failure, "allocation", "out of memory while preparing");
    }
}

} // namespace ggml::potal
