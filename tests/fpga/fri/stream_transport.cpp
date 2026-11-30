// One accepted tile, including every header, bubble and drain cycle. No CPU
// arithmetic fallback. A private Verilated context bounds each request.
#include "verilated.h"
#if FIELD_WORDS == 4
#include "Vfold4.h"
using Model = Vfold4;
#define TRANSFER stwo_sim_fold4
#else
#include "Vfold8.h"
using Model = Vfold8;
#define TRANSFER stwo_sim_fold8
#endif
#include <algorithm>
#include <array>
#include <cstdint>

namespace {
constexpr size_t W = FIELD_WORDS;
using Beat = std::array<uint32_t, 2*W>;
}
struct Counters { uint64_t cycles, in_beats, out_beats, pairs, local_row_beats; };

extern "C" int TRANSFER(const uint32_t *rows, const uint32_t *twiddles,
                        const uint32_t *alphas, uint32_t *out, size_t pairs,
                        unsigned levels, unsigned resident, uint32_t base, Counters *stats) {
    if (!pairs || pairs > 128 || (pairs & (pairs-1)) || !levels ||
        levels > 4 || ((2*pairs) >> levels) == 0) return 1;
    // At most 128 data frames, four headers and 32 twiddle frames.
    std::array<Beat,36> packet{}; // control beats only
    size_t size = 0;
    for (unsigned level=0; level<levels; ++level) {
        auto &header = packet[size++];
        std::copy_n(alphas + level*W, W, header.begin());
        if (!level) header[W] = uint32_t(pairs) | (levels << 8);
        const size_t count = pairs >> level;
        for (size_t i=0; i<count; i+=2*W)
            std::copy_n(twiddles+i, std::min(2*W,count-i), packet[size++].begin());
        twiddles += count;
    }
    const size_t control_beats=size;
    size+=pairs;
    VerilatedContext context;
    context.threads(1);
    Model model(&context);
    auto tick = [&] { model.aclk = 1; model.eval(); model.aclk = 0; model.eval(); };
    model.aclk = 0;
    model.aresetn = 0;
    model.replay_enable=resident; model.replay_base=base; model.read_data_valid=0; model.read_ready=0;
    model.s_axis_tvalid = 0;
    model.m_axis_tready = 0;
    model.eval();
    tick();
    model.aresetn = 1;
    Counters receipt{};
    const size_t expected = (2*pairs) >> levels;
    uint64_t ready_cycle=0;
    bool delivering=false, presenting=false, stalled=false, held_last=false;
    std::array<uint32_t,W> held{};
    const size_t host_count=resident ? control_beats : size;
    for (; receipt.cycles < 12*pairs+64; ) {
        const auto cycle = receipt.cycles++;
        model.m_axis_tready = cycle % 9 >= 3;
        model.read_ready=cycle%5!=2;
        delivering |= ready_cycle && cycle>=ready_cycle && receipt.local_row_beats<pairs && cycle%7!=1;
        model.read_data_valid=delivering;
        model.read_last=delivering && receipt.local_row_beats+1==pairs;
        if (delivering) std::copy_n(rows+(size_t(base)+receipt.local_row_beats)*2*W,2*W,&model.read_data[0]);
        presenting |= receipt.in_beats < host_count && cycle % 7 != 1;
        model.s_axis_tvalid = presenting;
        model.s_axis_tlast = presenting && receipt.in_beats+1 == size;
        if (presenting) {
            const size_t index=receipt.in_beats;
            const uint32_t *beat=index<control_beats ? packet[index].data() : rows+(index-control_beats)*2*W;
            std::copy_n(beat,2*W,&model.s_axis_tdata[0]);
        }
        model.eval();
        if (model.fault || (stalled && (!model.m_axis_tvalid || held_last != bool(model.m_axis_tlast) ||
            !std::equal(held.begin(),held.end(),&model.m_axis_tdata[0])))) return 2;
        stalled = model.m_axis_tvalid && !model.m_axis_tready;
        if (stalled) {
            std::copy_n(&model.m_axis_tdata[0], W, held.begin());
            held_last = model.m_axis_tlast;
        }
        if (model.read_valid && model.read_ready) {
            if (!resident || ready_cycle || model.read_base!=base || model.read_count!=pairs) return 6;
            ready_cycle=cycle+8;
        }
        if (delivering && model.read_data_ready) { ++receipt.local_row_beats; delivering=false; }
        receipt.pairs += model.pair_issued;
        if (presenting && model.s_axis_tready) { ++receipt.in_beats; presenting = false; }
        if (model.m_axis_tvalid && model.m_axis_tready) {
            if (model.m_axis_tlast != (receipt.out_beats+1 == expected)) return 3;
            std::copy_n(&model.m_axis_tdata[0], W, out+receipt.out_beats*W);
            ++receipt.out_beats;
        }
        tick();
        if (receipt.out_beats == expected) {
            if (model.fault || receipt.in_beats != host_count || receipt.local_row_beats != (resident ? pairs : 0) || receipt.pairs != 2*pairs-expected) return 4;
            receipt.in_beats+=receipt.local_row_beats; // aggregate engine input, both ports
            *stats = receipt;
            return 0;
        }
    }
    return 5;
}

// Drive the raw port directly to cover failures masked by the host encoder.
#if FIELD_WORDS == 4
#define PROTOCOL_TEST stwo_sim_protocol4
#else
#define PROTOCOL_TEST stwo_sim_protocol8
#endif
extern "C" int PROTOCOL_TEST() {
    VerilatedContext context;
    context.threads(1);
    Model m(&context);
    m.replay_enable=0; m.replay_base=0; m.read_ready=0; m.read_data_valid=0;
    auto tick = [&] { m.aclk=1; m.eval(); m.aclk=0; m.eval(); };
    auto reset = [&] {
        m.aclk=0; m.aresetn=0; m.s_axis_tvalid=0; m.m_axis_tready=0; m.eval(); tick();
        m.aresetn=1; m.eval();
        return m.s_axis_tready && !m.m_axis_tvalid && !m.fault;
    };
    auto send = [&](uint32_t geometry, bool last, uint32_t left=0) {
        std::fill_n(&m.s_axis_tdata[0],2*W,0);
        m.s_axis_tdata[0]=left; m.s_axis_tdata[W]=geometry;
        m.s_axis_tvalid=1; m.s_axis_tlast=last; m.eval();
        bool accepted=m.s_axis_tready;
        tick(); m.s_axis_tvalid=0; m.eval();
        return accepted;
    };
    for (auto geometry : {0u, 0x103u, 0x501u, 0x401u}) {
        if (!reset() || !send(geometry,false) || !m.fault || send(0x101,false) || !m.fault) return 1;
    }
    if (!reset() || !send(0x101,true) || !m.fault) return 2;
    if (!reset() || !send(0x101,false) || !send(0,false) || !send(0,false) || !m.fault) return 3;
    // Continuation headers reserve the geometry slot and TLAST is legal only
    // on the last external row, including in multi-level transactions.
    if (!reset() || !send(0x204,false) || !send(0,false) || !send(1,false) || !m.fault) return 7;
    if (!reset() || !send(0x204,false) || !send(0,true) || !m.fault) return 8;
    // Four row pairs, two levels, alpha zero. Distinct nonzero sums make
    // duplication, cross-sibling corruption and stale pipeline results visible.
    for (unsigned job=0; job<2; ++job) {
        if (!reset() || !send(0x204,false) || !send(0,false) ||
            !send(0,false) || !send(0,false)) return 9;
        for (unsigned row=0; row<4; ++row)
            if (!send(1,row==3,row+1+job)) return 10;
        for (unsigned delay=0; delay<10; ++delay) tick();
        if (!m.m_axis_tvalid || m.m_axis_tlast || m.m_axis_tdata[0]!=5+2*job) return 11;
        if (job) {
            m.m_axis_tready=1; tick();
            unsigned waited=0;
            while (!m.m_axis_tvalid && waited++<8) tick();
            if (!m.m_axis_tvalid || !m.m_axis_tlast || m.m_axis_tdata[0]!=9+2*job) return 12;
            tick();
            if (m.m_axis_tvalid || m.fault) return 13;
        }
    }
    // Reset while a valid result is held; then complete two packets without reset.
    for (unsigned i=0; i<3; ++i) {
        if (i<2 && !reset()) return 4;
        if (!send(0x101,false) || !send(0,false) || !send(0,true)) return 5;
        for (unsigned delay=0; delay<4; ++delay) tick();
        if (!m.m_axis_tvalid || !m.m_axis_tlast || m.fault) return 6;
        if (i) { m.m_axis_tready=1; tick(); m.m_axis_tready=0; m.eval(); }
    }
    if (m.m_axis_tvalid || m.fault) return 14;
    // Stall the burst request across twiddle loading. Reset or a framing
    // fault must suppress all remaining traffic until the shell restarts.
    m.replay_enable=1; m.replay_base=137;
    for (unsigned n=0; n<3; ++n) {
        m.read_ready=0; m.read_data_valid=0;
        if (!reset() || !send(0x102,false) || !send(0,false)) return 15;
        for (unsigned delay=0; delay<4; ++delay) {
            if (!m.read_valid || m.read_base!=137 || m.read_count!=2 || m.s_axis_tready || m.read_data_ready) return 16;
            tick();
        }
        if (!n) continue;
        m.read_ready=1; tick(); m.read_ready=0;
        m.read_data_valid=1; m.read_last=n==1; m.eval();
        if (!m.read_data_ready || m.s_axis_tready || m.read_valid) return 17;
        tick();
        if (n==2) tick(); // missing last on the second beat
        if (!m.fault || m.read_data_ready || m.read_valid) return 18;
    }
    return reset() ? 0 : 19;
}
