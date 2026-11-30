#include "Vmerkle_tile.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

struct Receipt { uint64_t cycles, input_blocks, outputs, store_beats; };

// memory models the owning tree's external device RAM. Its writes do not use
// the host root port. Check every address and mask against an independent walk.
static void put_digest(uint8_t *out, const uint32_t *words) {
    for (unsigned j=0; j<8; ++j)
        for (unsigned k=0; k<4; ++k) out[4*j+k]=uint8_t(words[j]>>(8*k));
}
extern "C" int stwo_sim_subtree(const uint8_t *messages, size_t words, size_t count,
                                const uint32_t *seed, const uint32_t *parent_seed,
                                uint32_t prefix, uint32_t base, uint8_t *memory, size_t capacity, uint32_t *capture, uint8_t *root, Receipt *stats) {
    if (!words || words > 32 || count > 1024 || !std::has_single_bit(count) ||
        (prefix && prefix != 64) || base<count || base%count || uint64_t(base)+count>capacity) return 1;
    VerilatedContext ctx;
    ctx.threads(1);
    Vmerkle_tile m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    m.clk=0; m.reset=1; m.start=0; m.in_valid=0; m.out_ready=0; m.eval(); tick();
    m.reset=0; m.start=1; m.words=words; m.log_rows=std::countr_zero(count);
    m.capture_enable=capture!=nullptr; m.capture_ready=0;
    m.prefixed=prefix!=0; m.heap_base=base; m.store_ready=0;
    std::copy_n(seed,8,&m.leaf_seed[0]);
    std::copy_n(parent_seed,8,&m.parent_seed[0]);
    tick();
    m.start=0;
    const size_t blocks_per_row=(words+15)/16;
    const size_t expected_inputs=count*blocks_per_row, expected_outputs=2*count-1;
    bool stalled=false, held_last=false, presenting=false, store_stalled=false;
    std::array<uint32_t,16> held_store{};
    uint32_t held_addr=0, held_mask=0;
    size_t captured=0;
    size_t width=count, layer_base=base, pos=0, nodes=0;
    std::array<uint32_t,8> held{};
    Receipt receipt{1,0,0,0}; // Includes the command cycle.
    for (; receipt.cycles < 64*count+64; ++receipt.cycles) {
        presenting |= receipt.input_blocks < expected_inputs && receipt.cycles%13!=5;
        m.in_valid=presenting;
        m.store_ready=receipt.cycles%7!=1;
        m.capture_ready=receipt.cycles%29!=7;
        m.out_ready=receipt.cycles%11>=3;
        if (presenting) {
            size_t row=receipt.input_blocks%count;
            size_t offset=16*(receipt.input_blocks/count);
            const uint8_t *p=messages+4*(row*words+offset);
            for (size_t j=0; j<16; ++j) {
                uint32_t word=0;
                if (j+offset<words) for (unsigned k=0; k<4; ++k) word |= uint32_t(p[4*j+k]) << (8*k);
                m.data[j]=word;
            }
        }
        m.eval();
        if (m.fault || (stalled && (!m.out_valid || held_last!=bool(m.out_last) ||
            !std::equal(held.begin(),held.end(),&m.digest[0])))) return 2;
        stalled=m.out_valid && !m.out_ready;
        if (stalled) { std::copy_n(&m.digest[0],8,held.begin()); held_last=m.out_last; }
        if (m.capture_valid && m.capture_ready) {
            if (!capture || captured>=receipt.input_blocks+size_t(presenting && m.in_ready)) return 9;
            size_t address=(captured%count)*blocks_per_row + captured/count;
            if (m.capture_addr!=address || address>=expected_inputs) return 10;
            std::copy_n(&m.capture_data[0],16,capture+16*address);
            ++captured;
        }
        if (presenting && m.in_ready) { ++receipt.input_blocks; presenting=false; }
        if (store_stalled && (!m.store_valid || held_addr!=m.store_addr || held_mask!=m.store_mask ||
            !std::equal(held_store.begin(),held_store.end(),&m.store_data[0]))) return 6;
        store_stalled=m.store_valid && !m.store_ready;
        if (store_stalled) {
            held_addr=m.store_addr; held_mask=m.store_mask;
            std::copy_n(&m.store_data[0],16,held_store.begin());
        }
        if (m.store_valid && m.store_ready) {
            const size_t index=layer_base+pos;
            const unsigned mask=width==1 ? 1u<<(index%2) : 3u;
            if (!width || m.store_addr!=index/2 || m.store_mask!=mask) return 7;
            for (unsigned lane=0; lane<2; ++lane) if (mask & (1u<<lane)) {
                const size_t at=2*size_t(m.store_addr)+lane;
                if (at>=capacity) return 8;
                put_digest(memory+32*at,&m.store_data[8*lane]);
                ++nodes;
            }
            ++receipt.store_beats;
            pos+=width==1 ? 1 : 2;
            if (pos==width) { width/=2; layer_base/=2; pos=0; }
        }
        if (m.out_valid && m.out_ready) {
            if (!m.out_last || nodes!=expected_outputs || receipt.outputs || captured!=(capture ? expected_inputs : 0)) return 3;
            put_digest(root,&m.digest[0]);
            ++receipt.outputs;
        }
        tick();
        if (m.idle) {
            if (receipt.outputs!=1 || receipt.input_blocks!=expected_inputs || nodes!=expected_outputs) return 4;
            ++receipt.cycles;
            *stats=receipt;
            return 0;
        }
    }
    return 5;
}

extern "C" int stwo_sim_subtree_reset() {
    VerilatedContext ctx;
    ctx.threads(1);
    Vmerkle_tile m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    auto reset = [&] {
        m.clk=0; m.reset=1; m.start=0; m.in_valid=0; m.out_ready=0; m.eval(); tick();
        m.reset=0; m.eval();
        return m.idle && !m.fault && !m.out_valid;
    };
    auto start = [&](unsigned words, unsigned log_rows, unsigned base) {
        m.start=1; m.words=words; m.log_rows=log_rows; m.heap_base=base; tick(); m.start=0; m.eval();
    };
    m.capture_enable=0; m.capture_ready=0;
    m.prefixed=0; m.store_ready=0;
    std::fill_n(&m.data[0],16,0);
    std::fill_n(&m.leaf_seed[0],8,17);
    std::fill_n(&m.parent_seed[0],8,23);
    for (unsigned width : {0u,33u}) {
        if (!reset()) return 1;
        start(width,0,1);
        start(1,0,1);
        if (!m.fault || m.in_ready || m.out_valid || m.idle) return 2;
    }
    if (!reset()) return 3;
    start(1,11,2048);
    if (!m.fault || !reset()) return 4;
    start(1,2,6);
    if (!m.fault || !reset()) return 5;
    m.capture_enable=1;
    start(15,0,1);
    if (!m.fault || !reset()) return 16;
    start(32,0,1); m.in_valid=1; m.eval();
    if (!m.in_ready || !m.capture_valid) return 17;
    tick();
    if (m.in_ready || !m.capture_valid || m.capture_addr!=0 || !reset() || m.capture_valid) return 18;
    // The final input write can outlast all hashing. Fence root delivery
    // until that write drains, even with the digest store always ready.
    start(16,0,1); m.in_valid=1; m.store_ready=1; tick(); m.in_valid=0;
    for (unsigned i=0;i<40;++i) tick();
    if (m.out_valid || !m.capture_valid) return 19;
    m.capture_ready=1; tick();
    if (!m.out_valid || !reset()) return 20;
    m.capture_enable=0;
    // All 128 leaf requests issue without bubbles; sibling writes then retire
    // every other clock. Reset while parents are in flight.
    start(1,7,128); m.store_ready=1;
    unsigned sent=0, writes=0, last_write=0;
    for (unsigned cycle=0; cycle<180 && writes<64; ++cycle) {
        m.in_valid=sent<128; m.data[0]=sent; m.eval();
        if (m.in_valid && !m.in_ready) return 6;
        if (m.store_valid) {
            if (m.store_mask!=3 || m.store_addr!=64+writes || (writes && cycle!=last_write+2)) return 7;
            ++writes; last_write=cycle;
        }
        if (m.in_valid) ++sent;
        tick();
    }
    if (sent!=128 || writes!=64) return 8;
    m.in_valid=0;
    for (unsigned i=0;i<8;++i) tick();
    if (!reset() || m.store_valid) return 9;
    // Hold the last store: a root must never be visible until its RAM write
    // is accepted. Then stall the host and verify that reset cancels the root.
    for (unsigned job=0; job<3; ++job) {
        m.store_ready=0; m.out_ready=0;
        start(1,0,job+1); m.in_valid=1; m.eval();
        if (!m.in_ready) return 10;
        tick(); m.in_valid=0;
        for (unsigned i=0;i<30;++i) tick();
        if (!m.store_valid || m.out_valid || m.idle) return 11;
        if (job==0) { if (!reset() || m.store_valid) return 12; continue; }
        m.store_ready=1; tick();
        if (!m.out_valid || !m.out_last || m.store_valid || m.idle) return 13;
        if (job==1) { if (!reset()) return 14; }
        else { m.out_ready=1; tick(); if (!m.idle || m.out_valid) return 15; }
    }
    return 0;
}
