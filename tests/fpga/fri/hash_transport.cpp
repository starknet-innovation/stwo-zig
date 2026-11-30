#include "Vmerkle_tile.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

struct Receipt { uint64_t cycles, input_blocks, outputs; };

// Results are level-major from the tile's leaves through its single root.
extern "C" int stwo_sim_subtree(const uint8_t *messages, size_t words, size_t count,
                                const uint32_t *seed, const uint32_t *parent_seed,
                                uint32_t prefix, uint8_t *out, Receipt *stats) {
    if (!words || words > 32 || count > 1024 || !std::has_single_bit(count) ||
        (prefix && prefix != 64)) return 1;
    VerilatedContext ctx;
    ctx.threads(1);
    Vmerkle_tile m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    m.clk=0; m.reset=1; m.start=0; m.in_valid=0; m.out_ready=0; m.eval(); tick();
    m.reset=0; m.start=1; m.words=words; m.log_rows=std::countr_zero(count);
    m.prefixed=prefix!=0;
    std::copy_n(seed,8,&m.leaf_seed[0]);
    std::copy_n(parent_seed,8,&m.parent_seed[0]);
    tick();
    m.start=0;
    const size_t blocks_per_row=(words+15)/16;
    const size_t expected_inputs=count*blocks_per_row, expected_outputs=2*count-1;
    bool stalled=false, held_last=false, presenting=false;
    std::array<uint32_t,8> held{};
    Receipt receipt{1,0,0}; // Includes the command cycle.
    for (; receipt.cycles < 64*count+64; ++receipt.cycles) {
        presenting |= receipt.input_blocks < expected_inputs && receipt.cycles%13!=5;
        m.in_valid=presenting;
        m.out_ready=receipt.cycles%7!=1;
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
        if (presenting && m.in_ready) { ++receipt.input_blocks; presenting=false; }
        if (m.out_valid && m.out_ready) {
            if (m.out_last != (receipt.outputs+1==expected_outputs)) return 3;
            for (unsigned j=0; j<8; ++j)
                for (unsigned k=0; k<4; ++k)
                    out[32*receipt.outputs+4*j+k]=uint8_t(m.digest[j]>>(8*k));
            ++receipt.outputs;
        }
        tick();
        if (m.idle) {
            if (receipt.outputs!=expected_outputs || receipt.input_blocks!=expected_inputs) return 4;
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
    auto start = [&](unsigned words, unsigned log_rows) {
        m.start=1; m.words=words; m.log_rows=log_rows; tick(); m.start=0; m.eval();
    };
    m.prefixed=0;
    std::fill_n(&m.data[0],16,0);
    std::fill_n(&m.leaf_seed[0],8,17);
    std::fill_n(&m.parent_seed[0],8,23);
    for (unsigned width : {0u,33u}) {
        if (!reset()) return 1;
        start(width,0);
        start(1,0);
        if (!m.fault || m.in_ready || m.out_valid || m.idle) return 2;
    }
    if (!reset()) return 3;
    start(1,11);
    if (!m.fault || !reset()) return 9;

    // No bubbles allowed on either port in the full, unstalled leaf pipeline.
    // Drop reset into the next level while parent compressions are in flight.
    start(1,7);
    m.out_ready=1;
    unsigned sent=0, leaves=0;
    for (unsigned cycle=0; cycle<160 && leaves<128; ++cycle) {
        m.in_valid=sent<128;
        m.data[0]=sent;
        m.eval();
        if (m.in_valid && !m.in_ready) return 10;
        if (leaves && !m.out_valid) return 11;
        if (m.out_valid) {
            if (m.out_last || leaves>=sent) return 12;
            ++leaves;
        }
        if (m.in_valid) ++sent;
        tick();
    }
    if (sent!=128 || leaves!=128) return 13;
    m.in_valid=0;
    for (unsigned i=0; i<8; ++i) tick();
    if (!reset()) return 14;
    std::fill_n(&m.data[0],16,0);
    std::array<uint32_t,8> expected{};
    // Abort a two-leaf tile with output stalled, then retire two singleton
    // commands back-to-back; each must reproduce the aborted first leaf.
    for (unsigned job=0; job<3; ++job) {
        start(1,job==0 ? 1 : 0);
        m.in_valid=1; m.eval();
        if (!m.in_ready) return 4;
        tick(); m.in_valid=0; m.eval();
        for (unsigned i=0; i<20; ++i) tick();
        if (!m.out_valid || m.out_last!=(job!=0)) return 5;
        if (job==0) {
            std::copy_n(&m.digest[0],8,expected.begin());
            if (!reset()) return 6;
        } else {
            if (!std::equal(expected.begin(),expected.end(),&m.digest[0])) return 7;
            m.out_ready=1; tick(); m.out_ready=0; m.eval();
            if (!m.idle || m.out_valid || m.fault) return 8;
        }
    }
    return 0;
}
