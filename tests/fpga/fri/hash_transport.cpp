#include "Vblake_stream.h"
#include <algorithm>
#include <array>
#include <cstdint>

// Equal-length nonempty messages, 1..32 words. Prefix seed is supplied once
// per batch. Byte packing stays explicit on hosts of either endianness.
extern "C" int stwo_sim_hash(const uint8_t *messages, size_t words, size_t count,
                            const uint32_t *seed, uint32_t prefix, uint8_t *out,
                            uint64_t *cycles) {
    if (!words || words > 32 || count > 128 || !count || (prefix && prefix != 64)) return 1;
    VerilatedContext ctx;
    ctx.threads(1);
    Vblake_stream m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    m.clk=0; m.reset=1; m.in_valid=0; m.out_ready=0; m.eval(); tick();
    m.reset=0;
    std::copy_n(seed,8,&m.seed[0]);
    size_t row=0, offset=0, received=0;
    bool stalled=false;
    std::array<uint32_t,8> held{};
    for (uint64_t cycle=0; cycle<count*32+16; ++cycle) {
        m.in_valid = row<count;
        m.out_ready = cycle%7!=1;
        const size_t take=std::min(size_t(16),words-offset);
        if (m.in_valid) {
            const uint8_t *p=messages+4*(row*words+offset);
            for (size_t j=0; j<16; ++j) {
                uint32_t word=0;
                if (j<take) for (unsigned k=0; k<4; ++k) word |= uint32_t(p[4*j+k]) << (8*k);
                m.data[j]=word;
            }
            m.first_block=offset==0;
            m.final_block=offset+take==words;
            m.byte_count=prefix+4*(offset+take);
        }
        m.eval();
        if (stalled && (!m.out_valid || !std::equal(held.begin(),held.end(),&m.digest[0]))) return 4;
        stalled=m.out_valid && !m.out_ready;
        if (stalled) std::copy_n(&m.digest[0],8,held.begin());
        if (m.in_valid && m.in_ready) {
            offset+=take;
            if (offset==words) { offset=0; ++row; }
        }
        if (m.out_valid && m.out_ready) {
            for (unsigned j=0; j<8; ++j)
                for (unsigned k=0; k<4; ++k)
                    out[32*received+4*j+k]=uint8_t(m.digest[j]>>(8*k));
            ++received;
        }
        tick();
        if (received==count) { *cycles=cycle+1; return row==count ? 0 : 2; }
    }
    return 3;
}
