#include "Vmerkle_gather.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>

struct ReadReceipt { uint64_t cycles, reads; };
struct Request { uint32_t addr; uint64_t due; };

// One ordered memory ID, 512-bit reads. The deterministic eight-cycle memory
// latency and port stalls are experiment parameters, not measured board timing.
extern "C" int stwo_sim_gather(const uint8_t *ram, size_t nodes, unsigned level,
                              const uint32_t *indices, uint32_t count,
                              uint8_t *out, ReadReceipt *stats) {
    if (!std::has_single_bit(nodes) || nodes<4 || nodes>(uint64_t(1)<<31) || !count || level>30) return 1;
    VerilatedContext ctx;
    ctx.threads(1);
    Vmerkle_gather m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    m.clk=0; m.reset=1; m.start=0; m.index_valid=0; m.response_valid=0; m.out_ready=0; m.mem_ready=0;
    m.eval(); tick(); m.reset=0;
    m.start=1; m.tree_log=std::countr_zero(nodes)-1; m.level_log=level; m.nindices=count; tick(); m.start=0;
    std::array<Request,16> requests{};
    std::array<uint32_t,8> held{};
    bool held_request=false;
    uint32_t held_addr=0;
    bool presenting=false, held_output=false, held_last=false;
    uint64_t answered=0, sent=0, received=0;
    ReadReceipt receipt{1,0};
    for (; receipt.cycles < 32*uint64_t(count)+64; ++receipt.cycles) {
        const auto cycle=receipt.cycles;
        presenting |= sent<count && cycle%11!=2;
        m.index_valid=presenting;
        if (presenting) m.index_value=indices[sent];
        m.mem_ready=cycle%9!=3;
        m.out_ready=cycle%13>=3;
        const Request req=requests[answered%16];
        m.response_valid=answered<receipt.reads && cycle>=req.due;
        if (m.response_valid) {
            const uint8_t *p=ram+64*size_t(req.addr);
            for (size_t j=0;j<16;++j) {
                uint32_t word=0;
                for (unsigned k=0;k<4;++k) word |= uint32_t(p[4*j+k]) << (8*k);
                m.response_data[j]=word;
            }
        }
        m.eval();
        if (m.fault) return 2;
        if (held_request && (!m.mem_valid || held_addr!=m.mem_addr)) return 8;
        held_request=m.mem_valid && !m.mem_ready;
        held_addr=m.mem_addr;
        if (held_output && (!m.out_valid || held_last!=bool(m.out_last) ||
            !std::equal(held.begin(),held.end(),&m.digest[0]))) return 3;
        held_output=m.out_valid && !m.out_ready;
        if (held_output) { std::copy_n(&m.digest[0],8,held.begin()); held_last=m.out_last; }
        if (m.response_valid && m.response_ready) ++answered;
        if (m.mem_valid && m.mem_ready) {
            if (m.mem_addr>=nodes/2 || receipt.reads-answered>=requests.size()) return 4;
            requests[receipt.reads%16]={m.mem_addr,cycle+8};
            ++receipt.reads;
        }
        if (presenting && m.index_ready) { ++sent; presenting=false; }
        if (m.out_valid && m.out_ready) {
            if (received>=count || m.out_last!=(received+1==count)) return 5;
            for (unsigned j=0;j<8;++j) for (unsigned k=0;k<4;++k)
                out[32*received+4*j+k]=uint8_t(m.digest[j]>>(8*k));
            ++received;
        }
        tick();
        if (m.idle) {
            if (sent!=count || received!=count || answered!=receipt.reads) return 6;
            ++receipt.cycles; *stats=receipt; return 0;
        }
    }
    return 7;
}

extern "C" int stwo_sim_gather_protocol() {
    VerilatedContext ctx;
    ctx.threads(1);
    Vmerkle_gather m(&ctx);
    auto tick = [&] { m.clk=1; m.eval(); m.clk=0; m.eval(); };
    auto reset = [&] {
        m.clk=0; m.reset=1; m.start=0; m.index_valid=0; m.response_valid=0;
        m.out_ready=0; m.mem_ready=1; m.eval(); tick(); m.reset=0; m.eval();
        return m.idle && !m.fault && !m.mem_valid && !m.out_valid;
    };
    auto start = [&](unsigned tree, unsigned level, unsigned count) {
        m.start=1; m.tree_log=tree; m.level_log=level; m.nindices=count;
        tick(); m.start=0; m.eval();
    };
    for (unsigned test=0; test<3; ++test) {
        if (!reset()) return 1;
        start(test==0 ? 31 : 6,test==1 ? 7 : 6,test==2 ? 0 : 4);
        if (!m.fault || m.idle || m.index_ready || m.mem_valid) return 2;
    }
    if (!reset()) return 3;
    start(6,6,20);
    m.index_valid=1;
    for (unsigned i=0; i<16; ++i) {
        m.index_value=2*i; m.eval();
        if (!m.index_ready || !m.mem_valid) return 4;
        tick();
    }
    m.index_value=32; m.eval();
    if (m.index_ready || m.mem_valid || m.out_valid || !reset()) return 5;
    start(3,2,2);
    m.index_valid=1; m.index_value=4; m.eval();
    if (m.mem_valid || !m.index_ready) return 6;
    tick();
    return m.fault && !m.index_ready && !m.out_valid && reset() ? 0 : 7;
}
