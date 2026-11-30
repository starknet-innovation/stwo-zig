// Simulation transport for one complete row-major layer. Output may alias the
// input prefix: each result is retired after both source rows were consumed.
#include "verilated.h"
#if FIELD_WORDS == 4
#include "Vfold4.h"
using Model = Vfold4;
#define TRANSFER stwo_sim_fold4
#elif FIELD_WORDS == 8
#include "Vfold8.h"
using Model = Vfold8;
#define TRANSFER stwo_sim_fold8
#endif
#include <algorithm>
#include <cstdint>

extern "C" int TRANSFER(const uint32_t *rows, const uint32_t *twiddles,
                        const uint32_t *alpha, uint32_t *out, size_t pairs) {
    VerilatedContext context;
    context.threads(1);
    Model model(&context);
    auto tick = [&] {
        model.aclk = 1; model.eval();
        model.aclk = 0; model.eval();
    };
    model.aclk = 0;
    model.aresetn = 0;
    model.s_axis_tvalid = 0;
    model.m_axis_tready = 0;
    model.eval();
    tick();
    model.aresetn = 1;
    size_t beat = 0, received = 0;
    for (size_t cycle = 0; cycle < 8 * pairs + 16 && received < pairs; ++cycle) {
        model.m_axis_tready = cycle % 5 != 1;
        model.s_axis_tvalid = beat < 2 * pairs;
        model.s_axis_tlast = beat + 1 == 2 * pairs;
        if (model.s_axis_tvalid) {
            if (beat % 2 == 0) {
                std::copy_n(rows + beat * FIELD_WORDS, 2 * FIELD_WORDS, &model.s_axis_tdata[0]);
            } else {
                std::copy_n(alpha, FIELD_WORDS, &model.s_axis_tdata[0]);
                model.s_axis_tdata[FIELD_WORDS] = twiddles[beat / 2];
            }
        }
        model.eval();
        if (model.s_axis_tvalid && model.s_axis_tready) ++beat;
        if (model.m_axis_tvalid && model.m_axis_tready) {
            if (model.m_axis_tlast != (received + 1 == pairs)) return 1;
            std::copy_n(&model.m_axis_tdata[0], FIELD_WORDS, out + received * FIELD_WORDS);
            ++received;
        }
        tick();
    }
    return received == pairs && beat == 2 * pairs ? 0 : 1;
}
