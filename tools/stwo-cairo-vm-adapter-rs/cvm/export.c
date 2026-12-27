/* Private, bounded little-endian stream. No ABI structs, padding or relocation. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "compiler.h"
#include "proof.h"

static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) abort();
    return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}

static void word(uint64_t x) {
    unsigned char b[8];
    for (int i = 0; i < 8; ++i) b[i] = (unsigned char)(x >> (8*i));
    if (fwrite(b, 1, 8, stdout) != 8) exit(1);
}

static void address(CvmAddr a) {
    word(a.seg);
    word(a.off);
}

static void emit(const Cvm *v, const CvmUnpadded *run, const CvmRegs *rows,
                 const CvmAddr *cells, size_t count) {
    word(0x31305741524d5643ULL); /* CVMRAW01 */
    word(run->steps);
    word(run->segments);
    word(count);
    for (size_t i = 0; i < run->steps; ++i) {
        address(rows[i].pc);
        word(rows[i].ap);
        word(rows[i].fp);
    }
    for (long i = 0; i < (long)run->segments; ++i) {
        size_t used = cvm_size(v, i);
        word(used);
        word(run->sizes[i]); /* cross-check only */
        for (size_t j = 0; j < used; ++j) {
            CvmValue x = cvm_read(v, (CvmAddr){i, j});
            if (putchar(x.kind) == EOF) exit(1);
            if (x.kind == CVM_PTR) address(x.as.p);
            if (x.kind == CVM_FELT)
                for (int k = 0; k < 4; ++k) word(x.as.f.limb[k]);
        }
    }
    for (size_t i = 0; i < count; ++i) address(cells[i]);
}

int main(int argc, char **argv) {
    uint64_t start = now();
    Image image;
    if (argc != 2 || !read_image(stdin, &image, 1)) return 1;
    image.cfg.layout = argv[1];
    CvmRunner plan;
    CvmUnpadded run;
    Cvm *v = NULL;
    CvmProgram *p = NULL;
    CvmAddr *cells = NULL;
    CvmRegs *rows = NULL;
    size_t caps[CVM_PROOF_SEGMENTS], count;
    enum { limit = 65536 };
    CvmError e = cvm_prepare_runner(&plan, &image.cfg);
    if (e) goto done;
    e = CVM_LIMIT;
    if (plan.segments > CVM_PROOF_SEGMENTS || image.words > limit) goto done;
    caps[0] = image.words;
    caps[1] = 2*limit+16;
    for (size_t i = 2; i < plan.segments; ++i) caps[i] = limit+1;
    p = cvm_program(image.code, image.words);
    if (!p) goto done;
    v = cvm_new(p, caps, plan.segments, CVM_BLAKE | CVM_BLAKE_FINAL | CVM_QM31);
    rows = malloc(limit * sizeof *rows);
    if (!v || !rows) goto done;
    uint64_t ready = now();
    e = cvm_proof_unpadded(v, &image.cfg, limit, rows, &run, 1);
    if (e) goto done;
    uint64_t executed = now();
    e = cvm_proof_public(&run, NULL, 0, &count);
    if (e) goto done;
    cells = malloc(count * sizeof *cells);
    if (!cells) { e = CVM_LIMIT; goto done; }
    e = cvm_proof_public(&run, cells, count, &count);
    if (e) goto done;
    emit(v, &run, rows, cells, count);
    if (fflush(stdout)) e = CVM_LIMIT;
    fprintf(stderr, "setup_ns=%lu c_trace_finish_ns=%lu export_ns=%lu rows=%zu\n",
            (unsigned long)(ready-start), (unsigned long)(executed-ready),
            (unsigned long)(now()-executed), run.steps);
done:
    if (e) fprintf(stderr, "%s\n", cvm_error(e));
    free(cells);
    free(rows);
    if (v) cvm_free(v);
    if (p) cvm_program_free(p);
    free(image.code);
    return e != CVM_OK;
}
