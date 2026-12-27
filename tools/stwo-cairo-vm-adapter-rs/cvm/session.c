/* Private LP64 boundary. The C VM owns all pointers. A successful run makes
 * the getters valid until the next run or release. No VM structs cross ABI. */
#include <stdlib.h>
#include <string.h>
#include "proof.h"

enum { limit = 65536 };
typedef struct {
    CvmProgram *program;
    Cvm *vm;
    CvmPedersenTable *table;
    CvmCache *public_cache;
    CvmConfig cfg;
    CvmBuiltin names[CVM_DECLARATIONS];
    CvmRegs *rows;
    CvmUnpadded run;
    CvmAddr *public;
    size_t room;
} Session;

void bridge_free(Session *s) {
    if (!s) return;
    cvm_free(s->vm);
    cvm_cache_free(s->public_cache);
    cvm_pedersen_table_free(s->table);
    cvm_program_free(s->program);
    free(s->rows);
    free(s->public);
    free(s);
}

/* Mask order matches raw::KINDS. Validate order/availability in Rust first. */
Session *bridge_new(const Felt *words, size_t n, size_t entry, size_t end,
                    unsigned mask, int ec) {
    static const CvmBuiltin order[] = {
        CVM_OUTPUT, CVM_PEDERSEN, CVM_RANGE128, CVM_BITWISE, CVM_EC_OP,
        CVM_POSEIDON, CVM_RANGE96, CVM_ADD_MOD, CVM_MUL_MOD
    };
    if (!n || n > limit || entry >= n || end >= n || mask >= (1u << 9)) return NULL;
    Session *s = calloc(1, sizeof *s);
    if (!s) return NULL;
    s->cfg = (CvmConfig){ec ? "all_cairo_stwo" : "stwo_no_ecop", s->names,
                        0, 1, 1, 0, entry, end};
    for (size_t i = 0; i < sizeof order / sizeof *order; ++i)
        if (mask & (1u << i)) s->names[s->cfg.count++] = order[i];
    CvmRunner plan;
    size_t caps[CVM_PROOF_SEGMENTS];
    if (cvm_prepare_runner(&plan, &s->cfg) || plan.segments > CVM_PROOF_SEGMENTS)
        goto fail;
    caps[0] = n;
    caps[1] = 2 * limit + 16;
    for (size_t i = 2; i < plan.segments; ++i) caps[i] = limit + 1;
    s->program = cvm_program(words, n);
    if (!s->program) goto fail;
    s->vm = cvm_new(s->program, caps, plan.segments, CVM_BLAKE | CVM_BLAKE_FINAL | CVM_QM31);
    s->rows = malloc(limit * sizeof *s->rows);
    if (s->vm && s->rows) return s;
fail:
    bridge_free(s);
    return NULL;
}

/* Only for an explicitly public program. The VM compares full canonical
 * builtin inputs on a hit. Trace and memory never survive an execution. */
int bridge_public_cache(Session *s) {
    if (!s->public_cache) s->public_cache = cvm_cache_new(8192);
    if (!s->public_cache) return 0;
    cvm_use_cache(s->vm, s->public_cache);
    return 1;
}

const char *bridge_run(Session *s, size_t *shape) {
    /* In both layouts 3 is Pedersen. Delay the immutable window table
     * until a second dense request. Do not charge one-shot or tiny runs.
     * The VM supports the original direct calculation on allocation failure. */
    if (s->run.steps && !s->public_cache && !s->table && cvm_size(s->vm, 3) > 64 * 3) {
        s->table = cvm_pedersen_table_new();
        if (s->table) cvm_use_table(s->vm, s->table);
    }
    CvmError e = cvm_proof_unpadded(s->vm, &s->cfg, limit, s->rows, &s->run, 1);
    if (e) return cvm_error(e);
    size_t count;
    e = cvm_proof_public(&s->run, NULL, 0, &count);
    if (e) return cvm_error(e);
    if (count >= 132000) return "public count";
    if (count > s->room) {
        CvmAddr *p = realloc(s->public, count * sizeof *p);
        if (!p) return "public allocation";
        s->public = p;
        s->room = count;
    }
    e = cvm_proof_public(&s->run, s->public, s->room, &count);
    if (e) return cvm_error(e);
    shape[0] = s->run.steps;
    shape[1] = s->run.segments;
    shape[2] = count;
    return NULL;
}

void bridge_row(const Session *s, size_t i, size_t *out) {
    CvmRegs r = s->rows[i];
    out[0] = (size_t)r.pc.seg;
    out[1] = r.pc.off;
    out[2] = r.ap;
    out[3] = r.fp;
}

void bridge_public(const Session *s, size_t i, size_t *out) {
    out[0] = (size_t)s->public[i].seg;
    out[1] = s->public[i].off;
}

void bridge_segment(const Session *s, size_t i, size_t *out) {
    out[0] = cvm_size(s->vm, (long)i);
    out[1] = s->run.sizes[i];
}

int bridge_cell(const Session *s, size_t i, size_t j, unsigned long *out) {
    CvmValue x = cvm_read(s->vm, (CvmAddr){(long)i, j});
    if (x.kind == CVM_FELT) memcpy(out, x.as.f.limb, sizeof x.as.f.limb);
    if (x.kind == CVM_PTR) {
        out[0] = (size_t)x.as.p.seg;
        out[1] = x.as.p.off;
    }
    return x.kind;
}
