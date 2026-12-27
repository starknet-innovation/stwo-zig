/* Public SN_MAIN header and state update binding. The RPC supplies no private witness cells. */
#include <curl/curl.h>
#include <json-c/json.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cvm.h"

enum { MAX_BLOCKS = 30, RESPONSE_LIMIT = 16 << 20 };
typedef struct { size_t used; char data[RESPONSE_LIMIT]; } Response;

static size_t receive(char *data, size_t size, size_t count, void *ctx) {
    Response *r = ctx;
    if (!size || count > (RESPONSE_LIMIT-r->used)/size) return 0;
    size_t n = size*count;
    memcpy(r->data+r->used, data, n);
    r->used += n;
    return n;
}

static const char *string(json_object *v) {
    if (!json_object_is_type(v, json_type_string)) return "";
    const char *s = json_object_get_string(v);
    return strlen(s) == (size_t)json_object_get_string_len(v) ? s : "";
}

static int same(json_object *o, const char *field, const Felt *expected) {
    const char *s = string(json_object_object_get(o, field));
    Felt actual;
    return !strncmp(s, "0x", 2) && strlen(s) <= 66 && felt_parse(&actual, s) &&
           !memcmp(actual.limb, expected->limb, sizeof actual.limb);
}

static int verify(json_object *arr, const Felt h[6], size_t n) {
    /* ID 0 is the chain, 1..n+1 are headers including the parent,
     * n+2..2n+1 are the corresponding state transitions. */
    size_t count = 2*n+2;
    json_object *blocks[2*MAX_BLOCKS+2] = {0};
    if (!json_object_is_type(arr, json_type_array) || json_object_array_length(arr) != count)
        return 0;
    for (size_t k = 0; k < count; ++k) {
        json_object *msg = json_object_array_get_idx(arr, k);
        if (!json_object_is_type(msg, json_type_object)) return 0;
        json_object *id = json_object_object_get(msg, "id"), *err;
        if (!json_object_is_type(id, json_type_int) ||
            strcmp(string(json_object_object_get(msg,"jsonrpc")), "2.0") ||
            json_object_object_get_ex(msg, "error", &err)) return 0;
        int64_t i = json_object_get_int64(id);
        if (i < 0 || (size_t)i >= count || blocks[i]) return 0;
        blocks[i] = json_object_object_get(msg, "result");
        if (!blocks[i]) return 0;
    }
    if (strcmp(string(blocks[0]), "0x534e5f4d41494e")) return 0;
    Felt parent = h[4], root = h[0];
    for (size_t i = 0; i <= n; ++i) {
        json_object *b = blocks[i+1];
        if (!json_object_is_type(b, json_type_object)) return 0;
        json_object *height = json_object_object_get(b, "block_number");
        const char *status = string(json_object_object_get(b, "status"));
        const char *hash = string(json_object_object_get(b, "block_hash"));
        if (!json_object_is_type(height, json_type_int) ||
            json_object_get_int64(height) != (int64_t)(h[2].limb[0]+i) ||
            (strcmp(status, "ACCEPTED_ON_L1") && strcmp(status, "ACCEPTED_ON_L2")) ||
            !same(b, i ? "parent_hash" : "block_hash", &parent) ||
            strncmp(hash, "0x", 2) || strlen(hash)>66 || !felt_parse(&parent, hash)) return 0;
        if (i) {
            json_object *change = blocks[n+1+i];
            const char *next = string(json_object_object_get(b, "new_root"));
            if (!json_object_is_type(change, json_type_object) ||
                !json_object_is_type(json_object_object_get(change, "state_diff"), json_type_object) ||
                !same(change, "block_hash", &parent) || !same(change, "old_root", &root) ||
                strncmp(next, "0x", 2) || strlen(next)>66 || !felt_parse(&root, next) ||
                !same(change, "new_root", &root)) return 0;
        }
    }
    return same(blocks[1], "new_root", h) && same(blocks[n+1], "new_root", h+1) &&
           same(blocks[n+1], "block_hash", h+5);
}

int snos_headers(const Cvm *vm, const char *recording) {
    Felt h[6];
    for (int i = 0; i < 6; ++i) h[i] = cvm_read(vm, (CvmAddr){2, i}).as.f;
    for (int i = 2; i <= 3; ++i)
        if (h[i].limb[1] || h[i].limb[2] || h[i].limb[3] || h[i].limb[0] > 0xffffffffUL) return 0;
    size_t first = h[2].limb[0], n = h[3].limb[0]-first;
    if (!n || n > MAX_BLOCKS) return 0;
    Response *r = malloc(sizeof *r);
    if (!r) return 0;
    r->used = 0;
    if (recording) {
        FILE *f = fopen(recording, "rb");
        if (!f) { free(r); return 0; }
        r->used = fread(r->data, 1, RESPONSE_LIMIT, f);
        if (!feof(f) || ferror(f)) r->used = 0;
        fclose(f);
    } else {
        char q[16384] = "[{\"jsonrpc\":\"2.0\",\"id\":0,\"method\":\"starknet_chainId\",\"params\":[]}";
        size_t p = strlen(q);
        for (size_t i = 0; i <= 2*n; ++i) {
            size_t height = first + (i <= n ? i : i-n);
            const char *method = i <= n ? "getBlockWithTxHashes" : "getStateUpdate";
            int len = snprintf(q+p, sizeof q-p, ",{\"jsonrpc\":\"2.0\",\"id\":%zu,"
                "\"method\":\"starknet_%s\",\"params\":{\"block_id\":"
                "{\"block_number\":%zu}}}%s", i+1, method, height, i == 2*n ? "]" : "");
            if (len < 0 || (size_t)len >= sizeof q-p) { free(r); return 0; }
            p += (size_t)len;
        }
        CURL *curl = curl_easy_init();
        struct curl_slist *headers = curl_slist_append(NULL, "Content-Type: application/json");
        long http = 0;
        if (!curl || !headers ||
            curl_easy_setopt(curl, CURLOPT_URL, "https://mainnet.nodes.starknet.org/rpc/v0_10") ||
            curl_easy_setopt(curl, CURLOPT_POSTFIELDS, q) ||
            curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers) ||
            curl_easy_setopt(curl, CURLOPT_TIMEOUT, 60L) ||
            curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, receive) ||
            curl_easy_setopt(curl, CURLOPT_WRITEDATA, r) ||
            curl_easy_perform(curl) || curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &http) ||
            http != 200) {
            fprintf(stderr, "header RPC transport failure (HTTP %ld)\n", http);
            r->used = 0;
        }
        curl_slist_free_all(headers);
        if (curl) curl_easy_cleanup(curl);
    }
    struct json_tokener *tok = json_tokener_new();
    if (!tok) { free(r); return 0; }
    json_tokener_set_flags(tok, JSON_TOKENER_STRICT);
    json_object *arr = json_tokener_parse_ex(tok, r->data, (int)r->used);
    int valid = arr && json_tokener_get_parse_end(tok) == r->used && verify(arr, h, n);
    if (arr) json_object_put(arr);
    json_tokener_free(tok);
    free(r);
    if (valid) fprintf(stderr, "SN_MAIN %zu..%zu headers and state update roots matched (%s)\n",
                       first+1, first+n, recording ? "recording" : "live");
    return valid;
}
