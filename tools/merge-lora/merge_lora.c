// Merge a llama.cpp LoRA adapter (GGUF) into one shard of a quantized GGUF.
//
// Every base tensor with a matching NAME.lora_a / NAME.lora_b pair is
// dequantized, receives scale * B·A, and is quantized back to its original
// type. All other tensors and all metadata are copied byte for byte, so the
// output loads in any engine that loads the base shard, and its size is
// unchanged.
//
// Adapter pairs that are entirely zero leave their tensor byte for byte as
// it was. With --merged-type TYPE, a changed tensor whose type stores fewer
// bits per weight than TYPE is written as TYPE instead: requantizing a small
// change into a 4- or 5-bit type loses much of it.
//
// For each merged tensor the tool reports how much of the adapter's change
// survives requantization:
//   kept  = <Q(W+D)-Q(W), D> / <D, D>   (1.0 = the full change, in direction)
//   noise = |Q(W+D)-Q(W)-D| / |D|       (requantization error relative to D)
// where Q(W) is the base as stored and D = scale * B·A.
//
// usage: merge-lora BASE.gguf ADAPTER.gguf OUT.gguf [--scale S] [--merged-type TYPE] [--only SUBSTRING] [--changed-only] [--dry-run]
#define _FILE_OFFSET_BITS 64
#include "ggml.h"
#include "gguf.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static void die(const char *msg, const char *arg) {
    fprintf(stderr, "merge-lora: %s%s%s\n", msg, arg ? " " : "", arg ? arg : "");
    exit(1);
}

static void read_at(FILE *f, uint64_t offset, void *buf, size_t n) {
    if (fseeko(f, (off_t)offset, SEEK_SET) || fread(buf, 1, n, f) != n) die("read failed", NULL);
}

static void write_at(FILE *f, uint64_t offset, const void *buf, size_t n) {
    if (fseeko(f, (off_t)offset, SEEK_SET) || fwrite(buf, 1, n, f) != n) die("write failed", NULL);
}

// Adapter tensor as float32, row-major with ne0 values per row.
static float *adapter_f32(struct ggml_context *ctx, const char *name, int64_t *ne0, int64_t *ne1) {
    struct ggml_tensor *t = ggml_get_tensor(ctx, name);
    if (!t) return NULL;
    *ne0 = t->ne[0];
    *ne1 = t->ne[1];
    int64_t n = t->ne[0] * t->ne[1];
    float *out = malloc(n * sizeof(float));
    if (!out) die("out of memory", NULL);
    if (t->type == GGML_TYPE_F32) {
        memcpy(out, t->data, n * sizeof(float));
    } else {
        const struct ggml_type_traits *tr = ggml_get_type_traits(t->type);
        if (!tr->to_float) die("unsupported adapter tensor type in", name);
        for (int64_t r = 0; r < t->ne[1]; ++r)
            tr->to_float((const char *)t->data + r * t->nb[1], out + r * t->ne[0], t->ne[0]);
    }
    return out;
}

int main(int argc, char **argv) {
    const char *base_path = NULL, *adapter_path = NULL, *out_path = NULL;
    float user_scale = 1.0f;
    int dry_run = 0;
    const char *only = NULL;
    int changed_only = 0;
    enum ggml_type merged_type = GGML_TYPE_COUNT;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--scale") && i + 1 < argc) user_scale = strtof(argv[++i], NULL);
        else if (!strcmp(argv[i], "--dry-run")) dry_run = 1;
        else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--changed-only")) changed_only = 1;
        else if (!strcmp(argv[i], "--merged-type") && i + 1 < argc) {
            const char *want = argv[++i];
            for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                const char *tn = ggml_type_name((enum ggml_type)t);
                if (tn && !strcasecmp(tn, want)) merged_type = (enum ggml_type)t;
            }
            if (merged_type == GGML_TYPE_COUNT) die("unknown type", want);
        }
        else if (!base_path) base_path = argv[i];
        else if (!adapter_path) adapter_path = argv[i];
        else if (!out_path) out_path = argv[i];
        else die("unexpected argument", argv[i]);
    }
    if (!base_path || !adapter_path || (!out_path && !dry_run))
        die("usage: merge-lora BASE.gguf ADAPTER.gguf OUT.gguf [--scale S] [--merged-type TYPE] [--only SUBSTRING] [--changed-only] [--dry-run]", NULL);

    struct ggml_context *base_meta = NULL, *adapter_ctx = NULL;
    struct gguf_context *base = gguf_init_from_file(base_path,
        (struct gguf_init_params){.no_alloc = true, .ctx = &base_meta});
    if (!base) die("cannot read", base_path);
    struct gguf_context *adapter = gguf_init_from_file(adapter_path,
        (struct gguf_init_params){.no_alloc = false, .ctx = &adapter_ctx});
    if (!adapter) die("cannot read", adapter_path);

    int64_t alpha_key = gguf_find_key(adapter, "adapter.lora.alpha");
    float alpha = alpha_key >= 0 ? gguf_get_val_f32(adapter, alpha_key) : 0.0f;

    struct gguf_context *out = gguf_init_empty();
    gguf_set_kv(out, base);
    int64_t n_tensors = gguf_get_n_tensors(base);

    // Decide which tensors change, and in which type they are written.
    enum ggml_type *target = malloc(n_tensors * sizeof *target);
    int64_t size_change = 0;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *name = gguf_get_tensor_name(base, i);
        struct ggml_tensor *t = ggml_get_tensor(base_meta, name);
        target[i] = GGML_TYPE_COUNT;  // unchanged
        if (only && !strstr(name, only)) continue;  // --only: leave other tensors byte for byte
        char key[GGML_MAX_NAME + 16];
        snprintf(key, sizeof key, "%s.lora_a", name);
        struct ggml_tensor *a = ggml_get_tensor(adapter_ctx, key);
        snprintf(key, sizeof key, "%s.lora_b", name);
        struct ggml_tensor *b = ggml_get_tensor(adapter_ctx, key);
        if (!a || !b) continue;
        int nonzero = 0;
        for (int which = 0; which < 2; ++which) {
            struct ggml_tensor *x = which ? b : a;
            int any = 0;
            for (size_t j = 0; j < ggml_nbytes(x) && !any; ++j) any = ((const unsigned char *)x->data)[j] != 0;
            nonzero += any;
        }
        if (nonzero < 2) { target[i] = GGML_TYPE_F32; continue; }  // marker: zero change
        enum ggml_type type = t->type;
        if (merged_type != GGML_TYPE_COUNT &&
            ggml_type_size(type) * 8.0 / ggml_blck_size(type) < ggml_type_size(merged_type) * 8.0 / ggml_blck_size(merged_type) &&
            t->ne[0] % ggml_blck_size(merged_type) == 0)
            type = merged_type;
        target[i] = type;
    }
    // --changed-only writes an overlay: just the tensors the adapter changes (for citron --heretic).
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *name = gguf_get_tensor_name(base, i);
        struct ggml_tensor *t = ggml_get_tensor(base_meta, name);
        int changed = target[i] != GGML_TYPE_COUNT && target[i] != GGML_TYPE_F32;
        if (changed_only && !changed) continue;
        gguf_add_tensor(out, t);
        if (changed && target[i] != t->type) {
            size_change += (int64_t)ggml_row_size(target[i], t->ne[0]) * t->ne[1] - (int64_t)ggml_nbytes(t);
            gguf_set_tensor_type(out, name, target[i]);
        }
    }

    FILE *in = fopen(base_path, "rb");
    if (!in) die("cannot open", base_path);
    FILE *dst = NULL;
    uint64_t out_data = 0;
    if (!dry_run) {
        dst = fopen(out_path, "wb");
        if (!dst) die("cannot create", out_path);
        size_t meta_size = gguf_get_meta_size(out);
        void *meta = malloc(meta_size);
        gguf_get_meta_data(out, meta);
        write_at(dst, 0, meta, meta_size);
        free(meta);
        out_data = meta_size;
    }

    uint64_t in_data = gguf_get_data_offset(base);
    int merged = 0, adapter_pairs = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(adapter); ++i)
        if (strstr(gguf_get_tensor_name(adapter, i), ".lora_a")) ++adapter_pairs;

    printf("%-34s %-7s %10s %8s %8s\n", "tensor", "type", "|D|/|W|", "kept", "noise");
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char *name = gguf_get_tensor_name(base, i);
        struct ggml_tensor *t = ggml_get_tensor(base_meta, name);
        int64_t out_index = gguf_find_tensor(out, name);
        if (out_index < 0) {  // not in an overlay: still count unchanged pairs
            if (target[i] == GGML_TYPE_F32) ++merged;
            continue;
        }
        size_t bytes = gguf_get_tensor_size(base, i);
        void *data = malloc(bytes);
        if (!data) die("out of memory", NULL);
        read_at(in, in_data + gguf_get_tensor_offset(base, i), data, bytes);

        char key_a[GGML_MAX_NAME + 16], key_b[GGML_MAX_NAME + 16];
        snprintf(key_a, sizeof key_a, "%s.lora_a", name);
        snprintf(key_b, sizeof key_b, "%s.lora_b", name);
        int64_t a0, a1, b0, b1;
        float *A = NULL, *B = NULL;
        if (target[i] == GGML_TYPE_F32) {
            printf("%-34s %-7s %10s %8s %8s\n", name, ggml_type_name(t->type), "0", "-", "-");
            ++merged;
        } else if (target[i] != GGML_TYPE_COUNT) {
            A = adapter_f32(adapter_ctx, key_a, &a0, &a1);
            B = adapter_f32(adapter_ctx, key_b, &b0, &b1);
        }
        if (A && B) {
            int64_t in_dim = t->ne[0], out_dim = t->ne[1], rank = a1;
            if (t->ne[2] != 1 || a0 != in_dim || b0 != rank || b1 != out_dim) die("adapter shape mismatch for", name);
            float scale = user_scale * (alpha > 0 ? alpha / (float)rank : 1.0f);
            const struct ggml_type_traits *tr = ggml_get_type_traits(t->type);
            if (!tr->to_float) die("cannot dequantize", name);
            if (ggml_quantize_requires_imatrix(t->type)) die("type needs an importance matrix:", ggml_type_name(t->type));
            int64_t n = in_dim * out_dim;
            float *w = malloc(n * sizeof(float)), *q = malloc(n * sizeof(float)), *d = malloc(n * sizeof(float));
            if (!w || !q || !d) die("out of memory", NULL);
            for (int64_t r = 0; r < out_dim; ++r)
                tr->to_float((const char *)data + r * t->nb[1], w + r * in_dim, in_dim);
            // D[o][i] = scale * sum_k B[o][k] * A[k][i]
            #pragma omp parallel for schedule(static)
            for (int64_t o = 0; o < out_dim; ++o) {
                float *drow = d + o * in_dim;
                memset(drow, 0, in_dim * sizeof(float));
                for (int64_t k = 0; k < rank; ++k) {
                    float bk = scale * B[o * rank + k];
                    const float *arow = A + k * in_dim;
                    for (int64_t c = 0; c < in_dim; ++c) drow[c] += bk * arow[c];
                }
            }
            for (int64_t j = 0; j < n; ++j) q[j] = w[j] + d[j];
            enum ggml_type type = target[i];
            size_t row = ggml_row_size(type, in_dim);
            bytes = row * out_dim;
            free(data);
            data = malloc(bytes);
            if (!data) die("out of memory", NULL);
            size_t written = ggml_quantize_chunk(type, q, data, 0, out_dim, in_dim, NULL);
            if (written != bytes) die("requantized size differs for", name);
            // Fidelity of the applied change.
            const struct ggml_type_traits *out_tr = ggml_get_type_traits(type);
            for (int64_t r = 0; r < out_dim; ++r)
                out_tr->to_float((const char *)data + r * row, q + r * in_dim, in_dim);
            double dd = 0, ww = 0, dot = 0, err = 0;
            for (int64_t j = 0; j < n; ++j) {
                double applied = (double)q[j] - w[j];
                dd += (double)d[j] * d[j];
                ww += (double)w[j] * w[j];
                dot += applied * d[j];
                err += (applied - d[j]) * (applied - d[j]);
            }
            char types[32];
            snprintf(types, sizeof types, "%s%s%s", ggml_type_name(t->type), type == t->type ? "" : ">", type == t->type ? "" : ggml_type_name(type));
            printf("%-34s %-7s %10.5f %8.3f %8.3f\n", name, types,
                   sqrt(dd / ww), dot / dd, sqrt(err / dd));
            free(w); free(q); free(d);
            ++merged;
        }
        free(A); free(B);
        if (!dry_run) write_at(dst, out_data + gguf_get_tensor_offset(out, out_index), data, bytes);
        free(data);
    }
    fclose(in);
    if (dst && fclose(dst)) die("write failed", NULL);
    printf("merged %d of %d adapter pairs into %s; size change %+.1f MiB\n", merged, adapter_pairs,
           dry_run ? "(dry run)" : out_path, size_change / 1048576.0);
    free(target);
    if (merged != adapter_pairs) {
        fprintf(stderr, "merge-lora: %d adapter pairs had no tensor in this shard\n", adapter_pairs - merged);
        return 2;
    }
    return 0;
}
