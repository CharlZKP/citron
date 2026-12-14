#include "bindings.h"
#undef DEPRECATED
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Image input through llama.cpp's mtmd on the CPU: decode the file, run the
// vision encoder and projector, and hand Ruby one embedding row per image
// token together with each token's 2-D offset for M-RoPE.

static VALUE vision_class;

static void free_context(void *ptr) {
    mtmd_context **ctx = ptr;
    if (*ctx) mtmd_free(*ctx);
    xfree(ptr);
}
static const rb_data_type_t context_type = {
    "Citron::Vision::Context", {NULL, free_context}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static mtmd_context *context(VALUE value) {
    mtmd_context **ptr;
    TypedData_Get_Struct(value, mtmd_context *, &context_type, ptr);
    if (!*ptr) rb_raise(rb_eIOError, "vision encoder is closed");
    return *ptr;
}

// mtmd prints every tensor while loading; keep warnings and errors only
// (CITRON_LLAMA_LOG=1 shows everything, as for the vocabulary).
static enum ggml_log_level last_level = GGML_LOG_LEVEL_INFO;
static void quiet_log(enum ggml_log_level level, const char *text, void *data) {
    (void) data;
    if (level != GGML_LOG_LEVEL_CONT) last_level = level;
    if (last_level == GGML_LOG_LEVEL_WARN || last_level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

static VALUE vision_open(VALUE self, VALUE path, VALUE vocab, VALUE threads) {
    (void) self;
    const char *verbose = getenv("CITRON_LLAMA_LOG");
    if (!verbose || strcmp(verbose, "1") != 0) mtmd_helper_log_set(quiet_log, NULL);
    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.print_timings = false;
    params.warmup = false;
    params.n_threads = NUM2INT(threads);
    mtmd_context **ctx;
    VALUE result = TypedData_Make_Struct(vision_class, mtmd_context *, &context_type, ctx);
    *ctx = mtmd_init_from_file(StringValueCStr(path), citron_vocab_model(vocab), params);
    if (!*ctx) rb_raise(rb_eIOError, "could not open the vision projector");
    if (!mtmd_support_vision(*ctx)) rb_raise(rb_eArgError, "the projector has no vision encoder");
    if (!mtmd_decode_use_mrope(*ctx)) rb_raise(rb_eArgError, "expected an M-RoPE vision projector");
    return result;
}

static VALUE vision_close(VALUE self, VALUE value) {
    (void) self;
    mtmd_context **ptr;
    TypedData_Get_Struct(value, mtmd_context *, &context_type, ptr);
    if (*ptr) mtmd_free(*ptr);
    *ptr = NULL;
    return Qnil;
}

struct encode_job {
    mtmd_context *ctx;
    const unsigned char *data;
    size_t size;
    int width;
    int status;
    size_t tokens;
    int32_t n_pos;
    float *rows;
    int32_t *offsets;
};

// Runs without the GVL so the server keeps answering while the CPU encodes.
static void *encode_without_gvl(void *arg) {
    struct encode_job *job = arg;
    struct mtmd_helper_bitmap_wrapper image =
        mtmd_helper_bitmap_init_from_buf(job->ctx, job->data, job->size, false, mtmd_helper_init_opt_default());
    if (!image.bitmap) { job->status = 1; return NULL; }
    mtmd_input_chunks *chunks = mtmd_input_chunks_init();
    const char *marker = mtmd_default_marker();
    mtmd_input_text text = {marker, strlen(marker), false, true};
    const mtmd_bitmap *bitmaps[1] = {image.bitmap};
    if (mtmd_tokenize(job->ctx, chunks, &text, bitmaps, 1) != 0) job->status = 2;
    const mtmd_input_chunk *found = NULL;
    for (size_t i = 0; !job->status && i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_IMAGE) found = chunk;
    }
    if (!job->status && !found) job->status = 3;
    if (!job->status && mtmd_encode_chunk(job->ctx, found) != 0) job->status = 4;
    if (!job->status) {
        const mtmd_image_tokens *tokens = mtmd_input_chunk_get_tokens_image(found);
        job->tokens = mtmd_input_chunk_get_n_tokens(found);
        job->n_pos = mtmd_input_chunk_get_n_pos(found);
        size_t bytes = job->tokens * (size_t) job->width * sizeof(float);
        job->rows = malloc(bytes);
        job->offsets = malloc(job->tokens * 2 * sizeof(int32_t));
        if (!job->rows || !job->offsets) {
            job->status = 5;
        } else {
            memcpy(job->rows, mtmd_get_output_embd(job->ctx), bytes);
            for (size_t i = 0; i < job->tokens; i++) {
                struct mtmd_decoder_pos pos = mtmd_image_tokens_get_decoder_pos(tokens, 0, i);
                job->offsets[2*i] = pos.y;
                job->offsets[2*i+1] = pos.x;
            }
        }
    }
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(image.bitmap);
    if (image.video_ctx) mtmd_helper_video_free(image.video_ctx);
    return NULL;
}

// Returns [rows (float32, tokens x width), offsets (int32 pairs: row, column), n_pos].
static VALUE vision_encode(VALUE self, VALUE handle, VALUE bytes, VALUE width) {
    (void) self;
    StringValue(bytes);
    struct encode_job job = {context(handle), (const unsigned char *) RSTRING_PTR(bytes), (size_t) RSTRING_LEN(bytes),
                             NUM2INT(width), 0, 0, 0, NULL, NULL};
    VALUE keep = rb_str_new_frozen(bytes);
    job.data = (const unsigned char *) RSTRING_PTR(keep);
    rb_thread_call_without_gvl(encode_without_gvl, &job, RUBY_UBF_IO, NULL);
    RB_GC_GUARD(keep);
    if (job.status) {
        free(job.rows);
        free(job.offsets);
        static const char *reasons[] = {"", "could not decode the image", "could not preprocess the image",
                                        "the projector produced no image tokens", "the vision encoder failed",
                                        "out of memory"};
        rb_raise(rb_eArgError, "%s", reasons[job.status]);
    }
    VALUE rows = rb_str_new((const char *) job.rows, (long) (job.tokens * (size_t) job.width * sizeof(float)));
    VALUE offsets = rb_str_new((const char *) job.offsets, (long) (job.tokens * 2 * sizeof(int32_t)));
    free(job.rows);
    free(job.offsets);
    return rb_ary_new_from_args(3, rows, offsets, INT2NUM(job.n_pos));
}

void citron_init_vision(VALUE citron) {
    VALUE mod = rb_define_module_under(citron, "Vision");
    vision_class = rb_define_class_under(mod, "Context", rb_cObject);
    rb_undef_alloc_func(vision_class);
    rb_define_singleton_method(mod, "open_native", vision_open, 3);
    rb_define_singleton_method(mod, "close_native", vision_close, 1);
    rb_define_singleton_method(mod, "encode_native", vision_encode, 3);
}
