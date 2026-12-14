#include "private_words.glsl"

// A 256-channel K or V head stores its codes followed by eight FP16 scales,
// one per 32 channels. Q8 heads hold 64 words of signed 8-bit codes (68 words
// in all); Q4 heads hold 32 words of signed 4-bit codes (36 words). Constants
// 8 and 9 select Q4 for K and for V; the default keeps both in Q8.
layout(constant_id=8) const uint KV_K4=0u;
layout(constant_id=9) const uint KV_V4=0u;
const uint Q8_HEAD_WORDS = 68u;
const uint Q4_HEAD_WORDS = 36u;
#define K_HEAD_WORDS (KV_K4!=0u ? Q4_HEAD_WORDS : Q8_HEAD_WORDS)
#define V_HEAD_WORDS (KV_V4!=0u ? Q4_HEAD_WORDS : Q8_HEAD_WORDS)
#define K_Q4 (KV_K4!=0u)
#define V_Q4 (KV_V4!=0u)

uint kv_scale_offset(bool q4) { return q4 ? 32u : 64u; }

float kv_scale(uint head,uint block,bool q4) {
    return unpackHalf2x16(private_words[head+kv_scale_offset(q4)+block/2])[block%2];
}

int kv_code(uint head,uint channel,bool q4) {
    if(q4) return bitfieldExtract(int(private_words[head+channel/8]),int(channel%8)*4,4);
    return bitfieldExtract(int(private_words[head+channel/4]),int(channel%4)*8,8);
}

float kv_value(uint head,uint channel,bool q4) {
    return kv_scale(head,channel/32,q4)*float(kv_code(head,channel,q4));
}
