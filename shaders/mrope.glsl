#ifndef MROPE_GLSL
#define MROPE_GLSL
// Interleaved M-RoPE (Qwen3-VL and later): rotary pair j takes its position
// from the time, height or width axis by j % 3 within the packed section
// sizes (8 bits each). Text tokens carry equal positions on all three axes.
// sections == 0 means a single position word at `at`.
uint mrope_position(uint at, uint sections, uint pair) {
    if(sections==0) return w[at];
    uint st=sections&255u, sh=(sections>>8)&255u, sw=(sections>>16)&255u;
    uint sector=pair%(st+sh+sw);
    if(sector%3u==1u && sector<3u*sh) return w[at+1];
    if(sector%3u==2u && sector<3u*sw) return w[at+2];
    return w[at];
}
#endif
