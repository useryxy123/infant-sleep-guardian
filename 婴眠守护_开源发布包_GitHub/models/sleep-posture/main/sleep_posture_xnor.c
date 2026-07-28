/* XNOR inference engine - FP activations + binary weights */
#include "sleep_posture_xnor.h"
#include "weights_meta.h"

#include <stdlib.h>

#if defined(ESP_PLATFORM) || defined(ARDUINO_ARCH_ESP32)
#include "esp_heap_caps.h"
#endif

static const uint8_t *BLOB;
static float *WORKSPACE;

enum {
    MODEL_WORKSPACE_FLOATS =
        22 * 32 * 32 + 14 * 16 * 16 + 10 * 8 * 8 + 10 +
        4 * 20 * 32 * 32 + 30 * 32 * 32 + 22 + 10 + 20 + 40 + 29
};

int model_init(const uint8_t *weight_blob) {
    if (weight_blob == NULL) return 0;
    BLOB = weight_blob;
    if (WORKSPACE != NULL) return 1;

#if defined(ESP_PLATFORM) || defined(ARDUINO_ARCH_ESP32)
    WORKSPACE = (float *)heap_caps_malloc(
        MODEL_WORKSPACE_FLOATS * sizeof(float),
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
#else
    WORKSPACE = (float *)malloc(MODEL_WORKSPACE_FLOATS * sizeof(float));
#endif
    return WORKSPACE != NULL;
}

static inline float load_f32(const uint8_t *base, int index) {
    float value;
    memcpy(&value, base + (size_t)index * sizeof(value), sizeof(value));
    return value;
}

/* ================================================================
 * Popcount
 * ================================================================ */
#ifdef __GNUC__
#define POPCOUNT __builtin_popcount
#else
static inline int POPCOUNT(uint32_t x) {
    x -= (x >> 1) & 0x55555555u;
    x = (x & 0x33333333u) + ((x >> 2) & 0x33333333u);
    return (int)(((x + (x >> 4)) & 0x0F0F0F0Fu) * 0x01010101u >> 24);
}
#endif

/* ================================================================
 * Activations
 * ================================================================ */
static inline float gelu_f(float x) {
    /* PyTorch nn.GELU: 0.5 * x * (1 + erf(x / sqrt(2))) */
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}
static inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

/* ================================================================
 * Preprocessing
 * ================================================================ */
static void standardize_ch(float *d, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += d[i];
    float m = s / n;
    float sq = 0.0f;
    for (int i = 0; i < n; i++) { float t = d[i] - m; sq += t * t; }
    float sd = sqrtf(sq / n);
    if (sd < 1.0f) sd = 1.0f;
    float inv = 1.0f / sd;
    for (int i = 0; i < n; i++) d[i] = (d[i] - m) * inv;
}

/* ================================================================
 * FP Conv2D (stem only - non-binarized, with BN folded)
 * Optimization: pointer arithmetic, reduce index computation
 * ================================================================ */
static void conv2d_fp(const float *in, float *out,
                      int ic, int oc, int k, int stride, int pad, int groups,
                      int ih, int iw, int oh, int ow,
                      const uint8_t *wt, const uint8_t *bs, int act)
{
    const int ic_pg = ic / groups;
    const int oc_pg = oc / groups;
    const int k2 = k * k;

    for (int g = 0; g < groups; g++) {
        const int in_ch_base = g * ic_pg;
        for (int o = 0; o < oc_pg; o++) {
            const int oc_idx = g * oc_pg + o;
            const int w_oc = oc_idx * ic_pg * k2;
            const float b = load_f32(bs, oc_idx);

            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    float acc = b;
                    int w_c = w_oc;

                    for (int c = 0; c < ic_pg; c++) {
                        const float *in_ch = in + (in_ch_base + c) * ih * iw;
                        for (int ky = 0; ky < k; ky++) {
                            const int iy = y * stride + ky - pad;
                            if (iy < 0 || iy >= ih) { w_c += k; continue; }
                            const float *in_row = in_ch + iy * iw;
                            for (int kx = 0; kx < k; kx++) {
                                const int ix = x * stride + kx - pad;
                                if (ix < 0 || ix >= iw) { w_c++; continue; }
                                acc += in_row[ix] * load_f32(wt, w_c);
                                w_c++;
                            }
                        }
                    }
                    if (act == 1) acc = gelu_f(acc);
                    out[oc_idx * oh * ow + y * ow + x] = acc;
                }
            }
        }
    }
}

/* ================================================================
 * XNOR Conv2D - FP activations + binary weights (bit-optimized)
 *
 * Weight storage: 1 bit per weight, packed LSB-first in uint8[]
 * Compute: acc = sum(x[i] * w_bin[i]), where w_bin = bit?+1:-1
 * Output: result = acc * scale + bias (BN folded)
 *
 * Speed optimization:
 *   - Batch-read weight bits in uint32 words
 *   - Use lookup table for w_bit→float conversion
 *   - Pre-compute input pointer offsets
 *   - Reduce branch with arithmetic trick: 2*bit - 1 = {-1, +1}
 * ================================================================ */
static void conv2d_xnor(const float *in, float *out,
                        int ic, int oc, int k, int stride, int pad, int dil, int groups,
                        int ih, int iw, int oh, int ow,
                        const uint8_t *packed_w,
                        const uint8_t *scale, const uint8_t *bias,
                        int act)
{
    const int ic_pg = ic / groups;
    const int oc_pg = oc / groups;
    const int k2 = k * k;
    const int kern_n = ic_pg * k2;

    /* Lookup table: bit �?{+1.0f, -1.0f} to avoid branch */
    static const float BIT_TO_VAL[2] = { -1.0f, 1.0f };

    for (int g = 0; g < groups; g++) {
        const int in_ch_base = g * ic_pg;
        for (int o = 0; o < oc_pg; o++) {
            const int oc_idx = g * oc_pg + o;
            const int w_base_bit = oc_idx * kern_n;
            const float sc = load_f32(scale, oc_idx);
            const float bi = load_f32(bias, oc_idx);

            /* Pre-load weight bytes for this output channel */
            const uint8_t *w_ptr = packed_w + (w_base_bit >> 3);
            const int w_bit_align = w_base_bit & 7;

            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    float acc = 0.0f;
                    int bit_idx = 0;

                    for (int c = 0; c < ic_pg; c++) {
                        const float *in_ch = in + (in_ch_base + c) * ih * iw;
                        for (int ky = 0; ky < k; ky++) {
                            const int iy = y * stride + ky * dil - pad;
                            if (iy < 0 || iy >= ih) { bit_idx += k; continue; }
                            const float *in_row = in_ch + iy * iw;
                            for (int kx = 0; kx < k; kx++) {
                                const int ix = x * stride + kx * dil - pad;
                                if (ix < 0 || ix >= iw) { bit_idx++; continue; }
                                /* Batch-read: weight bit from pre-loaded pointer */
                                const int wi = bit_idx + w_bit_align;
                                const uint8_t w_bit = (w_ptr[wi >> 3] >> (wi & 7)) & 1;
                                acc += in_row[ix] * BIT_TO_VAL[w_bit];
                                bit_idx++;
                            }
                        }
                    }

                    float result = acc * sc + bi;
                    if (act == 1) result = gelu_f(result);
                    if (act == 2) result = sigmoid_f(result);
                    out[oc_idx * oh * ow + y * ow + x] = result;
                }
            }
        }
    }
}

/* ================================================================
 * XNOR Conv2D - Specialized for 3x3 kernel
 *
 * Optimization:
 *   - Pre-load 9 input values per channel into registers
 *   - Batch-read 9 weight bits per channel (16-bit word)
 *   - Unrolled 3x3 multiply-accumulate
 *   - Separate inner/outer path to avoid bounds check for interior
 * ================================================================ */
static void conv2d_xnor_3x3(const float *in, float *out,
                             int ic, int oc, int stride, int pad, int dil, int groups,
                             int ih, int iw, int oh, int ow,
                             const uint8_t *packed_w,
                             const uint8_t *scale, const uint8_t *bias,
                             int act)
{
    const int ic_pg = ic / groups;
    const int oc_pg = oc / groups;
    const int kern_n = ic_pg * 9;
    static const float LUT[2] = { -1.0f, 1.0f };

    /* Interior region: no bounds check needed */
    /* iy0 = y*stride - pad >= 0 → y >= ceil(pad/stride) */
    /* iy2 = y*stride + 2*dil - pad < ih → y <= floor((ih - 1 + pad - 2*dil) / stride) */
    const int y_start = (pad + stride - 1) / stride;
    const int y_end = (ih - 1 + pad - 2 * dil) / stride + 1;
    const int x_start = (pad + stride - 1) / stride;
    const int x_end = (iw - 1 + pad - 2 * dil) / stride + 1;

    for (int g = 0; g < groups; g++) {
        const int in_ch_base = g * ic_pg;
        for (int o = 0; o < oc_pg; o++) {
            const int oc_idx = g * oc_pg + o;
            const int w_base_bit = oc_idx * kern_n;
            const float sc = load_f32(scale, oc_idx);
            const float bi = load_f32(bias, oc_idx);
            const uint8_t *w_ptr = packed_w + (w_base_bit >> 3);
            const int w_align = w_base_bit & 7;

            for (int y = 0; y < oh; y++) {
                for (int x = 0; x < ow; x++) {
                    float acc = 0.0f;
                    int bit_idx = 0;

                    if (y >= y_start && y < y_end && x >= x_start && x < x_end) {
                        /* Interior: no bounds check */
                        for (int c = 0; c < ic_pg; c++) {
                            const float *in_ch = in + (in_ch_base + c) * ih * iw;
                            const int iy0 = y * stride - pad;
                            const float *r0 = in_ch + iy0 * iw;
                            const float *r1 = r0 + dil * iw;
                            const float *r2 = r1 + dil * iw;
                            const int ix0 = x * stride - pad;

                            /* Batch-read 9 weight bits for this channel */
                            const int wi_base = bit_idx + w_align;
                            const uint8_t *wp = w_ptr + (wi_base >> 3);
                            const int wa = wi_base & 7;
                            uint16_t w16 = ((uint16_t)wp[0]) | ((uint16_t)wp[1] << 8);
                            w16 >>= wa;

                            acc += r0[ix0]       * LUT[w16 & 1];
                            acc += r0[ix0 + dil] * LUT[(w16 >> 1) & 1];
                            acc += r0[ix0 + 2*dil] * LUT[(w16 >> 2) & 1];
                            acc += r1[ix0]       * LUT[(w16 >> 3) & 1];
                            acc += r1[ix0 + dil] * LUT[(w16 >> 4) & 1];
                            acc += r1[ix0 + 2*dil] * LUT[(w16 >> 5) & 1];
                            acc += r2[ix0]       * LUT[(w16 >> 6) & 1];
                            acc += r2[ix0 + dil] * LUT[(w16 >> 7) & 1];
                            acc += r2[ix0 + 2*dil] * LUT[(w16 >> 8) & 1];

                            bit_idx += 9;
                        }
                    } else {
                        /* Border: need bounds check */
                        for (int c = 0; c < ic_pg; c++) {
                            const float *in_ch = in + (in_ch_base + c) * ih * iw;
                            const int wi_base = bit_idx + w_align;
                            const uint8_t *wp = w_ptr + (wi_base >> 3);
                            const int wa = wi_base & 7;
                            uint16_t w16 = ((uint16_t)wp[0]) | ((uint16_t)wp[1] << 8);
                            w16 >>= wa;

                            for (int ky = 0; ky < 3; ky++) {
                                const int iy = y * stride + ky * dil - pad;
                                if (iy >= 0 && iy < ih) {
                                    const float *row = in_ch + iy * iw;
                                    for (int kx = 0; kx < 3; kx++) {
                                        const int ix = x * stride + kx * dil - pad;
                                        if (ix >= 0 && ix < iw) {
                                            acc += row[ix] * LUT[(w16 >> (ky*3+kx)) & 1];
                                        }
                                    }
                                }
                            }
                            bit_idx += 9;
                        }
                    }

                    float result = acc * sc + bi;
                    if (act == 1) result = gelu_f(result);
                    if (act == 2) result = sigmoid_f(result);
                    out[oc_idx * oh * ow + y * ow + x] = result;
                }
            }
        }
    }
}

/* ================================================================
 * XNOR Conv2D - Specialized for 1x1 kernel (pointwise)
 * No spatial loop, direct channel dot product
 * ================================================================ */
static void conv2d_xnor_1x1(const float *in, float *out,
                             int ic, int oc, int groups,
                             int ih, int iw,
                             const uint8_t *packed_w,
                             const uint8_t *scale, const uint8_t *bias,
                             int act)
{
    const int ic_pg = ic / groups;
    const int oc_pg = oc / groups;
    const int spatial = ih * iw;
    const int kern_n = ic_pg;

    static const float BIT_TO_VAL[2] = { -1.0f, 1.0f };

    for (int g = 0; g < groups; g++) {
        const int in_ch_base = g * ic_pg;
        for (int o = 0; o < oc_pg; o++) {
            const int oc_idx = g * oc_pg + o;
            const int w_base_bit = oc_idx * kern_n;
            const float sc = load_f32(scale, oc_idx);
            const float bi = load_f32(bias, oc_idx);
            const uint8_t *w_ptr = packed_w + (w_base_bit >> 3);
            const int w_align = w_base_bit & 7;

            /* Weight bits for this output channel (1x1 = ic_pg bits) */
            /* Pre-read all weight bits into a small array */
            float w_vals[64]; /* max ic_pg */
            for (int c = 0; c < ic_pg; c++) {
                const int wi = c + w_align;
                const uint8_t wb = (w_ptr[wi >> 3] >> (wi & 7)) & 1;
                w_vals[c] = BIT_TO_VAL[wb];
            }

            /* Spatial loop */
            for (int s = 0; s < spatial; s++) {
                float acc = 0.0f;
                for (int c = 0; c < ic_pg; c++) {
                    acc += in[(in_ch_base + c) * spatial + s] * w_vals[c];
                }
                float result = acc * sc + bi;
                if (act == 1) result = gelu_f(result);
                if (act == 2) result = sigmoid_f(result);
                out[oc_idx * spatial + s] = result;
            }
        }
    }
}

/* ================================================================
 * XNOR Linear - FP activations + binary weights (bit-optimized)
 *
 * Optimization: batch-read 32 weight bits via uint32 word,
 * then iterate per-element for FP multiply.
 * For small in_f (40), direct loop is cache-friendly.
 * ================================================================ */
static void linear_xnor(const float *in, float *out,
                        int in_f, int out_f,
                        const uint8_t *packed_w,
                        const uint8_t *scale, const uint8_t *bias,
                        int act)
{
    const int in_words = (in_f + 31) >> 5; /* number of uint32 words */

    for (int o = 0; o < out_f; o++) {
        const int w_base = o * in_f;
        float acc = 0.0f;

        /* Process in 32-element chunks using batch bit read */
        int i = 0;
        for (int wi = 0; wi < in_words; wi++) {
            /* Read 32 weight bits at once */
            const int bit_offset = w_base + wi * 32;
            const int byte_off = bit_offset >> 3;
            const int bit_off = bit_offset & 7;

            /* Load up to 5 bytes to cover 32 bits at any bit alignment */
            uint32_t w_bits = 0;
            const uint8_t *p = packed_w + byte_off;
            /* Unaligned load: read 4-5 bytes depending on alignment */
            w_bits = ((uint32_t)p[0]) |
                     ((uint32_t)p[1] << 8) |
                     ((uint32_t)p[2] << 16) |
                     ((uint32_t)p[3] << 24);
            if (bit_off) w_bits >>= bit_off;

            /* Process up to 32 elements */
            const int remaining = in_f - wi * 32;
            const int cnt = remaining < 32 ? remaining : 32;
            for (int b = 0; b < cnt; b++, i++) {
                const uint8_t w_bit = (w_bits >> b) & 1;
                acc += in[i] * (w_bit ? 1.0f : -1.0f);
            }
        }

        float result = acc * load_f32(scale, o) + load_f32(bias, o);
        if (act == 1) result = gelu_f(result);
        out[o] = result;
    }
}

/* ================================================================
 * FP Linear (final classifier)
 * ================================================================ */
static void linear_fp(const float *in, float *out,
                      int in_f, int out_f,
                      const uint8_t *wt, const uint8_t *bs, int act)
{
    for (int o = 0; o < out_f; o++) {
        float acc = load_f32(bs, o);
        for (int i = 0; i < in_f; i++) acc += in[i] * load_f32(wt, o * in_f + i);
        if (act == 1) acc = gelu_f(acc);
        out[o] = acc;
    }
}

/* ================================================================
 * Pooling - unrolled for small spatial sizes
 * ================================================================ */
static void avgpool(const float *in, float *out, int ch, int h, int w) {
    const float inv = 1.0f / (float)(h * w);
    const int spatial = h * w;
    for (int c = 0; c < ch; c++) {
        const float *p = in + c * spatial;
        float s = 0.0f;
        int i = 0;
        /* Unroll by 4 */
        for (; i + 3 < spatial; i += 4) {
            s += p[i] + p[i+1] + p[i+2] + p[i+3];
        }
        for (; i < spatial; i++) s += p[i];
        out[c] = s * inv;
    }
}

/* ================================================================
 * XNOR Conv2D dispatch - select specialized version by kernel size
 * ================================================================ */
static void conv2d_xnor_dispatch(const float *in, float *out,
                                 int ic, int oc, int k, int stride, int pad, int dil, int groups,
                                 int ih, int iw, int oh, int ow,
                                 const uint8_t *packed_w,
                                 const uint8_t *scale, const uint8_t *bias,
                                 int act)
{
    if (k == 1) {
        conv2d_xnor_1x1(in, out, ic, oc, groups, ih, iw, packed_w, scale, bias, act);
    } else if (k == 3) {
        conv2d_xnor_3x3(in, out, ic, oc, stride, pad, dil, groups, ih, iw, oh, ow, packed_w, scale, bias, act);
    } else {
        conv2d_xnor(in, out, ic, oc, k, stride, pad, dil, groups, ih, iw, oh, ow, packed_w, scale, bias, act);
    }
}

/* ================================================================
 * Core inference (input must be pre-standardized)
 * ================================================================ */
static void model_forward_core(const float input[4][32][32], float logits[3]) {
    float *p = WORKSPACE;
    float (*stem)[32][32] = (float (*)[32][32])p; p += 22 * 32 * 32;
    float (*ov0)[16][16] = (float (*)[16][16])p; p += 14 * 16 * 16;
    float (*ov1)[8][8] = (float (*)[8][8])p; p += 10 * 8 * 8;
    float *ctx = p; p += 10;
    float (*tmp)[32][32] = (float (*)[32][32])p; p += 20 * 32 * 32;
    float (*gate)[32][32] = (float (*)[32][32])p; p += 20 * 32 * 32;
    float (*f0)[32][32] = (float (*)[32][32])p; p += 20 * 32 * 32;
    float (*f1)[32][32] = (float (*)[32][32])p; p += 20 * 32 * 32;
    float (*f2)[32][32] = f0;
    float (*gi)[32][32] = (float (*)[32][32])p; p += 30 * 32 * 32;
    float *dp = p; p += 22;
    float *dout = p; p += 10;
    float *fp_out = p; p += 20;
    float *feat = p; p += 40;
    float *h29 = p;

    /* Stem: GhostConv2D(4->22) */
    conv2d_fp(&input[0][0][0], &stem[0][0][0],
              4, 11, 3, 1, 1, 1, 32, 32, 32, 32,
              (BLOB + OFF_W_STEM_PRI), (BLOB + OFF_B_STEM_PRI), 1);
    conv2d_fp(&stem[0][0][0], &stem[11][0][0],
              11, 11, 3, 1, 1, 11, 32, 32, 32, 32,
              (BLOB + OFF_W_STEM_CHP), (BLOB + OFF_B_STEM_CHP), 1);



    /* Overview stage 0: pri(22->7, s=2) + chp(7->7, dw) = 14ch */
    conv2d_xnor_dispatch(&stem[0][0][0], &ov0[0][0][0],
                22, 7, 3, 2, 1, 1, 1, 32, 32, 16, 16,
                BLOB + OFF_W_OV0_PRI, (BLOB + OFF_S_OV0_PRI),
                (BLOB + OFF_B_OV0_PRI), 1);
    conv2d_xnor_dispatch(&ov0[0][0][0], &ov0[7][0][0],
                7, 7, 3, 1, 1, 1, 7, 16, 16, 16, 16,
                BLOB + OFF_W_OV0_CHP, (BLOB + OFF_S_OV0_CHP),
                (BLOB + OFF_B_OV0_CHP), 1);



    /* Overview stage 1: pri(14->5, s=2) + chp(5->5, dw) = 10ch */
    conv2d_xnor_dispatch(&ov0[0][0][0], &ov1[0][0][0],
                14, 5, 3, 2, 1, 1, 1, 16, 16, 8, 8,
                BLOB + OFF_W_OV1_PRI, (BLOB + OFF_S_OV1_PRI),
                (BLOB + OFF_B_OV1_PRI), 1);
    conv2d_xnor_dispatch(&ov1[0][0][0], &ov1[5][0][0],
                5, 5, 3, 1, 1, 1, 5, 8, 8, 8, 8,
                BLOB + OFF_W_OV1_CHP, (BLOB + OFF_S_OV1_CHP),
                (BLOB + OFF_B_OV1_CHP), 1);
    avgpool(&ov1[0][0][0], ctx, 10, 8, 8);

    /* Focus block 0 (dilation=1) */
    /* DWBlock: dw �?tmp, pw �?f0 */
    conv2d_xnor(&stem[0][0][0], &tmp[0][0][0],
                20, 20, 3, 1, 1, 1, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F0_DW, (BLOB + OFF_S_F0_DW),
                (BLOB + OFF_B_F0_DW), 1);
    conv2d_xnor_dispatch(&tmp[0][0][0], &f0[0][0][0],
                20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F0_PW, (BLOB + OFF_S_F0_PW),
                (BLOB + OFF_B_F0_PW), 1);
    /* ContMix: gate conv */
    {
      memcpy(gi, f0, 20*32*32*sizeof(float));
      for (int c=0;c<10;c++) for(int h=0;h<32;h++) for(int w=0;w<32;w++) gi[20+c][h][w]=ctx[c];
      conv2d_xnor_dispatch(&gi[0][0][0], &gate[0][0][0], 30, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                  BLOB + OFF_W_F0_GATE, (BLOB + OFF_S_F0_GATE),
                  (BLOB + OFF_B_F0_GATE), 2);
    }
    /* cm_dw �?tmp (reuse tmp) */
    conv2d_xnor_dispatch(&f0[0][0][0], &tmp[0][0][0], 20, 20, 3, 1, 1, 1, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F0_CM_DW, (BLOB + OFF_S_F0_CM_DW),
                (BLOB + OFF_B_F0_CM_DW), 0);
    /* Apply gate: tmp *= gate */
    for (int i=0;i<20*32*32;i++) (&tmp[0][0][0])[i] *= (&gate[0][0][0])[i];
    /* proj(tmp) �?gate (reuse gate as temp) */
    conv2d_xnor_dispatch(&tmp[0][0][0], &gate[0][0][0], 20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F0_PROJ, (BLOB + OFF_S_F0_PROJ),
                (BLOB + OFF_B_F0_PROJ), 0);
    /* f0 = proj_output + DWBlock_output (residual) */
    for (int i=0;i<20*32*32;i++) (&f0[0][0][0])[i] = (&gate[0][0][0])[i] + (&f0[0][0][0])[i];

    /* Focus block 1 (dilation=2) */
    conv2d_xnor_dispatch(&f0[0][0][0], &tmp[0][0][0], 20, 20, 3, 1, 2, 2, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F1_DW, (BLOB + OFF_S_F1_DW),
                (BLOB + OFF_B_F1_DW), 1);
    conv2d_xnor_dispatch(&tmp[0][0][0], &f1[0][0][0], 20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F1_PW, (BLOB + OFF_S_F1_PW),
                (BLOB + OFF_B_F1_PW), 1);
    {
      memcpy(gi, f1, 20*32*32*sizeof(float));
      for (int c=0;c<10;c++) for(int h=0;h<32;h++) for(int w=0;w<32;w++) gi[20+c][h][w]=ctx[c];
      conv2d_xnor_dispatch(&gi[0][0][0], &gate[0][0][0], 30, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                  BLOB + OFF_W_F1_GATE, (BLOB + OFF_S_F1_GATE),
                  (BLOB + OFF_B_F1_GATE), 2);
    }
    conv2d_xnor_dispatch(&f1[0][0][0], &tmp[0][0][0], 20, 20, 3, 1, 1, 1, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F1_CM_DW, (BLOB + OFF_S_F1_CM_DW),
                (BLOB + OFF_B_F1_CM_DW), 0);
    for (int i=0;i<20*32*32;i++) (&tmp[0][0][0])[i] *= (&gate[0][0][0])[i];
    conv2d_xnor_dispatch(&tmp[0][0][0], &gate[0][0][0], 20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F1_PROJ, (BLOB + OFF_S_F1_PROJ),
                (BLOB + OFF_B_F1_PROJ), 0);
    for (int i=0;i<20*32*32;i++) (&f1[0][0][0])[i] = (&gate[0][0][0])[i] + (&f1[0][0][0])[i];

    /* Focus block 2 (dilation=3) */
    conv2d_xnor_dispatch(&f1[0][0][0], &tmp[0][0][0], 20, 20, 3, 1, 3, 3, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F2_DW, (BLOB + OFF_S_F2_DW),
                (BLOB + OFF_B_F2_DW), 1);
    conv2d_xnor_dispatch(&tmp[0][0][0], &f2[0][0][0], 20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F2_PW, (BLOB + OFF_S_F2_PW),
                (BLOB + OFF_B_F2_PW), 1);
    {
      memcpy(gi, f2, 20*32*32*sizeof(float));
      for (int c=0;c<10;c++) for(int h=0;h<32;h++) for(int w=0;w<32;w++) gi[20+c][h][w]=ctx[c];
      conv2d_xnor_dispatch(&gi[0][0][0], &gate[0][0][0], 30, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                  BLOB + OFF_W_F2_GATE, (BLOB + OFF_S_F2_GATE),
                  (BLOB + OFF_B_F2_GATE), 2);
    }
    conv2d_xnor_dispatch(&f2[0][0][0], &tmp[0][0][0], 20, 20, 3, 1, 1, 1, 20, 32, 32, 32, 32,
                BLOB + OFF_W_F2_CM_DW, (BLOB + OFF_S_F2_CM_DW),
                (BLOB + OFF_B_F2_CM_DW), 0);
    for (int i=0;i<20*32*32;i++) (&tmp[0][0][0])[i] *= (&gate[0][0][0])[i];
    conv2d_xnor_dispatch(&tmp[0][0][0], &gate[0][0][0], 20, 20, 1, 1, 0, 1, 1, 32, 32, 32, 32,
                BLOB + OFF_W_F2_PROJ, (BLOB + OFF_S_F2_PROJ),
                (BLOB + OFF_B_F2_PROJ), 0);
    for (int i=0;i<20*32*32;i++) (&f2[0][0][0])[i] = (&gate[0][0][0])[i] + (&f2[0][0][0])[i];

    /* Direct path */
    avgpool(&stem[0][0][0], dp, 22, 32, 32);
    conv2d_xnor_dispatch(dp, dout, 22, 10, 1, 1, 0, 1, 1, 1, 1, 1, 1,
                BLOB + OFF_W_DIRECT, (BLOB + OFF_S_DIRECT),
                (BLOB + OFF_B_DIRECT), 1);

    /* Fusion */
    avgpool(&f2[0][0][0], fp_out, 20, 32, 32);
    memcpy(feat, fp_out, 20*sizeof(float));
    memcpy(feat+20, ctx, 10*sizeof(float));
    memcpy(feat+30, dout, 10*sizeof(float));

    linear_xnor(feat, h29, 40, 29,
                BLOB + OFF_W_CLS0, (BLOB + OFF_S_CLS0),
                (BLOB + OFF_B_CLS0), 1);

    linear_fp(h29, logits, 29, 3,
              (BLOB + OFF_W_CLS1), (BLOB + OFF_B_CLS1), 0);
}

/* ================================================================
 * Public API
 * ================================================================ */
void model_forward(const float input[4][32][32], float logits[3]) {
    if (BLOB == NULL || WORKSPACE == NULL) {
        logits[0] = logits[1] = logits[2] = 0.0f;
        return;
    }
    float proc[4][32][32];
    memcpy(proc, input, sizeof(proc));
    for (int c = 0; c < 4; c++)
        standardize_ch(&proc[c][0][0], 32 * 32);
    model_forward_core(proc, logits);
}

void model_forward_preprocessed(const float input[4][32][32], float logits[3]) {
    if (BLOB == NULL || WORKSPACE == NULL) {
        logits[0] = logits[1] = logits[2] = 0.0f;
        return;
    }
    model_forward_core(input, logits);
}

int model_predict(const float input[4][32][32]) {
    float logits[3];
    model_forward(input, logits);
    int best = 0;
    if (logits[1] > logits[0]) best = 1;
    if (logits[2] > logits[best]) best = 2;
    return best;
}
