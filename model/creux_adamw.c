// AdamW des experts du creux (maître float32, gradient, m et v en bfloat16 : variante C10, fiche 64), puis copie int8
// par ligne du maître, pour model/creux.py. Appelé par ctypes, qui rend le verrou de Python pendant le calcul : les
// noyaux de torch.compile le gardaient et freinaient le fil qui pilote la carte (fiche 65).
// Compilé sans contraction en FMA (-ffp-contract=off) : identique au bit près au calcul float32 IEEE opération par
// opération (tests/test_creux.py ; la racine carrée de PyTorch 2.14 sur processeur s'en écarte d'un ulp).
// β1 et β2 viennent de Python en double : 1 − β y est calculé comme dans la formule PyTorch, puis arrondi en float.
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float from_bf16(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t to_bf16(float f) {  // au plus proche, à égalité vers le pair, comme c10::BFloat16
    uint32_t u;
    memcpy(&u, &f, 4);
    return isnan(f) ? 0x7FC0 : (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void adamw_requant(float *restrict p, const uint16_t *restrict g, uint16_t *restrict m, uint16_t *restrict v,
                   int8_t *restrict q, float *restrict s, int64_t rows, int64_t cols, float decay, float step,
                   float bc2_sqrt, double beta1, double beta2, int threads) {
    const float b1 = (float)beta1, b2 = (float)beta2, c1 = (float)(1 - beta1), c2 = (float)(1 - beta2), eps = 1e-8f;
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t r = 0; r < rows; r++) {
        float *pr = p + r * cols;
        const uint16_t *gr = g + r * cols;
        uint16_t *mr = m + r * cols, *vr = v + r * cols;
        int8_t *qr = q + r * cols;
        uint32_t amax_bits = 0;  // |x| positif : l'ordre des bits est celui des valeurs
        for (int64_t j = 0; j < cols; j++) {
            float gf = from_bf16(gr[j]);
            float m32 = from_bf16(mr[j]) * b1 + gf * c1;
            float v32 = from_bf16(vr[j]) * b2 + gf * gf * c2;
            float x = pr[j] * decay + (-step * m32) / (sqrtf(v32) / bc2_sqrt + eps);
            pr[j] = x;
            mr[j] = to_bf16(m32);
            vr[j] = to_bf16(v32);
            uint32_t u;
            memcpy(&u, &x, 4);
            u &= 0x7FFFFFFFu;
            amax_bits = u > amax_bits ? u : amax_bits;
        }
        float amax;
        memcpy(&amax, &amax_bits, 4);
        float scale = fmaxf(amax, 1e-12f) / 127.0f;
        for (int64_t j = 0; j < cols; j++) {
            float y = nearbyintf(pr[j] / scale);
            qr[j] = (int8_t)(y < -127.0f ? -127.0f : (y > 127.0f ? 127.0f : y));
        }
        s[r] = scale;
    }
}
