// Simulator self-check of fa_exp2_lut (two register tables) against double pow() over every fp16 input, next to fa_exp2_int, and of fa_exp2_fix. Exit code 0 = pass.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include "fa-softmax-tile.h"
typedef union { HVX_Vector v; __fp16 f[64]; unsigned short u[64]; } vec_t;
// fa_exp2_fix: the result must be 2 * 2^q with q = s - m rounded to nearest in steps of 2^-nb, and 0 when that q is below -15
static int check_fix(int nb, HVX_Vector tab) {
    static vec_t in __attribute__((aligned(128))), o __attribute__((aligned(128)));
    double worst = 0; long n = 0, bad = 0;
    for (unsigned b = 0x8000; b <= 0xcc20; b += 64) {
        for (int i = 0; i < 64; i++) in.u[i] = (unsigned short) (b + i);
        o.v = fa_exp2_fix(in.v, Q6_V_vzero(), nb, tab, false);
        for (int i = 0; i < 64; i++) {
            const double d = (double) in.f[i];
            if (o.u[i] == 0) { bad += d > -15.0; continue; }  // the floor: rounded s - m below -15, as fa_exp2_int
            const double dev = fabs(log2((double) o.f[i] / 2.0) - d) * (1 << nb);
            if (dev > worst) worst = dev;
            bad += d < -15.6; n++;
        }
    }
    printf("fa_exp2_fix, %d fraction bits: %ld inputs above the floor, largest distance to s - m %.3f steps, wrong zeros %ld\n", nb, n, worst, bad);
    return bad != 0 || worst > 0.55 || n < 10000;
}
int main(void) {
    static vec_t in __attribute__((aligned(128))), o[2] __attribute__((aligned(128)));
    double mx[2] = { 0, 0 }, sq[2] = { 0, 0 }; long n = 0, zdiff = 0, same = 0;
    const HVX_Vector ta = *(const HVX_Vector *) fa_lut_a, tb = *(const HVX_Vector *) fa_lut_b;
    for (unsigned b = 0x8000; b <= 0xcc20; b += 64) {  // -0.0 .. about -16.5
        for (int i = 0; i < 64; i++) in.u[i] = (unsigned short) (b + i);
        o[0].v = fa_exp2_int(in.v, Q6_V_vzero());
        o[1].v = fa_exp2_lut(in.v, Q6_V_vzero(), ta, tb);
        for (int i = 0; i < 64; i++) {
            const double ref = 2.0 * pow(2.0, (double) in.f[i]);
            zdiff += (o[0].u[i] == 0) != (o[1].u[i] == 0); same += o[0].u[i] == o[1].u[i];
            if (o[0].u[i] == 0) continue;
            for (int w = 0; w < 2; w++) { const double rel = fabs((double) o[w].f[i] / ref - 1.0); if (rel > mx[w]) mx[w] = rel; sq[w] += rel * rel; }
            n++;
        }
    }
    printf("%ld inputs above the floor: fa_exp2_int largest error %.3e rms %.3e | fa_exp2_lut largest %.3e rms %.3e | same bits %ld, zero at another input %ld\n",
           n, mx[0], sqrt(sq[0] / n), mx[1], sqrt(sq[1] / n), same, zdiff);
    const int bad = !(mx[1] < 2.0e-3 && zdiff == 0 && n > 10000) | check_fix(0, Q6_V_vzero()) | check_fix(4, *(const HVX_Vector *) fa_man16) | check_fix(5, *(const HVX_Vector *) fa_man32);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
