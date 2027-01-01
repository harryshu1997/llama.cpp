// Simulator self-check of fa_exp2_lut (two register tables) against double pow() over every fp16 input, next to fa_exp2_int. Exit code 0 = pass.
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <hexagon_standalone.h>
#include "fa-softmax-tile.h"
typedef union { HVX_Vector v; __fp16 f[64]; unsigned short u[64]; } vec_t;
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
    const int bad = !(mx[1] < 2.0e-3 && zdiff == 0 && n > 10000);
    printf(bad ? "FAIL\n" : "PASS\n");
    return bad;
}
