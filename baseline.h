#ifndef PS4_BASELINE_H
#define PS4_BASELINE_H
#include <stdint.h>
typedef struct { int32_t logits[10]; uint32_t hidden[16], prediction; } Result;
void baseline(const uint32_t *model, const uint32_t *input, unsigned bits, Result *r);
int verify(const Result *r,const uint32_t *gold);
#endif
