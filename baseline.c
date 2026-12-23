#include "baseline.h"
static int32_t byte_signed(uint32_t w) {
    unsigned v=w&255u;
    return v>=128 ? (int32_t)v-256 : (int32_t)v;
}
static int32_t word_signed(uint32_t w) {
    return w<=0x7fffffffu ? (int32_t)w : (int32_t)((int64_t)w-4294967296LL);
}
void baseline(const uint32_t *m,const uint32_t *in,unsigned bits,Result *r) {
    int32_t acc[16];
    unsigned j,i,shift=m[12833],limit=bits==8?127:7;
    for(j=0;j<16;j++) acc[j]=word_signed(m[12801+j]);
    for(i=0;i<784;i++) {
        int32_t x=byte_signed(in[i+2]>>(bits==8?8:0));
        for(j=0;j<16;j++) acc[j]+=x*byte_signed(m[1+i*16+j]);
    }
    for(j=0;j<16;j++) {
        uint32_t h=acc[j]>0?(uint32_t)acc[j]>>shift:0;
        r->hidden[j]=h>limit?limit:h;
    }
    for(j=0;j<10;j++) {
        int32_t z=word_signed(m[12817+j]);
        for(i=0;i<16;i++) z+=(int32_t)r->hidden[i]*byte_signed(m[1+(784+i)*16+j]);
        r->logits[j]=z;
    }
    r->prediction=0;
    for(j=1;j<10;j++) if(r->logits[j]>r->logits[r->prediction])r->prediction=j;
}
int verify(const Result *r,const uint32_t *gold) {
    unsigned j;
    if(r->prediction!=gold[0])return 0;
    for(j=0;j<10;j++)if((uint32_t)r->logits[j]!=gold[1+j])return 0;
    for(j=0;j<16;j++)if(r->hidden[j]!=gold[11+j])return 0;
    return 1;
}
