#include <stdio.h>
#include <string.h>
#include "baseline.h"
#include "data.h"
int main(void) {
    uint32_t packet[786], gold[27];
    Result r;
    for(unsigned b=4;b<=8;b+=4) {
        const uint32_t *pred=b==4?pred4:pred8;
        const uint32_t *logits=b==4?logits4:logits8;
        const uint32_t *hidden=b==4?hidden4:hidden8;
        for(unsigned i=0;i<SAMPLE_COUNT;i++) {
            packet[0]=3; packet[1]=labels[i];
            memcpy(packet+2,pixels+i*784,784*sizeof(uint32_t));
            gold[0]=pred[i];
            memcpy(gold+1,logits+i*10,10*sizeof(uint32_t));
            memcpy(gold+11,hidden+i*16,16*sizeof(uint32_t));
            baseline(b==4?model4:model8,packet,b,&r);
            if(!verify(&r,gold)) {fprintf(stderr,"FAIL INT%u sample %u\n",b,i);return 1;}
        }
        printf("PASS INT%u: %u predictions, all hidden values and logits match\n",b,SAMPLE_COUNT);
    }
    return 0;
}
