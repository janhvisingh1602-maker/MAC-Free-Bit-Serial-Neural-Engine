"""Host-side check of packet packing and bit-serial arithmetic."""
import argparse
from pathlib import Path
from generate_data import load_mode, signed, words

def serial(x,w,bits,bias):
    a=bias
    for v,q in zip(x,w):
        for k in range(bits):
            if ((q & ((1<<bits)-1))>>k)&1:
                a=signed(a+(-1 if k==bits-1 else 1)*(v<<k),32)
    return a

p=argparse.ArgumentParser()
p.add_argument('stage1',type=Path)
a=p.parse_args()
for bits in (4,8):
    folder=a.stage1/'outputs'/'mnist'/f'int{bits}'
    packet,x,labels,results=load_mode(folder,bits,10)
    assert packet[0]==(1 if bits==4 else 2)
    assert len(packet)==12834 and packet[-1] in range(32)
    b1=[signed(v,32) for v in packet[12801:12817]]
    b2=[signed(v,32) for v in packet[12817:12827]]
    for sample in range(10):
        inp=x[sample*784:(sample+1)*784]
        z=[serial(inp,[signed(packet[1+f*16+n],8) for f in range(784)],bits,b1[n])
           for n in range(16)]
        hi=(1<<(bits-1))-1
        h=[min(hi,max(0,v)>>packet[-1]) for v in z]
        scores=[serial(h,[signed(packet[1+784*16+f*16+n],8) for f in range(16)],bits,b2[n])
                for n in range(10)]
        pred=max(range(10),key=lambda n:scores[n])
        cycles=800*bits+8-(inp.count(0)+h.count(0))*(bits-1)
        assert (pred,cycles,scores,h)==results[sample]
    print(f'INT{bits}: 10 packets and serial reference checks PASS')
