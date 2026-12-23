"""Exact integer reference decoded from the actual board model packet."""
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=dict(np.load(ROOT/'reference_data.npz',allow_pickle=False))
def pack(image):
    x=np.asarray(image,dtype=np.float64).reshape(784)/255
    q4=np.clip(np.rint(x*8),0,7).astype(np.uint32)
    q8=np.clip(np.rint(x*128),0,127).astype(np.uint32)
    return q4|(q8<<8)
def infer(packed,bits,skip):
    m=DATA['model'+str(bits)]
    x=np.asarray(packed).reshape(784)
    x=((x&255) if bits==4 else (x>>8)&255).astype(np.int64)
    w1=m[1:12545].astype(np.int8).reshape(784,16).T.astype(np.int64)
    w2=m[12545:12801].astype(np.int8).reshape(16,16).T[:10].astype(np.int64)
    b1=m[12801:12817].view(np.int32).astype(np.int64)
    b2=m[12817:12827].view(np.int32).astype(np.int64)
    h=np.clip((w1@x+b1)>>int(m[-1]),0,2**(bits-1)-1)
    l=w2@h+b2
    cycles=800*bits+8-(bits-1)*(np.count_nonzero(x==0)+np.count_nonzero(h==0))*int(skip)
    return dict(pred=int(l.argmax()),hidden=h.tolist(),logits=l.tolist(),cycles=int(cycles))
def frame(packed,bits,label,skip):
    assert bits in (4,8) and 0<=label<=9 and len(packed)==784
    text=f'{bits}{label}{int(skip)}'+''.join(f'{int(v):04x}' for v in packed)
    h=2166136261
    for c in text.encode('ascii'):
        h=((h^c)*16777619)&0xffffffff
    return (text+f'{h:08x}'+'\n').encode('ascii')
def selftest():
    for i,raw in enumerate(DATA['raw_images']):
        p=pack(raw)
        assert np.array_equal(p,DATA['pixels'].reshape(10,784)[i])
        for b in (4,8):
            r=infer(p,b,True)
            assert r['pred']==DATA['pred'+str(b)][i]
            assert r['cycles']==DATA['cycles'+str(b)][i]
            assert np.array_equal(r['hidden'],DATA['hidden'+str(b)].reshape(10,16)[i])
            assert np.array_equal(r['logits'],DATA['logits'+str(b)].view(np.int32).reshape(10,10)[i])
            assert len(frame(p,b,int(DATA['labels'][i]),True))==3148
    print('PASS: 7840 pixel words; 20 model cases; 200 logits; 320 hidden values; 20 predictions; 20 cycle counts.')
if __name__=='__main__': selftest()
