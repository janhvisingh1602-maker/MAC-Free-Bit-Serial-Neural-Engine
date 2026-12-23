"""Generate PS4 DMA packets from Stage 1 exported MEM files (Python standard library)."""
import argparse
import json
from pathlib import Path

def words(path):
    return [int(s.strip(), 16) for s in path.read_text().splitlines() if s.strip()]

def signed(n, bits):
    n &= (1 << bits) - 1
    return n - (1 << bits) if n & (1 << (bits-1)) else n

def load_mode(folder, bits, count):
    w1 = [signed(x, 8) for x in words(folder/'weights_l1.mem')]
    w2 = [signed(x, 8) for x in words(folder/'weights_l2.mem')]
    b1 = [signed(x, 32) for x in words(folder/'bias_l1.mem')]
    b2 = [signed(x, 32) for x in words(folder/'bias_l2.mem')]
    x = [signed(v, 8) for v in words(folder/'inputs.mem')][:count*784]
    labels = words(folder/'labels.mem')[:count]
    shift = json.loads((folder/'quant_params.json').read_text())['hidden_right_shift']
    assert len(w1)==16*784 and len(w2)==10*16
    assert len(b1)==16 and len(b2)==10 and len(x)==count*784 and len(labels)==count
    lo, hi = -(1 << (bits-1)), (1 << (bits-1))-1
    assert all(lo<=v<=hi for v in w1+w2+x)
    assert 0<=shift<=31 and all(0<=v<10 for v in labels)
    packet = [1 if bits==4 else 2]
    for f in range(784):
        packet.extend(w1[n*784+f] & 255 for n in range(16))
    for f in range(16):
        packet.extend((w2[n*16+f] & 255) if n<10 else 0 for n in range(16))
    packet += [v & 0xffffffff for v in b1 + b2 + [0]*6] + [shift]
    assert len(packet)==12834
    results = []
    for s in range(count):
        inp=x[s*784:(s+1)*784]
        z=[signed(b1[n]+sum(inp[f]*w1[n*784+f] for f in range(784)),32)
           for n in range(16)]
        # Pasted RTL uses arithmetic shift (no round-to-nearest offset).
        h=[min(hi,max(0,v)>>shift) for v in z]
        logits=[signed(b2[n]+sum(h[f]*w2[n*16+f] for f in range(16)),32)
                for n in range(10)]
        pred=max(range(10),key=lambda n:logits[n])
        zeros=inp.count(0)+h.count(0)
        cycles=800*bits+8-zeros*(bits-1)
        results.append((pred,cycles,logits,h))
    return packet,x,labels,results

def array(out, name, values, ctype='uint32_t'):
    out.write(f'static const {ctype} {name}[{len(values)}] = {{\n')
    for i in range(0,len(values),8):
        out.write('  '+', '.join(f'0x{v & 0xffffffff:08x}u' for v in values[i:i+8])+',\n')
    out.write('};\n')

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage1',type=Path,help='Stage 1 root containing outputs/mnist')
    p.add_argument('--samples',type=int,default=10)
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'src'/'data.h')
    a=p.parse_args()
    assert 1<=a.samples<=100, 'The MEM exports contain up to 100 samples'
    modes=[load_mode(a.stage1/'outputs'/'mnist'/f'int{b}',b,a.samples) for b in (4,8)]
    assert modes[0][2]==modes[1][2]
    with a.output.open('w',encoding='ascii') as out:
        out.write('#ifndef PS4_DATA_H\n#define PS4_DATA_H\n#include <stdint.h>\n')
        out.write(f'#define SAMPLE_COUNT {a.samples}u\n#define MODEL_WORDS 12834u\n')
        array(out,'model4',modes[0][0]);array(out,'model8',modes[1][0])
        array(out,'labels',modes[0][2])
        x4,x8=modes[0][1],modes[1][1]
        array(out,'pixels',[(u&255)|((v&255)<<8) for u,v in zip(x4,x8)])
        for bits,mode in zip((4,8),modes):
            array(out,f'pred{bits}',[r[0] for r in mode[3]])
            array(out,f'cycles{bits}',[r[1] for r in mode[3]])
            array(out,f'logits{bits}',[v for r in mode[3] for v in r[2]])
            array(out,f'hidden{bits}',[v for r in mode[3] for v in r[3]])
        out.write('#endif\n')
    print(f'Wrote {a.output}; {a.samples} samples, RTL truncation reference.')
if __name__=='__main__':
    main()
