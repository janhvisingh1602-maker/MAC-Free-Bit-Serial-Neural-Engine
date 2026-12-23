"""Build portable Verilog test vectors from the board model and independent reference."""
from pathlib import Path
import sys
import re
import argparse
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'gui'/'custom'))
from reference import DATA, infer, selftest

def words(values):
    return ''.join(f'{int(v)&0xffffffff:08x}\n' for v in values)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',type=Path,default=ROOT/'memory')
    args=p.parse_args()
    selftest()
    # Compare reference fixture with the actual firmware header, bit-for-bit.
    header=(ROOT/'firmware/src/data.h').read_text()
    for name in ('model4','model8','labels','pixels','pred4','pred8','cycles4','cycles8','logits4','logits8','hidden4','hidden8'):
        match=re.search(r'\b'+name+r'\[\d+\]\s*=\s*\{([^}]+)\}',header,re.S)
        if not match:
            raise AssertionError(f'{name} missing from data.h')
        actual=[int(v,16) for v in re.findall(r'0x([0-9a-fA-F]+)u',match[1])]
        assert actual==[int(v)&0xffffffff for v in DATA[name].reshape(-1)],name
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    inputs=[]; gold={4:[],8:[]}; stats=[]
    pixels=DATA['pixels'].reshape(-1,784)
    for i,pix in enumerate(pixels):
        label=int(DATA['labels'][i])
        inputs.extend([3,label,*pix])
        for bits in (4,8):
            r=infer(pix,bits,True)
            gold[bits].extend([r['pred'],*r['logits'],*r['hidden']])
            stats.append([i,label,bits,r['pred'],r['cycles'],800*bits+8,r['cycles']/100,(800*bits+8)/100])
    for bits in (4,8):
        (out/f'model{bits}.hex').write_text(words(DATA[f'model{bits}']))
        (out/f'gold{bits}.hex').write_text(words(gold[bits]))
    (out/'inputs.hex').write_text(words(inputs))
    (out/'count.txt').write_text(str(len(pixels))+'\n')
    with (out/'expected_metrics.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['sample','label','bits','prediction','skip_cycles','dense_cycles','skip_core_us','dense_core_us']); w.writerows(stats)
    print('PASS: board header and reference fixture identical; vectors generated in',out)
if __name__=='__main__': main()
