"""Compare Vivado XSim module_trace.txt with independent Python models."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent

def pack(values, width):
    mask = (1 << width) - 1
    return sum((v & mask) << (width*i) for i, v in enumerate(values))

def expected():
    rows = []
    weights = list(range(1, 17))
    for bit in range(8):
        plane = sum(((v >> bit) & 1) << i for i, v in enumerate(weights))
        rows.append(("M1", [bit, 5, plane, pack(weights, 8)], [10,16,16,16]))
    acc = [i+10 for i in range(16)]
    rows.append(("M2", [-1, pack(acc,32)], [10,16]))
    for bit in range(4):
        for i in range(16):
            if ((i-8) >> bit) & 1:
                acc[i] += (-1 if bit == 3 else 1) * (5 << bit)
        rows.append(("M2", [bit, pack(acc,32)], [10,16]))
    meta = sync = mode = 0
    for rst, sw, cap in [(1,0,0),(0,1,0),(0,1,0),(0,1,1),
                         (0,0,0),(0,0,0),(0,0,0),(0,0,1)]:
        if rst:
            meta = sync = mode = 0
        else:
            if cap: mode = sync
            meta, sync = sw, meta
        rows.append(("M3", [rst,sw,cap,mode], [10]*4))
    scores = [-100-i for i in range(16)]
    scores[0:3] = [-20,100,100]
    for bits in (4,8):
        hidden = [min((1 << (bits-1))-1, max(0, v >> 1)) for v in scores]
        pred = max(range(10), key=lambda i:scores[i])
        rows.append(("M4", [bits,pack(hidden,8),pred], [10,16,10]))
    cycles = 0
    counters = {0:[0,0], 1:[0,0]}
    stimuli = [(1,0,0,0,0,0,0),(0,0,1,0,0,0,0)] + [(0,1,0,0,0,0,0)]*5 + [
        (0,0,0,1,0,7,7),(0,0,0,1,1,2,7),(0,0,0,1,1,7,7),(0,0,0,0,0,0,0)]
    for rst,count,clear,finish,mode,pred,label in stimuli:
        if rst:
            cycles=0
            counters={0:[0,0],1:[0,0]}
        else:
            cycles = 0 if clear else (cycles+1 if count else cycles) & 0xffffffff
            if finish:
                counters[mode][1] = (counters[mode][1]+1) & 0xffffffff
                counters[mode][0] = (counters[mode][0]+int(pred==label)) & 0xffffffff
        rows.append(("M5", [rst,count,clear,finish,mode,pred,label,cycles,*counters[mode]], [10]*10))
    return rows

def check(path):
    expected_rows = expected()
    lines = [s.split() for s in path.read_text().splitlines() if s.strip()]
    errors = []
    counts = {f"M{i}":0 for i in range(1,6)}
    if len(lines) != len(expected_rows):
        errors.append(f"Trace rows: got {len(lines)}, expected {len(expected_rows)}")
    for number, (line, (module, values, bases)) in enumerate(zip(lines, expected_rows), 1):
        if line[0] != module or len(line)-1 != len(values):
            errors.append(f"Line {number}: malformed or unexpected module: {line}")
            continue
        try:
            actual = [int(v, base) for v, base in zip(line[1:], bases)]
        except ValueError:
            errors.append(f"Line {number}: unknown or invalid RTL value: {line}")
            continue
        if actual != values:
            errors.append(f"Line {number} {module}: RTL={actual}, Python={values}")
        else:
            counts[module] += 1
    for name, n in counts.items():
        print(f"{name}: {n} matching samples")
    if errors:
        print("FAIL")
        for e in errors[:10]: print(e)
        return False
    print("PASS: all five Vivado RTL module outputs match Python.")
    return True

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--trace', type=Path, default=ROOT/'module_trace.txt')
    args = p.parse_args()
    try:
        sys.exit(0 if check(args.trace) else 1)
    except OSError as e:
        print("ERROR:", e, file=sys.stderr)
        sys.exit(1)
