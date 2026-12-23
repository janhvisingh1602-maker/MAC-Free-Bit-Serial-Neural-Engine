"""IDLE-friendly generation and comparison for the Vivado module trace."""
import json
from pathlib import Path
from verify_modules import expected

ROOT = Path(__file__).resolve().parent
GOLD = ROOT / 'python_golden'
_trace = None
MESSAGES = {
    'M1': 'Python memory and serializer golden outputs generated.',
    'M2': 'Python signed bit-serial accumulator reference generated.',
    'M3': 'Python precision synchronizer and capture schedule generated.',
    'M4': 'Python ReLU, scaling, saturation and ArgMax reference generated.',
    'M5': 'Python cycle and per-mode counter reference generated.',
}

def set_trace(path):
    global _trace
    _trace = Path(path).expanduser().resolve()

def trace_path():
    if _trace is not None:
        return _trace
    paths = [ROOT/'module_trace.txt',
             ROOT/'vivado_sim_project'/'GenZedModuleCompare.sim'/'sim_1'/'behav'/'xsim'/'module_trace.txt']
    for p in paths:
        if p.is_file():
            return p
    raise FileNotFoundError('No Vivado module_trace.txt found. Run XSim first or call set_trace(path).')

def rows_for(module):
    return [(vals,bases) for name,vals,bases in expected() if name == module]

def outputs(module, values):
    if module == 'M1':
        bit,act,plane,weights = values
        return [act, *[(weights >> (8*i)) & 255 for i in range(16)],
                *[(plane >> i) & 1 for i in range(16)]]
    if module == 'M2':
        return [(values[1] >> (32*i)) & 0xffffffff for i in range(16)]
    if module == 'M3':
        return values[3:]
    if module == 'M4':
        bits, hidden, pred = values
        return [*[(hidden >> (8*i)) & 255 for i in range(16)], pred]
    return values[-3:]

def inputs(module, values):
    return {'M1':lambda:values[:1], 'M2':lambda:values[:1],
            'M3':lambda:values[:3], 'M4':lambda:values[:1],
            'M5':lambda:values[:7]}[module]()

def generate(module):
    rows = rows_for(module)
    GOLD.mkdir(exist_ok=True)
    (GOLD/(module+'.json')).write_text(json.dumps(rows, indent=2))
    summary = {
        'test_samples': len(rows),
        'signal_values_expected': sum(len(outputs(module,v)) for v,_ in rows),
    }
    if module == 'M1':
        summary.update(weight_banks=16, bit_plane_indices=8, activation_read_values=8)
    elif module == 'M2':
        summary.update(pe_lanes=16, serial_bit_steps=4, bias_initializations=1,
                       input_activation=5, weight_range='-8 to 7')
    elif module == 'M3':
        summary.update(synchronizer_stages=2, precision_modes=['INT4','INT8'])
    elif module == 'M4':
        summary.update(hidden_lanes=16, precision_modes=['INT4','INT8'],
                       checks=['ReLU','right shift','saturation','signed ArgMax tie'])
    else:
        summary.update(counting_cycles=5, precision_modes=['INT4','INT8'])
    print(MESSAGES[module])
    print(json.dumps(summary, indent=2))

def compare(module):
    golden = GOLD/(module+'.json')
    if not golden.is_file():
        print(json.dumps({'status':'NOT_RUN','error':'Call generate() first.'}, indent=2))
        return False
    try:
        rows = json.loads(golden.read_text())
        path = trace_path()
        lines = [s.split() for s in path.read_text().splitlines() if s.strip()]
    except OSError as exc:
        print(json.dumps({'status':'NOT_RUN','error':str(exc)}, indent=2))
        return False
    actual_rows = [line for line in lines if line[0] == module]
    samples = signals = mismatches = bad_rows = stimulus_errors = invalid = 0
    first_errors = []
    for n, ((want,bases), line) in enumerate(zip(rows, actual_rows), 1):
        if len(line)-1 != len(want):
            invalid += 1
            bad_rows += 1
            first_errors.append(f'Row {n}: malformed')
            continue
        try:
            got = [int(v, base) for v,base in zip(line[1:], bases)]
        except ValueError:
            invalid += 1
            bad_rows += 1
            first_errors.append(f'Row {n}: unknown or invalid RTL value')
            continue
        samples += 1
        stimulus_bad = inputs(module, got) != inputs(module, want)
        stimulus_errors += int(stimulus_bad)
        a, b = outputs(module,got), outputs(module,want)
        count = sum(x != y for x,y in zip(a,b))
        signals += len(b)
        mismatches += count
        if count or stimulus_bad:
            bad_rows += 1
            first_errors.append(f'Row {n}: {count} output mismatches; stimulus mismatch={stimulus_bad}')
    missing = max(0,len(rows)-len(actual_rows))
    extra = max(0,len(actual_rows)-len(rows))
    ok = not (bad_rows or missing or extra)
    result = {'samples_compared':samples, 'signal_values_compared':signals,
              'signal_mismatches':mismatches, 'samples_with_mismatches':bad_rows,
              'stimulus_mismatches':stimulus_errors, 'invalid_rows':invalid,
              'missing_rows':missing, 'extra_rows':extra,
              'status':'PASS' if ok else 'FAIL'}
    if first_errors: result['first_errors'] = first_errors[:5]
    print(json.dumps(result, indent=2))
    return ok
