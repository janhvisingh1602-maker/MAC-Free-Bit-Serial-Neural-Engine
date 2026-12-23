"""Use original RTL for 10-image skip/dense regressions with XSim or Icarus."""
from pathlib import Path
import argparse, os, shutil, subprocess, sys
ROOT=Path(__file__).resolve().parents[1]

def call(args,cwd,log):
    cmd=args
    if os.name=='nt' and args[0] in {'xvlog','xelab','xsim'}:
        cmd=['cmd.exe','/d','/c','call',*args]
    print('>', ' '.join(args),flush=True)
    with (cwd/log).open('w',encoding='utf8') as f:
        p=subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
    result=(cwd/log).read_text(errors='replace')
    if p.returncode:
        print(result[-5000:]); raise RuntimeError(f'See {cwd/log}')
    return result
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--sim',choices=['xsim','icarus'],default='xsim')
    p.add_argument('--mode',choices=['skip','dense','both'],default='both')
    a=p.parse_args()
    tools=('xvlog','xelab','xsim') if a.sim=='xsim' else ('iverilog','vvp')
    for t in tools:
        if not shutil.which(t): raise SystemExit(f'{t} missing from PATH')
    subprocess.run([sys.executable,str(ROOT/'scripts/prepare_vectors.py')],check=True)
    for variant in ('skip','dense') if a.mode=='both' else (a.mode,):
        d=ROOT/'build'/a.sim/variant; d.mkdir(parents=True,exist_ok=True)
        shutil.copytree(ROOT/'memory',d/'memory',dirs_exist_ok=True)
        for file in (ROOT/'rtl').glob('*.v'): shutil.copy2(file,d/file.name)
        shutil.copy2(ROOT/'verification/end_to_end/tb_accelerator.sv',d/'tb_accelerator.sv')
        src=sorted(f.name for f in d.glob('*.v'))+['tb_accelerator.sv']
        if a.sim=='xsim':
            (d/'run.tcl').write_text('log_wave -r /tb_accelerator/*\nrun all\nquit\n')
            call(['xvlog','--sv',*src],d,'compile.log')
            call(['xelab','tb_accelerator','-s','ps4_sim','-debug','typical']+(['-generic_top','DENSE=1'] if variant=='dense' else []),d,'elaborate.log')
            log=call(['xsim','ps4_sim','-tclbatch','run.tcl','-wdb','wave.wdb'],d,'simulation.log')
        else:
            (d/'wave_dump.sv').write_text('module wave_dump; initial begin $dumpfile("wave.vcd"); $dumpvars(1,tb_accelerator); $dumpvars(1,tb_accelerator.dut); end endmodule\n')
            call(['iverilog','-g2012','-s','tb_accelerator','-s','wave_dump','-o','sim.vvp']+(['-Ptb_accelerator.DENSE=1'] if variant=='dense' else [])+src+['wave_dump.sv'],d,'compile.log')
            log=call(['vvp','sim.vvp'],d,'simulation.log')
        if 'ALL END-TO-END TESTS PASSED' not in log or log.count('PASS mode=')!=20:
            raise RuntimeError(f'Regression incomplete: {d}/simulation.log')
        print(f'{variant}: 20 inference packets / 640 words passed. {d}')
if __name__=='__main__': main()
