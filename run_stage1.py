"""One-command Stage 1 run. Use --smoke for a clearly labelled offline plumbing test."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
os.environ.setdefault("MKL_NUM_THREADS","2")

import argparse
import csv
import sys
from pathlib import Path
import numpy as np
from stage1.data import mnist,smoke_data
from stage1.model import train,forward
from stage1.fixed import calibrate,quantize,check_bounds
from stage1.verify import exhaustive_products,verify_primitives,verify_network
from stage1.export import export_mode,write_json

ROOT=Path(__file__).resolve().parent

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs",type=int,default=20)
    ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--mem-samples",type=int,default=100)
    ap.add_argument("--smoke",action="store_true",help="Synthetic data only, separate from MNIST")
    ap.add_argument("--reuse-model",action="store_true",help="Reuse matching saved float model instead of retraining")
    args=ap.parse_args()
    if args.epochs<1 or args.mem_samples<1:
        ap.error("epochs and mem-samples must be positive")
    kind="smoke" if args.smoke else "mnist"
    target=ROOT/"outputs"/kind
    target.mkdir(parents=True,exist_ok=True)
    model_path=ROOT/"models"/f"{kind}_float32.npz"
    model_path.parent.mkdir(exist_ok=True)
    # Mark an incomplete rerun so a stale successful report is not mistaken for current work.
    write_json(target/"run_status.json",{"status":"RUNNING","dataset":kind})
    print(f"STAGE 1 | 784 -> 16 -> 10 | {kind.upper()} | NumPy {np.__version__}",flush=True)
    x,y,xv,yv,xt,yt=smoke_data(args.seed) if args.smoke else mnist(ROOT/"dataset",args.seed)
    if args.reuse_model:
        with np.load(model_path,allow_pickle=False) as d:
            p={key:d[key] for key in ("w1","b1","w2","b2")}
            if int(d["seed"]) != args.seed:
                raise ValueError("Saved model seed differs from current seed")
        history=None
        print("Reusing saved float32 model:",model_path.name,flush=True)
    else:
        p,history=train(x,y,xv,yv,min(args.epochs,2) if args.smoke else args.epochs,args.seed)
        np.savez_compressed(model_path,**p,seed=np.int64(args.seed))
        with (target/"training_history.csv").open("w",newline="") as f:
            wr=csv.DictWriter(f,fieldnames=list(history[0]))
            wr.writeheader();wr.writerows(history)
    f_pred=forward(xt,p)[2].argmax(axis=1)
    fa=float(np.mean(f_pred==yt))
    print(f"Float32 test accuracy: {fa:.2%}",flush=True)
    report={"dataset":"SYNTHETIC SMOKE (not MNIST)" if args.smoke else "MNIST official test split",
            "model":[784,16,10],"weights":12704,"biases":26,"seed":args.seed,
            "test_samples":len(yt),"train_samples":len(y),"validation_samples":len(yv),
            "float32_accuracy":fa,"primitive_checks":verify_primitives(),"modes":{}}
    for bits in (4,8):
        count=exhaustive_products(bits)
        print(f"INT{bits} signed arithmetic: {count}/{count} PASS",flush=True)
        # Calibrate on a deterministic subset of the held-out training validation split.
        ncal=min(2000,len(xv))
        q,va=calibrate(p,xv[:ncal],yv[:ncal],bits)
        check_bounds(q)
        xq=quantize(xt,q.x_exp,bits)
        print(f"INT{bits} scales calibrated; hidden right shift={q.shift}; verifying all {len(yt)} test images ...",flush=True)
        golden,checks=verify_network(xq,q)
        accuracy=float(np.mean(golden["prediction"]==yt))
        print(f"INT{bits} test accuracy: {accuracy:.2%}; all 5 checkpoint arrays match bit-exactly",flush=True)
        n=export_mode(target/f"int{bits}",q,xq,yt,golden,args.mem_samples)
        report["modes"][f"int{bits}"]={"test_accuracy":accuracy,"calibration_accuracy":va,"calibration_samples":ncal,
            "arithmetic_cases":count,"arithmetic_failures":0,"checkpoints":checks,
            "bit_exact_images":len(yt),"int32_partial_bound":"PASS",
            "export_roundtrip":"PASS","mem_samples":n,"quant_params":q.metadata(),
            "ideal_serial_cycles_4pe":(784*4+16*3)*bits}
    with (target/"accuracy_report.csv").open("w",newline="") as f:
        wr=csv.writer(f);wr.writerow(["dataset","mode","num_test","accuracy_percent","bit_exact_images"])
        wr.writerow([kind,"float32",len(yt),f"{fa*100:.4f}","N/A"])
        for k,m in report["modes"].items():
            wr.writerow([kind,k,len(yt),f"{m['test_accuracy']*100:.4f}",m["bit_exact_images"]])
    report["status"]="PASS"
    write_json(target/"verification_report.json",report)
    write_json(target/"run_status.json",{"status":"PASS","dataset":kind})
    print("STAGE 1 PASS | All arithmetic, network and export checks passed.",flush=True)
    print("Outputs:",target,flush=True)

if __name__=="__main__":
    main()
