"""Recheck the bundled MNIST golden outputs without training or downloading data."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","2")
os.environ.setdefault("OMP_NUM_THREADS","2")
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from stage1.fixed import QParams
from stage1.verify import verify_network,exhaustive_products,verify_primitives
from stage1.export import unpack_weights,check_mem

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke",action="store_true")
    args=ap.parse_args()
    dataset="smoke" if args.smoke else "mnist"
    root=Path(__file__).resolve().parent/"outputs"/dataset
    assert json.loads((root/"run_status.json").read_text())["status"]=="PASS"
    verify_primitives()
    for bits in (4,8):
        folder=root/f"int{bits}"
        for name,expected in json.loads((folder/"sha256.json").read_text()).items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==expected, f"Hash mismatch: {name}"
        layout=json.loads((folder/"layout.json").read_text())
        n=layout["test_samples"];m=layout["mem_samples"]
        meta=json.loads((folder/"quant_params.json").read_text())
        with np.load(folder/"quantized_model.npz",allow_pickle=False) as d:
            p=QParams(bits,meta["x_scale_exp"],meta["w1_scale_exp"],meta["hidden_scale_exp"],
                      meta["w2_scale_exp"],d["w1"],d["b1"],d["w2"],d["b2"])
        assert meta==p.metadata()
        for layer,w,b in (("l1",p.w1,p.b1),("l2",p.w2,p.b2)):
            words=np.fromfile(folder/f"weights_{layer}_dma.bin",dtype="<u4")
            np.testing.assert_array_equal(unpack_weights(words,*w.shape),w)
            check_mem(folder/f"weights_{layer}_pe4.mem",words,32)
            padded=np.fromfile(folder/f"bias_{layer}_dma.bin",dtype="<i4")
            np.testing.assert_array_equal(padded[:len(b)],b)
            assert not np.any(padded[len(b):])
            check_mem(folder/f"bias_{layer}_pe4.mem",padded,32)
            check_mem(folder/f"weights_{layer}.mem",w,8)
            check_mem(folder/f"bias_{layer}.mem",b,32)
        x=np.fromfile(folder/"inputs_dma.bin",dtype="i1").reshape(n,784)
        y=np.fromfile(folder/"labels.bin",dtype="u1")
        assert len(y)==n
        golden,checks=verify_network(x,p)
        for key,filename,dtype in [
                ("z1","golden_z1.bin","<i4"),("hidden","golden_hidden.bin","i1"),
                ("logits","golden_logits.bin","<i4"),("prediction","golden_predictions.bin","u1")]:
            np.testing.assert_array_equal(np.fromfile(folder/filename,dtype=dtype).reshape(golden[key].shape),golden[key])
        for name,arr,b in [
                ("inputs",x,8),("labels",y,8),("golden_z1",golden["z1"],32),
                ("golden_relu",golden["relu"],32),("golden_hidden",golden["hidden"],8),
                ("golden_logits",golden["logits"],32),("golden_predictions",golden["prediction"],8)]:
            check_mem(folder/(name+".mem"),arr[:m],b)
        count=exhaustive_products(bits)
        accuracy=float(np.mean(y==golden["prediction"]))
        print(f"INT{bits}: hashes, packing, {count} products, {n} bit-exact images, binary + MEM readback PASS; accuracy={accuracy:.2%}",flush=True)
    print("ALL BUNDLED GOLDEN EXPORTS VERIFIED")

if __name__=="__main__":
    main()
