"""Export signed integer test vectors for Verilog and PS/AXI DMA."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

def write_json(path, obj):
    path.write_text(json.dumps(obj,indent=2)+"\n",encoding="utf-8")

def write_mem(path, arr, bits):
    mask = (1 << bits) - 1
    digits = (bits+3)//4
    with path.open("w",encoding="ascii") as f:
        for x in np.asarray(arr).ravel():
            f.write(f"{int(x)&mask:0{digits}X}\n")

def check_mem(path, arr, bits):
    actual = [int(s,16) for s in path.read_text().splitlines()]
    wanted = [int(x)&((1<<bits)-1) for x in np.asarray(arr).ravel()]
    if actual != wanted:
        raise AssertionError(f"MEM readback failed: {path.name}")

def pack_weights(w):
    """[group, feature, lane] - single 32-bit word per four byte weights."""
    n,f = w.shape
    padded = np.zeros(((n+3)//4*4,f),dtype=np.int8)
    padded[:n,:] = w
    return padded.reshape(-1,4,f).transpose(0,2,1).copy().reshape(-1,4)

def pack_words(lanes):
    u = lanes.astype(np.uint8).astype(np.uint32)
    return u[:,0] | (u[:,1]<<8) | (u[:,2]<<16) | (u[:,3]<<24)

def unpack_weights(words,n,f):
    words = np.asarray(words,dtype=np.uint32)
    lanes = np.stack([(words >> shift)&255 for shift in (0,8,16,24)],axis=1).astype(np.uint8).view(np.int8)
    padded = lanes.reshape(-1,f,4).transpose(0,2,1).reshape(-1,f)
    assert np.all(padded[n:] == 0), "Invalid dummy lane"
    return padded[:n]

def write_bin(path, arr, dtype):
    a = np.asarray(arr,dtype=dtype)
    a.tofile(path)
    if not np.array_equal(np.fromfile(path,dtype=dtype),a.ravel()):
        raise AssertionError(f"Binary readback failed: {path.name}")

def trace_pe(path, x, w, bias, bits):
    """Cycle-by-cycle state for PE0, layer1, sample0, all 784 inputs."""
    acc = int(bias)
    with path.open("w",newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["feature","bit_index","weight_bit","sign_bit","activation","weight","shifted_activation","acc_before","signed_addend","acc_after"])
        for i,(xx,ww) in enumerate(zip(x,w)):
            xx,ww = int(xx),int(ww)
            weight = ww & ((1<<bits)-1)
            shifted = xx
            for k in range(bits):
                bit = (weight >> k) & 1
                addend = shifted if bit else 0
                if k==bits-1:
                    addend = -addend
                old = acc
                acc += addend
                wr.writerow([i,k,bit,int(k==bits-1),xx,ww,shifted,old,addend,acc])
                shifted <<= 1
    return acc

def export_mode(folder, p, xq, y, golden, mem_samples):
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    n = min(mem_samples,len(y))
    write_json(folder/"quant_params.json",p.metadata())
    for name,arr,bits in [
        ("weights_l1",p.w1,8),("weights_l2",p.w2,8),
        ("bias_l1",p.b1,32),("bias_l2",p.b2,32),
        ("inputs",xq[:n],8),("labels",y[:n],8),
        ("golden_z1",golden["z1"][:n],32),("golden_relu",golden["relu"][:n],32),
        ("golden_hidden",golden["hidden"][:n],8),("golden_logits",golden["logits"][:n],32),
        ("golden_predictions",golden["prediction"][:n],8)]:
        path = folder/(name+".mem")
        write_mem(path,arr,bits)
        check_mem(path,arr,bits)
    for layer,w,b in (("l1",p.w1,p.b1),("l2",p.w2,p.b2)):
        lanes = pack_weights(w)
        words = pack_words(lanes)
        assert np.array_equal(unpack_weights(words,*w.shape),w)
        write_mem(folder/f"weights_{layer}_pe4.mem",words,32)
        check_mem(folder/f"weights_{layer}_pe4.mem",words,32)
        write_bin(folder/f"weights_{layer}_dma.bin",words,"<u4")
        # Biases stored in neuron order, padded to four-lane groups.
        padded = np.zeros((len(b)+3)//4*4,dtype=np.int64)
        padded[:len(b)] = b
        write_mem(folder/f"bias_{layer}_pe4.mem",padded,32)
        check_mem(folder/f"bias_{layer}_pe4.mem",padded,32)
        write_bin(folder/f"bias_{layer}_dma.bin",padded,"<i4")
    write_bin(folder/"inputs_dma.bin",xq,"i1")
    write_bin(folder/"labels.bin",y,"u1")
    write_bin(folder/"golden_logits.bin",golden["logits"],"<i4")
    write_bin(folder/"golden_z1.bin",golden["z1"],"<i4")
    write_bin(folder/"golden_hidden.bin",golden["hidden"],"i1")
    write_bin(folder/"golden_predictions.bin",golden["prediction"],"u1")
    with (folder/"predictions.csv").open("w",newline="") as f:
        wr=csv.writer(f)
        wr.writerow(["sample_id","true_label","golden_prediction","correct"])
        for i,(t,g) in enumerate(zip(y,golden["prediction"])):
            wr.writerow([i,int(t),int(g),int(t==g)])
    acc = trace_pe(folder/"pe0_l1_sample0_trace.csv",xq[0],p.w1[0],p.b1[0],p.bits)
    assert acc == golden["z1"][0,0], "Cycle trace does not match dense golden"
    np.savez_compressed(folder/"quantized_model.npz",w1=p.w1,b1=p.b1,w2=p.w2,b2=p.b2)
    write_json(folder/"layout.json",{
        "model":[784,16,10],"precision":p.bits,"test_samples":len(y),"mem_samples":n,
        "weights_l1_dma":{"shape_words":[4,784],"word_count":3136,"bytes":12544},
        "weights_l2_dma":{"shape_words":[3,16],"word_count":48,"bytes":192},
        "weights_word_layout":"lane0 bits 7:0, lane1 15:8, lane2 23:16, lane3 31:24; little-endian; group major then feature",
        "int4_representation":"signed INT4 in sign-extended int8 byte; serializer consumes lower 4 bits",
        "input_dma":"sample-major, 784 contiguous signed bytes per image, 196 32-bit beats",
        "bias_dma":"signed little-endian int32, neuron order, padded to four lanes",
        "output_logits":"sample-major, 10 signed little-endian int32 per image",
        "mem_format":"one hexadecimal word per line; row-major; two's complement",
        "layer2_dummy_lanes":"group index 2, lanes 2 and 3; mask them in RTL",
        "sample0_trace":"PE0 layer1, one row per bit cycle, no load/FSM cycles"
    })
    files = sorted(a for a in folder.iterdir() if a.is_file() and a.name!="sha256.json")
    write_json(folder/"sha256.json",{a.name:hashlib.sha256(a.read_bytes()).hexdigest() for a in files})
    return n
