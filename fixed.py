"""Numerical contract for RTL: signed operands, zero-point zero, 32-bit sums."""
from dataclasses import dataclass
import numpy as np

I32_MAX = (1 << 31) - 1
I32_MIN = -(1 << 31)

def limits(bits):
    if bits not in (4,8):
        raise ValueError("Precision must be 4 or 8")
    return -(1 << (bits-1)), (1 << (bits-1))-1

def quantize(a, exponent, bits):
    """Float -> integer; scale 2**exponent, round ties to even, saturate."""
    lo, hi = limits(bits)
    return np.clip(np.rint(np.asarray(a, dtype=np.float64)/2.0**exponent),lo,hi).astype(np.int64)

def bias_quantize(b, exponent):
    q = np.rint(np.asarray(b,dtype=np.float64)/2.0**exponent)
    if np.any(q < I32_MIN) or np.any(q > I32_MAX):
        raise OverflowError("Bias does not fit signed INT32")
    return q.astype(np.int64)

def requantize_relu(z, shift, bits):
    """ReLU, nonnegative round-half-up right shift, saturate to 0..signed max."""
    if not 0 <= shift <= 30:
        raise ValueError("Expected right shift in range 0..30")
    _, hi = limits(bits)
    z = np.maximum(np.asarray(z,dtype=np.int64), 0)
    if shift:
        z = (z + (1 << (shift-1))) >> shift
    return np.minimum(z,hi)

def signed_serial_product(x, w, bits):
    """LSB-first two's complement: final bit subtracts. No multiplier."""
    lo, hi = limits(bits)
    if not lo <= x <= hi or not lo <= w <= hi:
        raise ValueError("Operand out of range")
    weight = int(w) & ((1 << bits)-1)
    shifted = int(x)
    acc = 0
    for bit in range(bits):
        if weight & 1:
            if bit == bits-1:
                acc -= shifted
            else:
                acc += shifted
        shifted <<= 1
        weight >>= 1
    return acc

def dense_mac(x, w, b):
    """Independent conventional integer golden dot product (int64 for overflow checks)."""
    z = np.asarray(x,dtype=np.int64) @ np.asarray(w,dtype=np.int64).T + b
    if np.any(z < I32_MIN) or np.any(z > I32_MAX):
        raise OverflowError("Neuron accumulation exceeds INT32")
    return z

def dense_serial(x, w, b, bits):
    """Vectorized bit-plane shift/add; no arithmetic multiplication in the datapath.
    Group equal plane bits for speed. Exact integer reordering is valid under
    the checked INT32 partial-sum bound. Scalar PE routine is tested separately.
    """
    x = np.asarray(x, dtype=np.int64)
    encoded = np.asarray(w,dtype=np.int64) & ((1 << bits)-1)
    out = np.broadcast_to(b,(len(x),len(w))).copy()
    for k in range(bits):
        for n in range(len(w)):
            mask = ((encoded[n] >> k) & 1).astype(bool)
            contribution = np.sum(x[:,mask],axis=1,dtype=np.int64) << k
            if k == bits-1:
                out[:,n] -= contribution
            else:
                out[:,n] += contribution
    if np.any(out < I32_MIN) or np.any(out > I32_MAX):
        raise OverflowError("Serial accumulation exceeds INT32")
    return out

@dataclass
class QParams:
    bits: int
    x_exp: int
    w1_exp: int
    h_exp: int
    w2_exp: int
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @property
    def shift(self):
        return self.h_exp - self.x_exp - self.w1_exp

    def metadata(self):
        return {"bits":self.bits, "x_scale_exp":self.x_exp,
                "w1_scale_exp": self.w1_exp, "hidden_scale_exp":self.h_exp,
                "w2_scale_exp":self.w2_exp, "bias1_scale_exp":self.x_exp+self.w1_exp,
                "bias2_scale_exp":self.h_exp+self.w2_exp, "logit_scale_exp":self.h_exp+self.w2_exp,
                "hidden_right_shift":self.shift, "zero_point":0,
                "quantization_rounding":"nearest, ties to even",
                "hidden_rounding":"nearest, ties up after ReLU",
                "argmax_ties":"lowest class index",
                "accumulator_bits":32}

def make_params(p,bits,xe,e1,he,e2):
    return QParams(bits,xe,e1,he,e2,
                   quantize(p["w1"],e1,bits),bias_quantize(p["b1"],xe+e1),
                   quantize(p["w2"],e2,bits),bias_quantize(p["b2"],he+e2))

def check_bounds(p):
    lo, hi = limits(p.bits)
    if p.w1.shape != (16,784) or p.w2.shape != (10,16) or p.b1.shape != (16,) or p.b2.shape != (10,):
        raise ValueError("Expected MLP 784-16-10")
    for w,b in ((p.w1,p.b1),(p.w2,p.b2)):
        if np.any(w<lo) or np.any(w>hi) or np.any(b<I32_MIN) or np.any(b>I32_MAX):
            raise ValueError("Out of range fixed-point parameter")
        # Conservative bound across all terms, even partial products before sign subtraction.
        enc = w & ((1 << p.bits)-1)
        bound = np.abs(b) + max(abs(lo),abs(hi))*enc.sum(axis=1,dtype=np.int64)
        if np.any(bound > I32_MAX):
            raise OverflowError("Potential partial accumulation overflow")
    if not 0 <= p.shift <= 30:
        raise ValueError("Invalid hidden shift")
    return True

def infer(xq,p,serial=False,chunk=256):
    check_bounds(p)
    lo,hi = limits(p.bits)
    xq = np.asarray(xq,dtype=np.int64)
    if xq.ndim != 2 or xq.shape[1] != 784 or np.any(xq<lo) or np.any(xq>hi):
        raise ValueError("Invalid quantized input")
    out = {key:[] for key in ("z1","relu","hidden","logits","prediction")}
    for start in range(0,len(xq),chunk):
        x = xq[start:start+chunk]
        if serial:
            z1 = dense_serial(x,p.w1,p.b1,p.bits)
            # Separate implementation of postprocessing for stronger comparison.
            relu = np.where(z1<0,0,z1)
            rounded = relu if p.shift == 0 else (relu+(1 << (p.shift-1))) >> p.shift
            h = np.where(rounded>hi,hi,rounded)
            z2 = dense_serial(h,p.w2,p.b2,p.bits)
            pred = np.zeros(len(z2),dtype=np.int64)
            best = z2[:,0].copy()
            for cls in range(1,10):
                better = z2[:,cls] > best
                pred[better] = cls
                best[better] = z2[better,cls]
        else:
            z1 = dense_mac(x,p.w1,p.b1)
            relu = np.maximum(z1,0)
            h = requantize_relu(z1,p.shift,p.bits)
            z2 = dense_mac(h,p.w2,p.b2)
            pred = z2.argmax(axis=1)
        for key,val in zip(out,(z1,relu,h,z2,pred)):
            out[key].append(val)
    return {key:np.concatenate(vals,axis=0) for key,vals in out.items()}

def candidate_exponents(w,bits):
    # Pick three layer-wide power-of-two scale candidates by reconstruction MSE.
    _,hi = limits(bits)
    central = int(np.floor(np.log2(max(float(np.max(np.abs(w))),1e-12)/hi)))
    opts = list(range(central-3,central+4))
    return sorted(opts,key=lambda e:float(np.mean((w-quantize(w,e,bits)*2.0**e)**2)))[:3]

def calibrate(p,xv,yv,bits):
    """Select layer scales on held-out TRAIN validation only; no test leakage."""
    xe = -(bits-1)
    xq = quantize(xv,xe,bits)
    _,hi = limits(bits)
    best = None
    best_key = (-1.0,-float("inf"))
    e1s = candidate_exponents(p["w1"],bits)
    e2s = candidate_exponents(p["w2"],bits)
    for e1 in e1s:
        w1 = quantize(p["w1"],e1,bits)
        b1 = bias_quantize(p["b1"],xe+e1)
        z1 = dense_mac(xq,w1,b1)
        h_real = np.maximum(z1,0)*2.0**(xe+e1)
        # Choose candidate shifts around a percentile-based activation range.
        center = int(np.ceil(np.log2(max(float(np.percentile(h_real,99.5)),1e-12)/hi)))
        for he in sorted(set(max(xe+e1,center+d) for d in (-2,-1,0,1))):
            h = requantize_relu(z1,he-xe-e1,bits)
            for e2 in e2s:
                q = make_params(p,bits,xe,e1,he,e2)
                check_bounds(q)
                logits = dense_mac(h,q.w2,q.b2)
                pred = logits.argmax(axis=1)
                acc = float(np.mean(pred==yv))
                # Accuracy first; break ties using hidden quantization error.
                # Tie breaker uses hidden quantization error, no test data.
                error = float(np.mean((h_real-h*2.0**he)**2))
                key = (acc,-error)
                if key>best_key:
                    best,best_key = q,key
    if best is None:
        raise RuntimeError("Scale calibration failed")
    return best,best_key[0]
