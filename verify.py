"""Exhaustive arithmetic verification plus intermediate network assertions."""
import numpy as np
from .fixed import signed_serial_product, limits, requantize_relu, infer, quantize

def exhaustive_products(bits):
    lo,hi = limits(bits)
    count = 0
    for x in range(lo,hi+1):
        for w in range(lo,hi+1):
            expected = x*w
            actual = signed_serial_product(x,w,bits)
            if expected != actual:
                raise AssertionError(f"INT{bits}: {x} x {w}: {actual} != {expected}")
            count += 1
    return count

def verify_network(xq,p):
    a = infer(xq,p,serial=False)
    b = infer(xq,p,serial=True)
    checks = {}
    for key in a:
        if not np.array_equal(a[key],b[key]):
            mismatch = tuple(np.argwhere(a[key]!=b[key])[0])
            raise AssertionError(f"INT{p.bits} {key}: first mismatch at {mismatch}: {a[key][mismatch]} vs {b[key][mismatch]}")
        checks[key] = {"values_compared":int(a[key].size),"mismatches":0,"status":"PASS"}
    return a,checks

def verify_primitives():
    for bits in (4,8):
        lo,hi = limits(bits)
        assert quantize(np.array([-1000.,-0.5,0.5,1.5,1000.]),0,bits).tolist() == [lo,0,0,2,hi]
        source = np.array([-2147483648,-3,0,1,2,3,5,10000,2147483647],dtype=np.int64)
        for shift in (0,1,2,7,15,30):
            expected = np.array([min(hi,max(0,int(v)) if shift==0 else (max(0,int(v))+(1<<(shift-1)))//(1<<shift)) for v in source])
            assert np.array_equal(requantize_relu(source,shift,bits),expected)
    scores = np.array([[-9,-3,-5,-3],[-7,-8,-6,-9],[0,0,0,0]])
    assert scores.argmax(axis=1).tolist()==[1,2,0]
    return {"quantization_range_and_ties":"PASS","relu_scaling_rounding_saturation":"PASS","argmax_negative_scores_and_ties":"PASS"}
