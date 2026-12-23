"""Unit tests independent of dataset/training. Run with unittest discover."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from stage1.fixed import (signed_serial_product,limits,quantize,requantize_relu,
                         dense_mac,dense_serial,QParams,check_bounds,infer)
from stage1.verify import exhaustive_products, verify_primitives,verify_network
from stage1.export import pack_weights,pack_words,unpack_weights,write_mem,check_mem,export_mode

class Arithmetic(unittest.TestCase):
    def test_exhaustive_int4(self):
        self.assertEqual(exhaustive_products(4),256)
    def test_exhaustive_int8(self):
        self.assertEqual(exhaustive_products(8),65536)
    def test_example_and_minimum(self):
        self.assertEqual(signed_serial_product(5,-3,4),-15)
        self.assertEqual(signed_serial_product(-8,-8,4),64)
        self.assertEqual(signed_serial_product(-128,-128,8),16384)
        with self.assertRaises(ValueError):
            signed_serial_product(8,7,4)
    def test_primitives(self):
        self.assertTrue(all(v=="PASS" for v in verify_primitives().values()))
    def test_dense_random_signed_and_bias(self):
        rng=np.random.default_rng(11)
        for bits in (4,8):
            lo,hi=limits(bits)
            x=rng.integers(lo,hi+1,(10,31))
            w=rng.integers(lo,hi+1,(4,31))
            b=np.array([-20,4,50,-40])
            scalar=np.array([[int(b[i])+sum(signed_serial_product(int(a),int(c),bits)
                            for a,c in zip(row,w[i])) for i in range(len(w))] for row in x])
            np.testing.assert_array_equal(dense_mac(x,w,b),scalar)
            np.testing.assert_array_equal(dense_serial(x,w,b,bits),scalar)
    def test_rounding_boundary(self):
        z=np.array([-5,-1,0,1,2,3,4,5,13,15,17,100])
        np.testing.assert_array_equal(requantize_relu(z,1,4),[0,0,0,1,1,2,2,3,7,7,7,7])

class Network(unittest.TestCase):
    def params(self,bits):
        rng=np.random.default_rng(42)
        lo,hi=limits(bits)
        return QParams(bits,-3,-2,0,-2,rng.integers(lo,hi+1,(16,784)),
                       rng.integers(-100,100,16),rng.integers(lo,hi+1,(10,16)),
                       rng.integers(-100,100,10))
    def test_random_network_both_modes(self):
        for bits in (4,8):
            p=self.params(bits)
            lo,hi=limits(bits)
            x=np.random.default_rng(9).integers(lo,hi+1,(12,784))
            _,checks=verify_network(x,p)
            self.assertTrue(all(v["mismatches"]==0 for v in checks.values()))
    def test_argmax_tie_negative(self):
        p=self.params(4)
        p.w1[:]=0;p.b1[:]=0;p.w2[:]=0;p.b2[:]=[-5,-3,-3,-8,-9,-9,-9,-9,-9,-9]
        out,_=verify_network(np.zeros((1,784),dtype=np.int64),p)
        self.assertEqual(out["prediction"][0],1)
    def test_overflow_guard(self):
        p=self.params(8)
        p.b1[0]=(1<<31)-1
        with self.assertRaises(OverflowError):
            check_bounds(p)
    def test_invalid_shift(self):
        p=self.params(4);p.h_exp=-40
        with self.assertRaises(ValueError):
            check_bounds(p)

class Export(unittest.TestCase):
    def test_packed_weights_and_padding(self):
        w=np.arange(160,dtype=np.int16).reshape(10,16)-80
        words=pack_words(pack_weights(w))
        self.assertEqual(len(words),48)
        np.testing.assert_array_equal(unpack_weights(words,10,16),w)
        self.assertEqual(int(words[0])&255,int(w[0,0])&255)
        self.assertEqual(int(words[32])>>16,0)
    def test_mem_twos_complement(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"test.mem"
            write_mem(path,[-128,-1,0,127],8)
            self.assertEqual(path.read_text().splitlines(),["80","FF","00","7F"])
            check_mem(path,[-128,-1,0,127],8)
    def test_export_4_and_8_bit(self):
        for bits in (4,8):
            p=Network().params(bits)
            x=np.ones((2,784),dtype=np.int64)
            golden,_=verify_network(x,p)
            with tempfile.TemporaryDirectory() as d:
                self.assertEqual(export_mode(d,p,x,np.array([1,2]),golden,2),2)
                self.assertEqual((Path(d)/"weights_l2_dma.bin").stat().st_size,192)

if __name__=="__main__":
    unittest.main()
