"""Small manually checkable signed INT4 neuron."""
from stage1.fixed import signed_serial_product
x = [5,3,2]
w = [-3,4,2]
bias = 1
golden = bias
serial = bias
for a,b in zip(x,w):
    expected=a*b
    actual=signed_serial_product(a,b,4)
    assert expected==actual
    golden+=expected
    serial+=actual
    print(f"input {a:2d}, weight {b:2d}: golden {expected:3d}, serial {actual:3d}")
assert golden==serial==2
print("Neuron golden output =",golden)
print("Neuron bit-serial output =",serial)
print("PASS")
