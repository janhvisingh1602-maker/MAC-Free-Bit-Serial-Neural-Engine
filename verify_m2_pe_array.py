"""IDLE entry points for M2."""
import verification_common as _common

def generate():
    _common.generate("M2")

def compare():
    return _common.compare("M2")

def set_trace(path):
    _common.set_trace(path)
