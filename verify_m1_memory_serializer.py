"""IDLE entry points for M1."""
import verification_common as _common

def generate():
    _common.generate("M1")

def compare():
    return _common.compare("M1")

def set_trace(path):
    _common.set_trace(path)
