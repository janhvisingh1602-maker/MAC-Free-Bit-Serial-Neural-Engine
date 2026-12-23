"""IDLE entry points for M4."""
import verification_common as _common

def generate():
    _common.generate("M4")

def compare():
    return _common.compare("M4")

def set_trace(path):
    _common.set_trace(path)
