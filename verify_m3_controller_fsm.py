"""IDLE entry points for M3."""
import verification_common as _common

def generate():
    _common.generate("M3")

def compare():
    return _common.compare("M3")

def set_trace(path):
    _common.set_trace(path)
