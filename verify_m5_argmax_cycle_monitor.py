"""IDLE entry points for M5."""
import verification_common as _common

def generate():
    _common.generate("M5")

def compare():
    return _common.compare("M5")

def set_trace(path):
    _common.set_trace(path)
