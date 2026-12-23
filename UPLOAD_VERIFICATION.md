# Upload package verification

Checked on 2026-12-23. Original project files preserved byte-for-byte; ZIP root flattened for direct repository upload.

- Python unit tests: 13/13 passed.
- Stage 1 export verification: 10,000 images per precision passed bit-exact checks (software, not board accuracy).
- Board reference fixtures: header and NPZ comparison passed.
- Host C baseline: all ten predictions, hidden values and logits matched for both INT4 and INT8.
- Vivado/Vitis, RTL simulator and physical board were not rerun in this packaging session.

No license added; review team and third-party redistribution permissions before public release.
