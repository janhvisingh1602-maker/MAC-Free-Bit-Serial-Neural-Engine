# Vitis firmware

The primary `src/main.c` supports the custom UART upload protocol as well as the
older commands 4, 8, n, z, q. Import only this file and `src/data.h` into a
standalone Cortex-A9 empty application in Vitis. Do not copy the legacy
main.c into the same application or create duplicate main functions.

DMA: simple mode, both channels, 32-bit stream, DMA registers at
0x40400000, DDR-accessible aligned buffers, minimum 16-bit DMA length.
Cache ranges must be flushed before transmission and invalidated after
receive (already handled). UART 115200 8N1. Match SW0 with requested mode.
The software checks packet marker and precision. Firmware has no xtime_l.h
dependency; DMA checks use bounded polling, not elapsed wall-clock time.

## Protocol

- Model: 12,834 32-bit words (51,336 bytes) per precision; header 1 or 2.
- Image: 786 words: command (3 skip or 4 dense), true label, 784 pixels
  (low byte INT4, high byte INT8), TLAST on last word.
- Result: 32 words: prediction, cycles, correct, total, precision,
  10 signed logits, 16 hidden neurons, marker 0x50533421.
- UART custom: send u; wait for CUSTOM READY; send precision, label, skip
  fields, 784 four-digit hex packed pixel words, eight FNV-1a checksum
  hex digits and LF. Wait for CUSTOM RESULT/LOGITS/HIDDEN/END.

Use the supplied board header as-is. The generator in `tools/` can produce
another header from Stage 1 exports; always use an explicit output path
when experimenting, and regenerate the matching GUI reference if changing
model/data. The GUI NPZ and current header were checked bit-for-bit.

If UART is denied, release the COM port from Vitis Serial Monitor, PuTTY,
miniterm or any duplicate dashboard. If a transfer is interrupted, reset PL
and restart the ELF rather than sending another packet into incomplete state.
