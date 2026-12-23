# Review 3 status and provenance

- Stage 1: original Python training, all exports and tests retained; 13 tests
  and both full 10,000-image export checks rerun during repository assembly.
- Board revision: original pasted RTL includes an integrated registered ArgMax
  reduction; archive's external source paths relocated. The uploaded BRAM
  serializer was retained. No original source files are fabricated from a bitstream.
- Prior experiments: legacy_cosim/ and legacy_python/ preserve independent
  older fixtures, which can show INT4 sample 0 skip=1168 rather than the current
  board's 1162. Their values must not be mixed with firmware/src/data.h.
- Module verification: original directed harness is available. Do not claim
  those checks have the same coverage as the separate four-PE Stage 1 example.
- Hardware: original reports and archived XSA/bitstream retained; review 3
  recorded successful board UART and GUI tests. The latest locally edited GUI
  file and newer local XSA were not uploaded; archived custom GUI is used.
- Review 3 presentation:
  https://chatgpt.com/space/page_15101adaf10c8191a8aa9c886931f4b6
  (access may be limited to the owner; no PPTX export included.)
- Remaining work: ARM latency/throughput, DMA overhead, larger hardware set,
  power measurement, external timing constraints. The slides contain an
  illustrative timing figure, not a captured Vivado waveform.
- Original review 2 report and architecture illustrations are historical;
  consult current RTL and board reference for the final design.
