# Benchmarks

The portable C MAC baseline independently checks the board integer arithmetic
against the matched data.h. From repository root, with GCC:

```bash
gcc -std=c11 -O2 -Ifirmware/src benchmarks/baseline.c benchmarks/test_host.c -o ps4-baseline
./ps4-baseline
```

Use the compilation command in a C toolchain terminal. This is a host-side
numerical check, **not a measured ARM speed comparison**. For ARM benchmark,
import these C files, with data.h, into a separate standalone Cortex-A9
application; select a timer supported by its generated BSP; time repeated
inferences, warm-up and report cycles/time separately from UART; compare against
the actual PL kernel cycles and DMA round-trip time. Use the same model,
inputs, precision and post-processing. Report CPU compiler options.

The supplied `docs/evidence/board-reference-metrics.csv` is generated from
the board model reference, not a hardware benchmark log. The results from
the original physical board user screenshots are listed in the root README.
