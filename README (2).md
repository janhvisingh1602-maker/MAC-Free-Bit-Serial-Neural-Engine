# MAC-Free Bit-Serial Neural Computation Engine | GenZed PS4

An FPGA neural-network accelerator for handwritten digit recognition on the
Digilent ZedBoard (Zynq-7000 XC7Z020). The 784 → 16 → 10 MLP uses 16
bit-serial processing elements, runtime-selectable INT4/INT8 precision,
signed shift/add accumulation, and exact zero-activation skipping.
The ARM processor sends model and image packets over AXI DMA. A Python GUI
draws or uploads 28×28 digit images and compares physical FPGA results with
an independent integer model.

![Live hardware inference and Python agreement](docs/evidence/custom-digit-hardware.webp)

## 1. Architecture

```mermaid
flowchart LR
    A[Python GUI] <-->|UART 115200| B[ARM Cortex-A9]
    B <-->|DDR / AXI GP0| C[AXI DMA]
    C -->|MM2S| D[PL accelerator]
    D -->|S2MM| C
    subgraph PL[100 MHz PL]
      E[M1 BRAM serializer] --> F[M2 16 bit-serial PEs]
      F --> G[M4 ReLU / ArgMax]
      H[M3 Precision controller] --> F
      G --> I[M5 Demo / counters]
    end
    D --- E
```

| RTL module | Function |
|---|---|
| `bram_serializer.v` | 16 independent weight banks, activation memory, selected weight bit plane |
| `pe_array.v` | 16 signed 32-bit shift/add accumulators; subtract sign-bit contribution |
| `precision_controller.v` | Synchronize SW0 and capture mode at inference boundary |
| `activation_argmax.v` | ReLU, arithmetic right shift, saturation; signed ArgMax support |
| `demo_interface.v` | Cycle and per-mode correctness counters |
| `accelerator_top.v` | AXI-Stream packet FSM, exact zero skipping, registered ArgMax reduction |
| `mac_baseline.v` | Optional multiplication-based RTL comparison mode (not active in zero-DSP design) |

## 2. Results

Archived routed Vivado reports: [utilization](hardware/reports/utilization.rpt)
and [timing](hardware/reports/timing.rpt).

| Metric | Result |
|---|---:|
| Target PL clock | 100 MHz |
| WNS / WHS | +0.724 ns / +0.036 ns |
| TNS / THS | 0 ns / 0 ns |
| LUTs | 5,905 / 53,200 (11.10%) |
| Registers | 6,692 / 106,400 (6.29%) |
| BRAM tiles | 10.5 / 140 (7.50%) |
| DSP48 | 0 / 220 |

Final firmware's ten embedded samples, independently verified against its
stored reference arrays. Core latency is cycles / 100 MHz, **not UART or DMA
round-trip latency**. Reference values are not a claim that every sample was
rerun on physical hardware during repository assembly.

| Metric | INT4 | INT8 |
|---|---:|---:|
| Dense cycles | 3,208 | 6,408 |
| Mean skip cycles | 1,210 | 1,830 |
| Dense core latency | 32.08 µs | 64.08 µs |
| Mean skip core latency | 12.10 µs | 18.30 µs |
| Skip vs dense speedup | 2.65× | 3.50× |
| Reference label accuracy (10 samples) | 10/10 | 9/10 |

Physical ZedBoard UART evidence for sample 0: INT4 skip 1,162 cycles,
INT4 dense 3,208 cycles, INT8 skip 1,690 cycles, INT8 dense 6,408 cycles;
each reported PASS with zero numerical mismatches. A custom drawn digit
2 returned FPGA=2 and Python=2, 2,166 cycles, zero mismatches. Its screenshot
shows a stale true-label entry (7), so reference PASS is independent of the
GUI's classification-status label.

ARM-native latency, full-dataset *hardware* accuracy, end-to-end FPS and
measured board power are not yet available. The archived Vivado power report
is an estimate. See [benchmark notes](benchmarks/README.md).

## 3. Repository layout

```text
rtl/                   Board revision, recovered original sources
training/              Original Stage 1 model, exports, Python tests
verification/modules/  Five original leaf-module XSim/IDLE checks
verification/end_to_end/  Portable RTL packet testbench
verification/legacy_* Older Python / co-simulation experiments
hardware/vivado/       Original Vivado project + BD, XCI, constraints
hardware/export/       Archived XSA files and routed bitstream
hardware/reports/      Archived routed reports
firmware/src/          Vitis CUSTOM_UART_V1 main.c and matching data.h
firmware/legacy/       Prior fixed-sample-only main.c
firmware/tools/        Generate/check firmware data from Stage 1
gui/custom/            Custom digit GUI and exact board-model reference
gui/embedded/          Fixed-sample UART dashboard
benchmarks/            Independent C MAC baseline and comparison
scripts/               Fixture generation and current RTL sim launcher
docs/                  Evidence, architecture, project status
.github/workflows/     Automated Python/C verification
```

## 4. Python verification

From the repository root (Windows CMD, PowerShell, or Linux):

```bash
python -m pip install -r requirements.txt
python scripts/prepare_vectors.py
cd training
python -m unittest discover -s tests -v
python verify_exports.py
cd ..
```

The first command creates current board-model fixtures in `memory/` and checks
every header array against the independent NPZ reference. The Stage 1 golden
test verifies 10,000 test images in each precision using the original rounding
contract. The later board RTL uses truncation; do not mix their checkpoints.
Raw MNIST gzip files are not redistributed here; `training/stage1/data.py`
downloads them with checksum verification if retraining is requested.
The trained model and verified exported test data are included.

## 5. Vivado RTL and hardware

Use Vivado 2026.1 with the ZedBoard board files installed.
From a Vivado-enabled command prompt:

```bash
python scripts/run_rtl.py --sim xsim
```

This uses the root `rtl/` (not the older simulation copy), runs both precision
modes on ten inputs each in skip and dense mode, checks every output packet
word and creates WDBs in `build/xsim/`. Optional Icarus backend:
`python scripts/run_rtl.py --sim icarus`.

For the five independent leaf-module IDLE checks, source
`verification/modules/run_in_vivado.tcl` in the Vivado Tcl Console after
closing any open project. Then follow [module verification instructions](verification/modules/README.txt).
See [hardware setup](hardware/README.md) for opening or rebuilding the actual
Vivado block design, and for using the original XSA.

## 6. Vitis and live hardware GUI

1. Create a standalone Cortex-A9 platform from
   `hardware/export/ps4_system.xsa` (or export a new XSA after rebuilding).
2. Create an empty Vitis application. Import **only** the two files in
   `firmware/src/` into the application source directory.
3. Build, program the PL, initialize the PS and run the ELF.
4. Confirm the serial startup includes `CUSTOM_UART_V1`. Close all other
   serial clients before opening the GUI.
5. Run the custom image GUI from the repository root:

```bash
python gui/custom/custom_dashboard.py
```

Set the correct COM port (COM9 was used in the live demo), SW0=0 for INT4 or
SW0=1 for INT8, and set the true digit label. Draw or upload an image, or
choose an exact bundled test image. Compare FPGA and Python prediction,
hidden activations, logits and cycle count. For an embedded-image-only
dashboard: `python gui/embedded/dashboard.py`.

[Full firmware instructions](firmware/README.md).

## 7. Testing and limitations

Repository assembly reran the 13 Stage 1 Python tests, both original Stage 1
full export verifications, the board fixture self-test, exact firmware
header/NPZ comparison, and independent host C arithmetic checks for both
precisions. Vivado/Vitis and physical hardware were not available in this
environment; rebuilt project, new simulator launcher and target firmware
build must be checked on the ZedBoard workstation. Archived artifacts and
live screenshots are retained as evidence, not new execution claims.

No open-source license is assigned automatically. Confirm team permission,
third-party dataset terms, and AMD generated-artifact redistribution terms
before making the repository public. A private repository is recommended
until that review is complete.

## Compact upload edition

This edition keeps the main RTL, firmware, GUI, reports, training scripts and current testbenches directly visible. To restore the full runnable directory layout, extract each ZIP in `archives/` into the **repository root**, preserving its internal paths, before running the verification or Vivado commands above. The archived files are unchanged. CI is disabled in this compact edition until the archives are extracted and the workflow is restored.
