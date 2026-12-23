# MAC-FREE BIT-SERIAL NEURAL COMPUTATION ENGINE
## Stage 1 — verified Python fixed-point golden reference

This is the actual Python implementation and its generated MNIST files for the 24-hour
hackathon. It does **not** contain RTL, a Vivado synthesis result, a bitstream, or a hardware
performance measurement. Those are Stage 2 and Stage 3.

### Quick start (Windows / PowerShell)

Extract the ZIP and open the extracted `MAC_FREE_STAGE1` folder in VS Code.
Open its terminal. Python 3.10–3.12 is recommended. Run:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

No GPU, PyTorch, Vivado, or Docker is required. The project uses NumPy for training and
integer references. It includes the real MNIST dataset, a trained model, and generated
test vectors; installing NumPy is the only dependency setup.

**First verify the included files (no training needed):**

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe verify_exports.py

**Retrain and regenerate all outputs from scratch:**

    .\.venv\Scripts\python.exe run_stage1.py --epochs 20 --mem-samples 100

To regenerate outputs from the bundled float model without training:

    .\.venv\Scripts\python.exe run_stage1.py --reuse-model

If NumPy is already installed, `python` can be used directly instead of the venv executable.
Linux/WSL: substitute `.venv/bin/python`. Always use ordinary Python, not `python -O`,
because some checks use assertions. If you remove the dataset, the script downloads it
from the public MNIST mirror and checks its checksum automatically. The included logs and
outputs reflect a real run; retraining on a different Python/BLAS/platform may yield
slightly different weights or accuracy. Do not mix values from different runs.

For a tiny OFFLINE pipeline test without the real MNIST dataset:

    python run_stage1.py --smoke --epochs 2 --mem-samples 8
    python verify_exports.py --smoke

Smoke data is synthetic; it is written to `outputs/smoke`, never `outputs/mnist`.

### Design specifications

| Item | Value |
|---|---|
| Dataset | MNIST, 28x28 pixels, 10 labels |
| Train/validation/test | 55,000 / 5,000 / 10,000 |
| Model | 784 -> 16 -> 10 MLP, ReLU after layer 1 |
| Trainable weights | 12,704 (12,544 + 160) |
| Biases | 26 (16 + 10) |
| Quantized operands | Signed INT4 or INT8, zero point 0 |
| Numeric scale | Power of two; layer-wide |
| Accumulation | Signed INT32, checked against conservative partial-sum bound |
| Serial algorithm | LSB-first, add lower bit contributions and subtract sign-bit contribution |
| Classifier | ArgMax over 10 signed layer-2 logits (lowest index on ties) |
| Intended RTL PE array | 4 PEs, reused for both layers |
| Storage | Sign-extended byte per operand in both modes, 32-bit bias |
| Clock | 100 MHz target, not measured |

### Python architecture and verification

    Real MNIST
        |
        +-- Train split (55,000) --> Float32 MLP (Adam + cross entropy)
        |                                |
        +-- Validation split (5,000) --> Select best checkpoint;
        |                                calibrate power-of-two scales
        |                                |
        |                          Separate INT4 / INT8 parameters
        |
        +-- Test split (10,000) ---> Quantized test input, shared weights and biases
                                         |
                +------------------------+------------------------+
                |                                                 |
        A: integer MAC golden                       B: bit-serial shift-and-add
        dense1 -> ReLU -> shift/saturate             dense1 -> ReLU -> shift/saturate
        -> dense2 -> ArgMax                        -> dense2 -> ArgMax
                |                                                 |
                +------------------ compare ----------------------+
                 z1, ReLU, hidden, logits, prediction
                                    |
                              PASS -> export
                       .mem / .bin / .csv / .npz

Golden A uses independent NumPy integer matrix multiplication. Reference B computes
signed bit-plane sums using only mask, shift, addition and subtraction in its arithmetic
kernel. The scalar PE function is exhaustively checked independently, and the fast
bit-plane implementation is checked against scalar signed products in unit tests.
The vectorized plane implementation reorders terms for software speed; it does not model
all BRAM or controller cycles. The cycle trace file models the actual per-feature
LSB-first serial sequence for one PE, including its initial bias.

A wrong MNIST classification may still pass bit-exact verification if both implementations
agree. Accuracy is correctness against the dataset label; bit-exact means the arithmetic
matches. Do not confuse the two.

### What files to inspect

- `models/mnist_float32.npz`: trained Float32 model (best validation checkpoint).
- `stage1/data.py`: MNIST loader and checksum validation.
- `stage1/model.py`: 784-16-10 training, backpropagation and Adam.
- `stage1/fixed.py`: calibration, quantization, integer reference, serial reference.
- `stage1/verify.py`: exhaustive signed products and layer checkpoint comparison.
- `stage1/export.py`: memory/binary generation, BRAM packing and self-checks.
- `tests/test_stage1.py`: self-checking unit tests.
- `run_stage1.py`: full Stage 1 workflow.
- `verify_exports.py`: verify existing data, hashes, packing, arithmetic and golden outputs.
- `example_single_neuron.py`: small example you can manually calculate.
- `RTL_CONTRACT.md`: exact numerical and memory interface for Stage 2.
- `outputs/mnist/accuracy_report.csv`: real measured test accuracy.
- `outputs/mnist/verification_report.json`: exhaustive and full-network results.
- `outputs/mnist/training_history.csv`: per-epoch loss and validation accuracy.
- `outputs/mnist/int4/`, `outputs/mnist/int8/`: actual quantized weights, biases,
  golden outputs, and inputs.
- `stage1_run.log`, `unit_test_run.log`, `export_verification.log`: console evidence.
- `RESULTS.md`: measured Stage 1 results and verification coverage.

Each precision's .mem files contain weights, biases and the first 100 MNIST test images
in the official test order, for manageable Verilog simulation. The .bin inputs and golden
arrays cover all 10,000 test images; use them later in the ARM/FPGA demonstration.
Set --mem-samples to a larger number if needed. `verify_exports.py` validates every
bundled exported file by SHA-256 and recomputes all predictions and intermediate values.
Use `outputs/mnist` only when building Stage 2.

### Stage 1 completion checklist

- [x] Verify real MNIST dataset and split.
- [x] Train Float32 MLP.
- [x] Generate signed INT4/INT8 weights, input vectors, biases and scales.
- [x] Verify every signed 4-bit and 8-bit operand pair.
- [x] Verify bias accumulation, ReLU, rounding, saturation, ArgMax, overflow guard.
- [x] Match integer and bit-serial network outputs at all 5 checkpoints.
- [x] Export stage-2 .mem files and stage-3 DMA binaries; read back and verify.
- [ ] Stage 2: implement and simulate actual gates/PE/RTL against golden vectors.
- [ ] Stage 2: synthesize and demonstrate zero DSP48E1 and no inferred multiplier.
- [ ] Stage 3: AXI DMA, slide switch, actual FPGA performance/accuracy, ARM baseline.

### Dataset credit

MNIST handwritten digit database — Yann LeCun, Corinna Cortes, Christopher J.C. Burges.
Original dataset page: http://yann.lecun.com/exdb/mnist/
Public dataset files retrieved from:
https://storage.googleapis.com/cvdf-datasets/mnist/
The dataset files are intact compressed IDX files; the project verifies their published
MD5 checksums before reading them. See `dataset/README.md`.
