# Stage 2 RTL interface / bit-exact specification

This document freezes the software reference specification; follow it in Verilog.
All values are signed integers unless a label, address, or class index is stated.
No hardware multiplier is required by the proposed accelerator.

## 1. Neural network

Input image: 784 pixels, row-major flattened, normalized by 255 in Python.
Layer 1: 16 dot products, each with 784 terms and one bias.
Layer 2: 10 dot products, each with 16 terms and one bias.
Four PEs run independent neuron sums for the same activation in parallel.

Layer 1: initialize accumulator to bias -> process all features -> ReLU -> requantize
-> write 16 hidden activations. Layer 2: initialize to new bias -> process hidden features
-> store ten signed 32-bit logits -> ArgMax. DO NOT apply ReLU or requantize layer 2.

## 2. Quantization

For real value r and scale S=2^e, q=clip(round-to-nearest-ties-even(r/S), Qmin, Qmax).
Zero point is always zero. INT4 range -8..7; INT8 range -128..127.
All pixels and post-ReLU hidden activations use nonnegative subset 0..7 or 0..127.
For each mode, the exact exponents and shifts are in int4/quant_params.json and
int8/quant_params.json. Bias scales: e_x+e_w1 and e_hidden+e_w2, respectively.
Layer 2 logits all have the same scale, so signed integer ArgMax is valid.

## 3. PE datapath

Store activation as a sign-extended byte, and sign-extend to a 32-bit register on load.
Store weight as one sign-extended byte; process only its lower B bits (B=4 or 8).
For k from 0 to B-1, take bit0 of weight register and gate shifted activation.
If bit=0 add 0; if bit=1 and k != B-1 add shifted activation;
if bit=1 and k == B-1 subtract shifted activation.
Left shift activation by one, logical right shift weight by one after each serial cycle.
Retain the neuron accumulated sum between features. Initialize to bias ONCE per neuron.

Example 5 * -3 (INT4): bits LSB first 1,0,1,1.
Partial sums from zero: 5,5,25,-15.
For neuron accumulators begin at bias, not zero.

The Python model checks a conservative bound based on each encoded weight and the largest
signed activation magnitude. The model's actual parameters cannot exceed INT32 even in
intermediate signed partial sums. Software uses int64 as a guard; RTL uses signed INT32
accumulators. The rounding addition below should use a sufficiently wide (e.g. 33-bit)
temporary, not overflow a signed 32-bit value.

## 4. ReLU and shift scaling

Given layer1 signed accumulator z and shift s=hidden_exp-input_exp-weight1_exp:

    r = max(z, 0)
    if s > 0:
        rounded = (r + (1 << (s-1))) >> s
    else:
        rounded = r
    h = min(rounded, (1 << (B-1))-1)

Round-half-up is used AFTER ReLU; this is intentionally distinct from the ties-to-even
rule used to quantize offline floats. Use a mode-selected shift and clip upper bound.
All output neuron scores in layer 2 are signed; compare with signed comparisons.
Tie rule: update best class only on strictly greater score, so lowest index wins.
Initialize best score to logit 0, not to zero.

## 5. BRAM, PE lane and DMA layout

Unpacked `weights_l1.mem` is 12,544 lines of byte values; row-major neuron then feature.
`weights_l2.mem` is 160 lines. One byte per weight in both modes. For INT4,
-3 is FD in the byte, low nibble D. Serial computation consumes low 4 bits only.

Preferred layout: `weights_l1_pe4.mem` and `weights_l2_pe4.mem`, one 32-bit hex word
per line. Each word supplies the four weight bytes for one shared activation.
Address order = group-major then feature index.

    word[7:0]   = lane 0 / neuron 4*g+0
    word[15:8]  = lane 1 / neuron 4*g+1
    word[23:16] = lane 2 / neuron 4*g+2
    word[31:24] = lane 3 / neuron 4*g+3

Layer 1 groups 0..3; feature 0..783; address g*784+i (3136 words).
Layer 2 groups 0..2; feature 0..15; address g*16+i (48 words).
Implement the addresses by counters/adders, not RTL multiplication.
Layer2 group 2 lanes 2 and 3 are padding zeros and must be masked in RTL.

DMA weight files are little-endian uint32 with the same words; lane0 goes in first byte.
Bias memory: one signed 32-bit word per neuron, neuron-major, with padding for layer2.
Activation files: image-major, 784 bytes per image. 32-bit AXI stream packs four consecutive
bytes per beat (196 beats per image). INT4 and INT8 input storage is byte-wide for ease
of DMA; no nibble packing implemented. Both precision modes have separate trained
quantized parameter sets (same original Float32 model). Preload both sets into separate
regions. In Stage 3 either preload both precision inputs or guarantee the mode and
input set match at start. Latch active precision during the inference.

## 6. Golden vector shapes

Here N=mem_samples, normally 100. All arrays row-major.

| File | Values per image | Hex digits | Type |
|---|---:|---:|---|
| inputs.mem | 784 | 2 | sign-extended byte |
| labels.mem | 1 | 2 | class label |
| golden_z1.mem | 16 | 8 | signed INT32 |
| golden_relu.mem | 16 | 8 | signed INT32, nonnegative |
| golden_hidden.mem | 16 | 2 | quantized signed byte |
| golden_logits.mem | 10 | 8 | signed INT32 |
| golden_predictions.mem | 1 | 2 | class index 0..9 |

The full test set has 10,000 samples in the binary files. The golden ReLU full array
is recovered as max(0,golden_z1.bin). Files with suffix .bin use raw little-endian
32-bit words for biases and logits/z1 and single bytes for inputs, hidden, labels,
predictions. `layout.json` has exact counts. `sha256.json` detects changes to exported files.

For one image i, ideal testbench indexes:
input i*784; hidden i*16; layer1 accum i*16; logits i*10; prediction i.
Use these as testbench indices; implement synthesis addresses with counters.
Use $readmemh(...) to initialize testbench memory, then compare every checkpoint
with case equality (===) to catch X/Z as well as numerical mismatches.

## 7. Ideal arithmetic cycle count

With four PEs and no load, memory or output overhead:
Layer1 4*784 groups/features, layer2 3*16 groups/features.
INT4: (3136+48)*4 = 12,736 serial arithmetic cycles.
INT8: (3136+48)*8 = 25,472 serial arithmetic cycles.
At hypothetical 100 MHz: 127.36 us and 254.72 us, a 2x arithmetic-only ratio.
Actual RTL / FPGA latency is NOT measured. Report hardware cycles including
controller/BRAM overhead and measure end-to-end latency separately.

## 8. Mandatory next tests

AND/partial-product truth-table, half/full adder, signed PE (all 256 + 65,536 pairs),
shift and serializer timing, accumulator reset/hold/bias, bank mapping, ReLU,
scaling/saturation, signed ArgMax, precision mode latch, controller transitions,
full inference on both modes and switching between modes. Verify no DSP48E1
and no multiplier in synthesis; compare resources/power with standalone MAC baseline.
