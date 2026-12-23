# Stage 1 — measured results

Real MNIST, model 784–16–10, seed 42, 20 training epochs, best validation checkpoint.

| Metric | Float32 | INT4 | INT8 |
|---|---:|---:|---:|
| Test accuracy | 95.10% | 90.98% | 95.13% |
| Correct classifications (out of 10,000) | 9,510 | 9,098 | 9,513 |
| Exhaustive signed products | N/A | 256/256 | 65,536/65,536 |
| Integer MAC vs bit-serial, full network | N/A | 10,000/10,000 | 10,000/10,000 |
| Hidden right shift | N/A | 7 | 9 |
| Ideal serial arithmetic cycles (4 PEs) | N/A | 12,736 | 25,472 |
| DSP utilization and hardware power | Not measured | Not measured | Not measured |

## Checkpoint proof

| Checkpoint | Compared integer values per mode | INT4 mismatches | INT8 mismatches |
|---|---:|---:|---:|
| z1 | 160,000 | 0 | 0 |
| relu | 160,000 | 0 | 0 |
| hidden | 160,000 | 0 | 0 |
| logits | 100,000 | 0 | 0 |
| prediction | 10,000 | 0 | 0 |

13 unit tests passed. Both precision modes passed independent export hash, packing, readback and full golden re-verification.

INT4 classification accuracy is 4.15 percentage points below INT8. This is the current quantization trade-off; no minimum accuracy was specified. INT4 could be improved using quantization-aware fine-tuning if necessary. Accuracy is not the same as bit-exact agreement.

The cycle numbers are theoretical and omit BRAM/load/controller overhead. RTL and FPGA have not yet been built or measured.

See stage1_run.log, unit_test_run.log, export_verification.log and outputs/mnist/verification_report.json for actual run evidence.
