PS4 CUSTOM IMAGE UPDATE — keep the working bitstream and data.h unchanged

1. Close the existing dashboard and disconnect the Vitis Serial Monitor.
2. Back up the original C file outside src. Replace ONLY src/main.c with
   the main.c supplied here. Do not add a second main C file.
3. Build and Run the existing Vitis application (ZedBoard, existing XSA).
   Its startup message now includes CUSTOM_UART_V1.
4. In Windows CMD, cd to this extracted folder.
   python -m pip install pyserial pillow numpy
   python reference.py
   python custom_dashboard.py
5. First select exact sample 0. It bypasses drawing preprocessing.
   Set SW0=0, select INT4 and run. Expected: pred 7, 1162 cycles, PASS.
   Set SW0=1, select INT8 and run. Expected: pred 7, 1690 cycles, PASS.
6. Select another sample or draw a digit. Enter its true label; upload
   supports white-on-black or check inversion for black ink on white.
   Compare FPGA output against integer reference for the same input.
   Classification accuracy and arithmetic comparison are different.
7. Existing GUI and original commands still work, but use only one UART
   client at a time. Custom runs use their own explicit skip setting.
   PL counters count custom inferences too; label must be a digit 0-9.

Partial UART transfer or packet errors: close Python, reset/reprogram PL
and restart Vitis application before retrying. The C line reader waits
for the newline; do not interrupt during upload.
No target build or live custom hardware test was possible in preparation.
Offline tests verify packing, logits, hidden, predictions, cycle counts
against all ten original data.h samples in both precision modes.
