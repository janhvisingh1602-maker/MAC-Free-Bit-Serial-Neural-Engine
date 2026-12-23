PS4 original pasted RTL — directed XSim / IDLE comparison

The RTL module bodies were extracted from your Pasted text(1).txt.
The provided PS4.zip referenced external RTL and did not include those source
files. The pasted text supplies them. The testbench tb_module_compare.sv
is a directed verification harness from the earlier verification package,
connected to the pasted RTL. It does not run the full MNIST regression.

1. Extract this ZIP to C:\Zed\OriginalPS4Check (or another folder).
2. Save your current Vivado project. In the Tcl Console enter close_project.
3. In that console source the script using your actual extracted path, e.g.
   source C:/path/to/repo/verification/modules/run_in_vivado.tcl
   The script creates a separate simulation project, runs XSim, and copies
   module_trace.txt beside the Python files. It does not edit your project.
   Check the Tcl log for errors before continuing.
4. Open IDLE. Use the actual folder containing module_trace.txt:
   import sys
   sys.path.insert(0, r"C:\path\to\repo\verification\modules")
   import verify_m1_memory_serializer as m1
   import verify_m2_pe_array as m2
   import verify_m3_controller_fsm as m3
   import verify_m4_relu_scaler as m4
   import verify_m5_argmax_cycle_monitor as m5
   m1.generate()
   m1.compare()
   Repeat generate and compare for m2, m3, m4, m5.

If the trace is elsewhere, use m1.set_trace(r"C:\full\path\module_trace.txt")
before comparing. This sets the path for all five modules.
The M3 test covers the precision synchronizer, not the accelerator FSM.
M4 includes combinational activation and ArgMax. M5 covers counters.
The checker reports NOT_RUN without a trace. PASS requires matching values.
No Vivado installation was available during package creation, so XSim execution
and RTL agreement remain to be confirmed on your machine. Counts reflect
directed tests and will differ from the large Stage 1 regression screenshot.
The original accelerator_top and tb_accelerator/tb_units are also included for
reference; the directed simulation above uses only the five leaf modules.

Repository note: original RTL is at ../../rtl; only the module-specific bench is
local here. For full packet simulation, use scripts/run_rtl.py from the repo root.
