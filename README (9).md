# Vivado and hardware platform

The source archive contains the original PS4.xpr, block design, IP configuration
files, generated HDL wrapper and board constraints. External Windows paths in
the XPR were changed to relative repository paths, and the workstation-specific
board repository path was removed. Numerical RTL is from the user's pasted
original RTL, with the separately uploaded BRAM serializer used unchanged.
The original Vivado ZIP did not include the external RTL files, so exact
source-to-bitstream identity cannot be independently proved.

## Use archived hardware without rebuilding

Open Vitis Unified IDE 2026.1 and create a platform component with the
`export/ps4_system.xsa` file. The archived XSA contains a bitstream.
`ps4_system_wrapper.xsa` and `ps4_system_wrapper.bit` are also archived
from the original Vivado project; do not mix hardware and BSP revisions.
These exports predate the later on-workstation export shown in the user's
Vitis setup. If a newer board-tested XSA is available, use that instead.

## Rebuild

1. Install the ZedBoard board definition (Digilent ZedBoard, xc7z020clg484-1).
2. Open `vivado/PS4.xpr` in Vivado 2026.1.
3. Check the design sources and validate `ps4_system.bd`.
4. Confirm FCLK_CLK0 is 100 MHz, MM2S/S2MM width 32, DMA simple mode,
   address 0x40400000, DDR via HP0, and DMA length at least 16 bits.
5. Generate output products, run synthesis/implementation, generate bitstream.
6. Export hardware including the bitstream, then rebuild the Vitis platform.

Optional Tcl launcher, with other projects closed:
`source {<repo>/hardware/vivado/rebuild.tcl}`.
The relocation/rebuild script was not executed against Vivado in this environment.
The original project's timing report closes internal timing; missing external
I/O delays should be resolved before claiming full constraint coverage.

Archived text reports retain numerical results; local hostname and absolute
personal project paths are redacted.
