PS4 ZedBoard Vitis standalone application
=========================================
Files to import into the Vitis application src folder:
  src/main.c
  src/data.h

Data is generated from your uploaded MAC_FREE_STAGE1 exports. Ten MNIST
samples are included. The reference follows the pasted accelerator_top and
activation_argmax RTL (arithmetic right shift with truncation and saturation).
Stage 1 uses rounding, so its hidden values/logits may differ. This reference
is not evidence of a passing hardware run.

Hardware requirements
- Zynq-7000 Cortex-A9 standalone BSP, UART stdin/stdout.
- AXI DMA with MM2S and S2MM enabled, simple mode (scatter gather disabled).
- DMA length register width at least 16 bits: one model packet is 51,336 bytes.
  If the existing design has a smaller limit, change the DMA configuration
  in Vivado, regenerate the bitstream and export a new XSA before rebuilding
  the Vitis platform.
- DMA connected to DDR via PS HP, and streams connected to accelerator.
- Link application .bss/heap/stack in DMA-accessible DDR, not OCM.
- SW0 connected to sw0, correct board pin constraints, 100 MHz clock as in RTL.
- The DMA register instance must be discoverable in BSP xparameters.h. If the
  compile-time identifier differs, adapt init_dma() to the generated BSP.
- Model transfers use one TLAST per packet. Input TKEEP must be 0xF.

Build/run
1. Create a standalone Zynq Cortex-A9 platform from your bitstream XSA.
2. Create an empty application, import main.c and data.h, and build.
3. Program the FPGA and initialize the PS using the platform hardware launch.
4. Open the board's UART (typically 115200 8N1, match BSP settings).
5. Run the ELF. Set SW0=0, type 4 then Enter. For INT8 set SW0=1 and type 8.
   n selects next sample; z toggles zero skipping; q exits.
6. Check the output packet, prediction, logits, hidden values and cycle count.
   If a DMA timeout or protocol error occurs, reset/reprogram the PL and
   restart the app. Check DMA length width, address map, resets and SW0.

The host reference and packet generator use only Python standard library.
Optional regeneration from the Stage 1 root:
  python tools/generate_data.py C:/path/to/MAC_FREE_STAGE1 --samples 10
  python tools/check_packets.py C:/path/to/MAC_FREE_STAGE1

The application has not been compiled with your Vitis BSP or tested on the
physical board. Generated reference checks were run on the host. Check your
specific DMA instance identifier and hardware configuration at build time.

Revision 2 removes xtime_l.h and uses bounded DMA polling. No timer measurement is reported.
