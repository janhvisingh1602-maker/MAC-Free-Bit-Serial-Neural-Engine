#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "xparameters.h"
#include "xaxidma.h"
#include "xil_cache.h"
#include "xil_printf.h"
#include "xstatus.h"
#include "data.h"

static XAxiDma dma;
/* DMA buffers must reside in DMA-accessible DDR. */
static uint32_t tx[MODEL_WORDS] __attribute__((aligned(64)));
static uint32_t rx[32] __attribute__((aligned(64)));

static int init_dma(void)
{
    XAxiDma_Config *cfg;
#ifdef SDT
    /* AXI DMA S_AXI_LITE address from the supplied Vivado Address Editor. */
    cfg = XAxiDma_LookupConfig((UINTPTR)0x40400000u);
#elif defined(XPAR_AXIDMA_0_DEVICE_ID)
    cfg = XAxiDma_LookupConfig(XPAR_AXIDMA_0_DEVICE_ID);
#elif defined(XPAR_AXI_DMA_0_DEVICE_ID)
    cfg = XAxiDma_LookupConfig(XPAR_AXI_DMA_0_DEVICE_ID);
#else
#error Locate the AXI DMA device ID in your generated xparameters.h
#endif
    if (!cfg || XAxiDma_CfgInitialize(&dma, cfg) != XST_SUCCESS ||
        XAxiDma_HasSg(&dma)) return -1;
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DMA_TO_DEVICE);
    XAxiDma_IntrDisable(&dma, XAXIDMA_IRQ_ALL_MASK, XAXIDMA_DEVICE_TO_DMA);
    return 0;
}

static int wait_idle(int direction)
{
    /* Bounded polling; iteration count is not a wall-clock duration. */
    unsigned polls = 0;
    while (XAxiDma_Busy(&dma, direction)) {
        if (++polls >= 100000000u) {
            xil_printf("DMA polling limit reached, direction=%d\r\n", direction);
            return -1;
        }
    }
    return 0;
}

static int transmit(unsigned words)
{
    unsigned bytes = words * sizeof(uint32_t);
    Xil_DCacheFlushRange((UINTPTR)tx, bytes);
    if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)tx, bytes,
                              XAXIDMA_DMA_TO_DEVICE) != XST_SUCCESS) {
        xil_printf("MM2S rejected %d bytes; check DMA length width\r\n", (int)bytes);
        return -1;
    }
    return wait_idle(XAXIDMA_DMA_TO_DEVICE);
}

static int load_model(const uint32_t *model)
{
    memcpy(tx, model, sizeof(tx));
    return transmit(MODEL_WORDS);
}

static int run_sample(unsigned sample, unsigned bits, int skip)
{
    const uint32_t *logit_ref = bits == 4 ? logits4 : logits8;
    const uint32_t *hidden_ref = bits == 4 ? hidden4 : hidden8;
    const uint32_t *pred_ref = bits == 4 ? pred4 : pred8;
    const uint32_t *cycle_ref = bits == 4 ? cycles4 : cycles8;
    unsigned i, errors = 0;
    tx[0] = skip ? 3u : 4u;
    tx[1] = labels[sample];
    memcpy(tx+2, pixels+sample*784u, 784u*sizeof(uint32_t));
    memset(rx, 0, sizeof(rx));
    Xil_DCacheFlushRange((UINTPTR)rx, sizeof(rx));
    /* Arm receive before transmitting the inference packet. */
    if (XAxiDma_SimpleTransfer(&dma, (UINTPTR)rx, sizeof(rx),
                              XAXIDMA_DEVICE_TO_DMA) != XST_SUCCESS) return -1;
    if (transmit(786u) || wait_idle(XAXIDMA_DEVICE_TO_DMA)) return -1;
    Xil_DCacheInvalidateRange((UINTPTR)rx, sizeof(rx));
    if (rx[31] != 0x50533421u || rx[4] != bits || rx[0] > 9u) {
        xil_printf("Packet error: mode=%d pred=%d marker=%08x\r\n",
                   (int)rx[4], (int)rx[0], (unsigned)rx[31]);
        return -1;
    }
    for (i=0; i<10; ++i)
        if (rx[5+i] != logit_ref[sample*10u+i]) ++errors;
    for (i=0; i<16; ++i)
        if (rx[15+i] != hidden_ref[sample*16u+i]) ++errors;
    if (rx[0] != pred_ref[sample] || rx[1] != (skip ? cycle_ref[sample] : 800u*bits+8u))
        ++errors;
    xil_printf("Sample=%d label=%d mode=%d pred=%d cycles=%d\r\n",
               (int)sample, (int)labels[sample], (int)bits, (int)rx[0], (int)rx[1]);
    xil_printf("Expected pred=%d skip cycles=%d; mismatches=%d\r\n",
               (int)pred_ref[sample], (int)cycle_ref[sample], (int)errors);
    xil_printf("PL correct=%d total=%d\r\n",
               (int)rx[2], (int)rx[3]);
    xil_printf("Comparison: %s\r\n", errors ? "FAIL" : "PASS");
    return errors ? -1 : 0;
}

int main(void)
{
    int ch, skip = 1;
    unsigned sample = 0;
    xil_printf("\r\nPS4 ZedBoard accelerator\r\n");
    if (init_dma()) {
        xil_printf("DMA initialization failed; simple mode required\r\n");
        return 1;
    }
    if (load_model(model4) || load_model(model8)) goto fail;
    xil_printf("INT4 and INT8 models sent.\r\n");
    for (;;) {
        xil_printf("Set SW0=0 for INT4 or SW0=1 for INT8.\r\n");
        xil_printf("Type 4 or 8 to run current image; n=next; z=skip toggle; q=quit.\r\n");
        ch = getchar();
        if (ch == 'q') return 0;
        if (ch == 'n') {
            sample = (sample+1u) % SAMPLE_COUNT;
            xil_printf("Selected sample %d\r\n", (int)sample);
        } else if (ch == 'z') {
            skip = !skip;
            xil_printf("Zero skipping=%d\r\n", skip);
        } else if (ch == '4' || ch == '8') {
            if (run_sample(sample, ch-'0', skip)) goto fail;
        }
    }
fail:
    xil_printf("Stopped. Reset/reprogram PL and restart the app before retrying.\r\n");
    return 1;
}
