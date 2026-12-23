// Reuse the packet checker with alternating sparse and dense commands.
module tb_toggle;
    tb_accelerator #(.TOGGLE(1)) test();
endmodule
