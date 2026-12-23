`timescale 1ns/1ps
module precision_controller(
    input  wire clk,
    input  wire rst,
    input  wire sw0,
    input  wire capture,
    output reg  mode8
);
    reg sw_meta, sw_sync;
    always @(posedge clk) begin
        if (rst) begin
            sw_meta <= 1'b0;
            sw_sync <= 1'b0;
            mode8   <= 1'b0;
        end else begin
            sw_meta <= sw0;
            sw_sync <= sw_meta;
            if (capture)
                mode8 <= sw_sync;
        end
    end
endmodule
