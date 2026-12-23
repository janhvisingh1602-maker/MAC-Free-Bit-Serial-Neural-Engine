`timescale 1ns/1ps
(* use_dsp="yes" *)
module mac_baseline(input wire clk,rst,init,step,
    input wire signed [7:0] x,input wire [127:0] weights,
    input wire [511:0] biases,output wire [511:0] sums);
    genvar g;
    generate for(g=0;g<16;g=g+1) begin : mac
        reg signed [31:0] acc;
        wire signed [7:0] w=$signed(weights[(g<<3)+:8]);
        always @(posedge clk) begin
            if(rst) acc<=0;
            else if(init) acc<=biases[(g<<5)+:32];
            else if(step) acc<=acc+x*w;
        end
        assign sums[(g<<5)+:32]=acc;
    end endgenerate
endmodule
