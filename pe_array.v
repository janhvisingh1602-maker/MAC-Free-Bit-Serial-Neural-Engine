`timescale 1ns/1ps
(* use_dsp="no" *)
module pe_array(input wire clk,rst,init,step,sign_bit,
    input wire signed [31:0] shifted_x,
    input wire [15:0] bitplane,
    input wire [511:0] biases,
    output wire [511:0] sums);
    genvar g;
    generate for(g=0;g<16;g=g+1) begin : pe
        reg signed [31:0] acc;
        always @(posedge clk) begin
            if(rst) acc<=0;
            else if(init) acc<=biases[(g<<5)+:32];
            else if(step && bitplane[g]) begin
                if(sign_bit) acc<=acc-shifted_x;
                else acc<=acc+shifted_x;
            end
        end
        assign sums[(g<<5)+:32]=acc;
    end endgenerate
endmodule
