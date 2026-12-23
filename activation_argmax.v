`timescale 1ns/1ps
module activation_argmax(input wire [511:0] sums, input wire [4:0] shift,
    input wire mode8, output wire [127:0] hidden, output reg [3:0] prediction);
    genvar g;
    generate for(g=0;g<16;g=g+1) begin : scale
        wire signed [31:0] raw=$signed(sums[(g<<5)+:32]);
        wire signed [31:0] scaled=raw >>> shift;
        wire signed [31:0] limit=mode8 ? 32'sd127 : 32'sd7;
        assign hidden[(g<<3)+:8]=raw<0 ? 8'd0 : scaled>limit ? limit[7:0] : scaled[7:0];
    end endgenerate
    integer i;
    reg signed [31:0] best;
    always @* begin
        best=$signed(sums[31:0]); prediction=0;
        for(i=1;i<10;i=i+1) begin
            if($signed(sums[(i<<5)+:32])>best) begin
                best=$signed(sums[(i<<5)+:32]); prediction=i;
            end
        end
    end
endmodule
