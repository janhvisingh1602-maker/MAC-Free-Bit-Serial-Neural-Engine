// 16 independent 2048x8 synchronous BRAMs. Address bit 10 selects model.
module bram_serializer(input wire clk,
    input wire wr, input wire [3:0] lane,
    input wire [10:0] waddr, raddr, input wire [7:0] wdata,
    input wire act_wr, input wire [9:0] act_waddr, act_raddr,
    input wire [7:0] act_wdata, output reg [7:0] activation,
    input wire [2:0] bit_index, output wire [15:0] bitplane,
    output wire [127:0] weights);
    genvar g;
    generate for(g=0;g<16;g=g+1) begin : bank
        (* ram_style="block" *) reg [7:0] mem [0:2047];
        reg [7:0] q;
        always @(posedge clk) begin
            if(wr && lane==g) mem[waddr]<=wdata;
            q<=mem[raddr];
        end
        assign weights[(g<<3)+:8]=q;
        assign bitplane[g]=q[bit_index];
    end endgenerate
    (* ram_style="block" *) reg [7:0] acts [0:1023];
    always @(posedge clk) begin
        if(act_wr) acts[act_waddr]<=act_wdata;
        activation<=acts[act_raddr];
    end
endmodule
