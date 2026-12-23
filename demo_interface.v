`timescale 1ns/1ps
module demo_interface(input wire clk,rst, counting,clear_cycles,finish,mode8,
    input wire [3:0] pred,label,
    output reg [31:0] cycles,
    output wire [31:0] correct,total);
    reg [31:0] c4,c8,n4,n8;
    assign correct=mode8?c8:c4;
    assign total=mode8?n8:n4;
    always @(posedge clk) begin
        if(rst) begin cycles<=0;c4<=0;c8<=0;n4<=0;n8<=0;end
        else begin
            if(clear_cycles) cycles<=0;
            else if(counting) cycles<=cycles+1'b1;
            if(finish) begin
                if(mode8) begin n8<=n8+1'b1;if(pred==label)c8<=c8+1'b1;end
                else begin n4<=n4+1'b1;if(pred==label)c4<=c4+1'b1;end
            end
        end
    end
endmodule
