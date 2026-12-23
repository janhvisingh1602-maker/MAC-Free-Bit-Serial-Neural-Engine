`timescale 1ns/1ps
module tb_units;
reg clk=0,rst=1,init=0,step=0,sign=0,sw=0,capture=0;
always #5 clk=~clk;
reg signed [31:0] shifted=0;
reg [15:0] plane=0;
reg [511:0] bias=0;
wire [511:0] sums;
wire mode;
wire [127:0] hidden;
wire [3:0] pred;
reg [4:0] scale=0;
pe_array pe(clk,rst,init,step,sign,shifted,plane,bias,sums);
precision_controller pc(clk,rst,sw,capture,mode);
activation_argmax aa(sums,scale,mode,hidden,pred);
integer a,w,b,i,g;
task product(input integer a,w,b);
begin
    @(negedge clk);init=1;
    @(negedge clk);init=0;step=1;
    for(i=0;i<b;i=i+1)begin
        shifted=a<<<i;plane=(w>>i)&1?16'hffff:0;sign=(i==b-1);
        @(negedge clk);
    end
    step=0;
    for(g=0;g<16;g=g+1)if($signed(sums[(g<<5)+:32])!==a*w)$fatal(1,"PE wrong");
end
endtask
initial begin
    if($test$plusargs("wave")) begin $dumpfile("results/unit_waveform.vcd"); $dumpvars(0,tb_units); end
    repeat(3)@(negedge clk);rst=0;
    for(a=-8;a<8;a=a+1)for(w=-8;w<8;w=w+1)product(a,w,4);
    product(-128,-128,8);product(127,-128,8);product(-23,47,8);
    @(negedge clk);bias=0;bias[31:0]=-20;bias[63:32]=100;bias[95:64]=100;init=1;
    @(negedge clk);init=0;scale=1;#1;
    if(hidden[7:0]!==0 || hidden[15:8]!==7 || pred!==1)$fatal(1,"activation/argmax");
    sw=1;repeat(3)@(negedge clk);capture=1;
    @(negedge clk);capture=0;#1;
    if(!mode || hidden[15:8]!==50)$fatal(1,"mode8");
    sw=0;repeat(4)@(negedge clk);
    if(!mode)$fatal(1,"mode changed without capture");
    $display("ALL UNIT TESTS PASSED");$finish;
end
endmodule
