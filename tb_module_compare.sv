`timescale 1ns/1ps
module tb_module_compare;
reg clk=0; always #5 clk=~clk;
integer fd, i, k;
reg wr=0, aw=0;
reg [3:0] lane=0;
reg [10:0] wa=7, ra=7;
reg [9:0] aa=3, ar=3;
reg [7:0] wd=0, ad=5;
reg [2:0] bi=0;
wire [7:0] act;
wire [15:0] bp;
wire [127:0] weights;
bram_serializer m1(clk,wr,lane,wa,ra,wd,aw,aa,ar,ad,act,bi,bp,weights);

reg r2=1, init=0, step=0, signbit=0;
reg signed [31:0] shifted=0;
reg [15:0] plane=0;
reg [511:0] biases=0;
wire [511:0] sums;
pe_array m2(clk,r2,init,step,signbit,shifted,plane,biases,sums);

reg r3=1, sw=0, cap=0;
wire mode;
precision_controller m3(clk,r3,sw,cap,mode);

reg r4=1, precision=0;
reg [4:0] shift=1;
reg [3:0] phase=0;
reg [511:0] scores=0;
wire [127:0] hidden;
wire [3:0] comb_pred;
activation_argmax m4(scores,shift,precision,hidden,comb_pred);

reg r5=1, count=0, clear=0, finish=0, m8=0;
reg [3:0] pred=0, label=0;
wire [31:0] cycles, correct, total;
demo_interface m5(clk,r5,count,clear,finish,m8,pred,label,cycles,correct,total);

task precision_tick(input integer rr, ss, cc);
begin
 @(negedge clk); r3=rr;sw=ss;cap=cc;
 @(posedge clk); #1;
 $fdisplay(fd,"M3 %0d %0d %0d %0d",rr,ss,cc,mode);
end
endtask
task demo_tick(input integer rr,co,cl,fi,mm,pp,ll);
begin
 @(negedge clk);r5=rr;count=co;clear=cl;finish=fi;m8=mm;pred=pp;label=ll;
 @(posedge clk);#1;
 $fdisplay(fd,"M5 %0d %0d %0d %0d %0d %0d %0d %0d %0d %0d",
           rr,co,cl,fi,mm,pp,ll,cycles,correct,total);
end
endtask
initial begin
 fd=$fopen("module_trace.txt","w");
 if(!fd) $fatal(1,"Cannot open module_trace.txt");
 repeat(2) @(negedge clk);
 // M1: write 16 banks, then read synchronous memory.
 for(i=0;i<16;i=i+1) begin
  @(negedge clk);wr=1;lane=i;wd=i+1;
 end
 @(negedge clk);wr=0;aw=1;
 @(negedge clk);aw=0;
 for(k=0;k<8;k=k+1) begin
  bi=k;
  @(posedge clk);#1;
  $fdisplay(fd,"M1 %0d %02h %04h %032h",k,act,bp,weights);
  @(negedge clk);
 end
 // M2: 16 different signed INT4 weights, activation = 5.
 for(i=0;i<16;i=i+1) biases[i*32+:32]=i+10;
 r2=0;init=1;
 @(posedge clk);#1;
 $fdisplay(fd,"M2 -1 %0128h",sums);
 @(negedge clk);init=0;step=1;
 for(k=0;k<4;k=k+1) begin
  shifted=5<<<k;signbit=(k==3);
  for(i=0;i<16;i=i+1) plane[i]=((i-8)>>>k)&1;
  @(posedge clk);#1;
  $fdisplay(fd,"M2 %0d %0128h",k,sums);
  @(negedge clk);
 end
 step=0;
 // M3: reset, synchronize, capture, hold and change.
 precision_tick(1,0,0);
 precision_tick(0,1,0);
 precision_tick(0,1,0);
 precision_tick(0,1,1);
 precision_tick(0,0,0);
 precision_tick(0,0,0);
 precision_tick(0,0,0);
 precision_tick(0,0,1);
 // M4: negative values, saturation and equal maxima.
 @(negedge clk);r4=0;
 for(i=0;i<16;i=i+1) scores[i*32+:32]=-100-i;
 scores[0+:32]=-20;scores[32+:32]=100;scores[64+:32]=100;
 precision=0;#1;
 $fdisplay(fd,"M4 4 %032h %0d",hidden,comb_pred);
 precision=1;#1;
 $fdisplay(fd,"M4 8 %032h %0d",hidden,comb_pred);
 // M5: separate per-mode counters.
 demo_tick(1,0,0,0,0,0,0);
 demo_tick(0,0,1,0,0,0,0);
 repeat(5) demo_tick(0,1,0,0,0,0,0);
 demo_tick(0,0,0,1,0,7,7);
 demo_tick(0,0,0,1,1,2,7);
 demo_tick(0,0,0,1,1,7,7);
 demo_tick(0,0,0,0,0,0,0);
 $fclose(fd);
 $display("MODULE TRACE COMPLETE");
 $finish;
end
initial begin #100000; $fatal(1,"timeout");end
endmodule
