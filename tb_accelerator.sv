`timescale 1ns/1ps
module tb_accelerator;
    parameter BASELINE=0;
    parameter DENSE=0;
    parameter TOGGLE=0;
    reg dense_cmd;
    integer zeros, cost, skipped;
    reg clk=0,resetn=0,sw0=0;
    always @(posedge clk) begin
        if(dut.state==4) skipped<=0;
        else if(dut.skip_now) skipped<=skipped+1;
    end
    always #5 clk=~clk;
    reg [31:0] sdata=0;
    reg [3:0] keep=15;
    reg sv=0,sl=0,mr=0;
    wire sr,mv,ml;
    wire [31:0] md;
    wire [3:0] mk;
    wire [7:0] led;
    accelerator_top #(.MAC_BASELINE(BASELINE)) dut(clk,resetn,sw0,led,sdata,keep,sv,sr,sl,md,mk,mv,mr,ml);
    reg [31:0] model4[0:12833], model8[0:12833];
    reg [31:0] inputs[0:786*1000-1];
    reg [31:0] gold4[0:27*1000-1], gold8[0:27*1000-1];
    integer n,fd,rc,i,b,k,j,correct4=0,correct8=0,total4=0,total8=0;
    reg [31:0] expected,held;
    task send(input [31:0] d,input last);
        begin
            @(negedge clk);sv=1;sdata=d;sl=last;
            @(posedge clk);while(!sr) @(posedge clk);
            @(negedge clk);sv=0;sl=0;
        end
    endtask
    // Drive TREADY only on falling edges. Two stalls, then two transfers.
    reg [1:0] phase=0;
    always @(negedge clk) begin
        if (!resetn || !mv) begin
            phase <= 0;
            mr <= 0;
        end else begin
            mr <= phase[1];
            phase <= phase + 1'b1;
        end
    end
    integer rx_index;
    reg [31:0] want;
    reg stalled;
    reg held_last;
    task automatic check_packet;
        begin
            rx_index=0;
            stalled=0;
            while(rx_index<32) begin
                @(posedge clk);
                if(stalled && (mv!==1'b1 || md!==held || ml!==held_last))
                    $fatal(1,"Output changed under backpressure at word %0d",rx_index);
                if(mv===1'b1 && mk!==4'hf) $fatal(1,"Invalid output TKEEP");
                stalled=(mv===1'b1 && mr===1'b0);
                if(stalled) begin held=md; held_last=ml; end
                if(mv===1'b1 && mr===1'b1) begin
                    case(rx_index)
                        0: want=expected;
                        1: want=cost;
                        2: want=b?correct8:correct4;
                        3: want=b?total8:total4;
                        4: want=b?8:4;
                        31: want=32'h50533421;
                        default: want=b?gold8[k*27+rx_index-4]:gold4[k*27+rx_index-4];
                    endcase
                    if(k==0 && rx_index<5)
                        $display("AXIS mode=%0d word=%0d got=%08h expected=%08h",b?8:4,rx_index,md,want);
                    if(md!==want || ml!==(rx_index==31) || (^md===1'bx))
                        $fatal(1,"sample %0d word %0d got %h expected %h TLAST=%b",k,rx_index,md,want,ml);
                    rx_index=rx_index+1;
                end
            end
        end
    endtask
    initial begin
        $display("GenZed AXIS packet checker V2");
        fd=$fopen("memory/count.txt","r");if(!fd)$fatal(1,"run from project root");
        rc=$fscanf(fd,"%d",n);$fclose(fd);if(rc!=1||n<1||n>1000||(TOGGLE && n<4))$fatal(1,"invalid sample count");
        $readmemh("memory/model4.hex",model4);$readmemh("memory/model8.hex",model8);
        $readmemh("memory/inputs.hex",inputs,0,n*786-1);
        $readmemh("memory/gold4.hex",gold4,0,n*27-1);
        $readmemh("memory/gold8.hex",gold8,0,n*27-1);
        repeat(5) @(negedge clk);resetn=1;
        for(i=0;i<12834;i=i+1)send(model4[i],i==12833);
        for(i=0;i<12834;i=i+1)send(model8[i],i==12833);
        for(b=0;b<2;b=b+1)begin
            for(k=0;k<(TOGGLE?4:n);k=k+1)begin
                dense_cmd=TOGGLE?k[0]:DENSE;
                @(negedge clk);sw0=b;repeat(4)@(negedge clk);
                send(dense_cmd ? 4 : inputs[k*786],0);send(inputs[k*786+1],0);
                for(i=2;i<786;i=i+1)send(inputs[k*786+i],i==785);
                // Switch during busy: must not change current inference.
                repeat(10)@(negedge clk);sw0=!b;
                expected=b?gold8[k*27]:gold4[k*27];
                if(b)begin total8=total8+1;if(expected==inputs[k*786+1])correct8=correct8+1;end
                else begin total4=total4+1;if(expected==inputs[k*786+1])correct4=correct4+1;end
                zeros=0;
                for(j=2;j<786;j=j+1)
                    if(((inputs[k*786+j]>>(b?8:0))&255)==0)zeros=zeros+1;
                for(j=11;j<27;j=j+1)
                    if((b?gold8[k*27+j]:gold4[k*27+j])==0)zeros=zeros+1;
                cost=BASELINE?808:(b?6408:3208)-(dense_cmd?0:zeros*(b?7:3));
                check_packet();
                if(skipped!==((BASELINE||dense_cmd)?0:zeros))$fatal(1,"skip count mismatch");
                $display("STATS %0d %0d %0d %0d",b?8:4,k,zeros,cost);
                if(led[7])$fatal(1,"protocol error");
                $display("PASS mode=%0d sample=%0d prediction=%0d all logits/hidden/counters",b?8:4,k,expected);
            end
        end
        // Reject early TLAST; then recover to header.
        send(3,0);send(0,1);repeat(3)@(negedge clk);
        if(!led[7] || !sr)$fatal(1,"malformed packet not rejected");
        $display("ALL END-TO-END TESTS PASSED");$finish;
    end
    initial begin #2000000000; $fatal(1,"timeout");end
endmodule
