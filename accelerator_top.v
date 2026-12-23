`timescale 1ns/1ps
module accelerator_top #(parameter MAC_BASELINE=0)(
    (* X_INTERFACE_INFO="xilinx.com:signal:clock:1.0 clk CLK" *)
    (* X_INTERFACE_PARAMETER="ASSOCIATED_BUSIF S_AXIS:M_AXIS, ASSOCIATED_RESET resetn, FREQ_HZ 100000000" *)
    input wire clk,
    (* X_INTERFACE_INFO="xilinx.com:signal:reset:1.0 resetn RST" *)
    (* X_INTERFACE_PARAMETER="POLARITY ACTIVE_LOW" *)
    input wire resetn,
    input wire sw0, output wire [7:0] led,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 S_AXIS TDATA" *)
    input wire [31:0] s_axis_tdata,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 S_AXIS TKEEP" *)
    input wire [3:0] s_axis_tkeep,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 S_AXIS TVALID" *)
    input wire s_axis_tvalid,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 S_AXIS TREADY" *)
    output wire s_axis_tready,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 S_AXIS TLAST" *)
    input wire s_axis_tlast,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 M_AXIS TDATA" *)
    output reg [31:0] m_axis_tdata,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 M_AXIS TKEEP" *)
    output wire [3:0] m_axis_tkeep,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 M_AXIS TVALID" *)
    output wire m_axis_tvalid,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 M_AXIS TREADY" *)
    input wire m_axis_tready,
    (* X_INTERFACE_INFO="xilinx.com:interface:axis:1.0 M_AXIS TLAST" *)
    output wire m_axis_tlast
);
    wire rst=~resetn;
    localparam HDR=0, MODEL=1, LABEL=2, INPUTS=3, INIT1=4, RUN1=5,
               ACT=6, INIT2=7, RUN2=8, FINISH=9, OUT=10, DROP=11, CMP1=12, CMP2=13, CMP3=14, CMP4=15;
    reg [3:0] state;
    reg [13:0] load_index;
    reg load_mode;
    reg [1:0] loaded;
    reg [4:0] shift4,shift8;
    reg [31:0] bias_mem [0:63];
    reg [9:0] feature;
    reg [2:0] bit_index;
    reg [3:0] label, pred_reg;
    reg [127:0] hidden_reg;
    reg [4:0] out_index;
    reg error, done_reg;
    wire mode8;
    wire accept=s_axis_tvalid && s_axis_tready;
    wire valid_word=s_axis_tkeep==4'hf;
    reg skip_enabled;
    wire inference_cmd=(s_axis_tdata==3 || s_axis_tdata==4);
    wire capture=state==HDR && accept && valid_word && !s_axis_tlast && inference_cmd;
    precision_controller pc(clk,rst,sw0,capture,mode8);
    assign s_axis_tready=state==HDR || state==MODEL || state==LABEL || state==INPUTS || state==DROP;
    wire weight_wr=state==MODEL && accept && valid_word && !s_axis_tlast && load_index<12800;
    wire act_wr=state==INPUTS && accept && valid_word && (s_axis_tlast==(feature==783));
    wire run=state==RUN1 || state==RUN2;
    wire last_bit=(bit_index==(mode8?3'd7:3'd3)) || MAC_BASELINE;
    wire last_feature=state==RUN1 ? feature==783 : feature==799;
    wire [7:0] act;
    wire signed [7:0] x=state==RUN2 ? hidden_reg[({3'b000,feature[3:0]}<<3)+:8]:act;
    // Current registered activation drives both PE enable and next BRAM address.
    // A zero consumes its first cycle only. Bias init and layer transitions stay intact.
    wire skip_now = !MAC_BASELINE && skip_enabled && run && (bit_index==0) && (x==8'd0);
    wire feature_done = last_bit || skip_now;
    wire [9:0] read_feature=state==INIT1 ? 10'd0 :
        state==INIT2 ? 10'd784 :
        run && feature_done && !last_feature ? feature+1'b1 : feature;
    wire [15:0] bitplane;
    wire [127:0] weights;
    bram_serializer mem(clk,weight_wr,load_index[3:0],
        {load_mode,load_index[13:4]}, {mode8,read_feature},s_axis_tdata[7:0],
        act_wr,feature,read_feature,mode8?s_axis_tdata[15:8]:s_axis_tdata[7:0],
        act,bit_index,bitplane,weights);
    wire signed [31:0] x_extended={{24{x[7]}},x};
    wire signed [31:0] shifted_x=x_extended <<< bit_index;
    wire [511:0] biases,sums;
    genvar g;
    generate for(g=0;g<16;g=g+1) begin : bias_bus
        assign biases[(g<<5)+:32]=bias_mem[{mode8,(state==INIT2),g[3:0]}];
    end endgenerate
    generate if(MAC_BASELINE) begin : conventional
        mac_baseline p(clk,rst,state==INIT1||state==INIT2,run,x,weights,biases,sums);
    end else begin : proposed
        pe_array p(clk,rst,state==INIT1||state==INIT2,run && !skip_now,last_bit,shifted_x,bitplane,biases,sums);
    end endgenerate
    wire [127:0] hidden;
    // Registered signed reduction. Each tuple is {score,index}.
    // Ties always select the left (lower numbered) lane.
    function [35:0] win;
        input [35:0] l,r;
        begin
            win=($signed(l[35:4]) >= $signed(r[35:4])) ? l : r;
        end
    endfunction
    reg [35:0] pair [0:4];
    reg [35:0] quad [0:2];
    reg [35:0] half [0:1];
    reg [3:0] pred;
    always @(posedge clk) begin
        if(rst) pred<=0;
        else case(state)
            CMP1: begin
                pair[0]<=win({sums[0+:32],4'd0},{sums[32+:32],4'd1});
                pair[1]<=win({sums[64+:32],4'd2},{sums[96+:32],4'd3});
                pair[2]<=win({sums[128+:32],4'd4},{sums[160+:32],4'd5});
                pair[3]<=win({sums[192+:32],4'd6},{sums[224+:32],4'd7});
                pair[4]<=win({sums[256+:32],4'd8},{sums[288+:32],4'd9});
            end
            CMP2: begin
                quad[0]<=win(pair[0],pair[1]);
                quad[1]<=win(pair[2],pair[3]);
                quad[2]<=pair[4];
            end
            CMP3: begin
                half[0]<=win(quad[0],quad[1]);
                half[1]<=quad[2];
            end
            CMP4: pred<=($signed(half[0][35:4]) >= $signed(half[1][35:4])) ?
                       half[0][3:0] : half[1][3:0];
            default: ;
        endcase
    end
    // Only the hidden scaling output is used. The old combinational
    // prediction is disconnected and can be pruned by synthesis.
    wire [3:0] unused_prediction;
    activation_argmax aa(sums,mode8?shift8:shift4,mode8,hidden,unused_prediction);
    wire [31:0] cycles,correct,total;
    demo_interface di(clk,rst,(state>=INIT1 && state<=FINISH) || state>=CMP1, state==INPUTS && accept && valid_word && feature==783 && s_axis_tlast,
        state==FINISH,mode8,pred,label,cycles,correct,total);
    assign led={error,done_reg,mode8,~s_axis_tready,pred_reg};
    assign m_axis_tvalid=state==OUT;
    assign m_axis_tkeep=4'hf;
    assign m_axis_tlast=state==OUT && out_index==31;
    always @* begin
        case(out_index)
            0:m_axis_tdata={28'd0,pred_reg};
            1:m_axis_tdata=cycles;
            2:m_axis_tdata=correct;
            3:m_axis_tdata=total;
            4:m_axis_tdata=mode8?32'd8:32'd4;
            31:m_axis_tdata=32'h50533421;
            default:begin
                if(out_index>=5 && out_index<=14)
                    m_axis_tdata=sums[((out_index-5)<<5)+:32];
                else if(out_index>=15 && out_index<=30)
                    m_axis_tdata={24'd0,hidden_reg[((out_index-15)<<3)+:8]};
                else m_axis_tdata=0;
            end
        endcase
    end
    always @(posedge clk) begin
        if(rst) begin
            skip_enabled<=0;state<=HDR;load_index<=0;load_mode<=0;loaded<=0;shift4<=0;shift8<=0;
            feature<=0;bit_index<=0;label<=0;pred_reg<=0;hidden_reg<=0;
            out_index<=0;error<=0;done_reg<=0;
        end else begin
            case(state)
                HDR:if(accept) begin
                    if(!valid_word || s_axis_tlast) begin error<=1;state<=s_axis_tlast?HDR:DROP;end
                    else if(s_axis_tdata==1 || s_axis_tdata==2) begin
                        load_mode<=s_axis_tdata==2;
                        loaded[s_axis_tdata==2]<=0;load_index<=0;state<=MODEL;
                    end else if(inference_cmd && &loaded) begin
                        skip_enabled<=s_axis_tdata==3;done_reg<=0;state<=LABEL;
                    end else begin error<=1;state<=DROP;end
                end
                MODEL:if(accept) begin
                    if(!valid_word || (s_axis_tlast!=(load_index==12832))) begin
                        error<=1;state<=s_axis_tlast?HDR:DROP;
                    end else if(load_index==12832) begin
                        if(s_axis_tdata<=31) begin
                            if(load_mode)shift8<=s_axis_tdata[4:0];else shift4<=s_axis_tdata[4:0];
                            loaded[load_mode]<=1;
                        end else error<=1;
                        state<=HDR;
                    end else begin
                        if(load_index>=12800) bias_mem[{load_mode,load_index[4:0]}]<=s_axis_tdata;
                        load_index<=load_index+1'b1;
                    end
                end
                LABEL:if(accept) begin
                    if(!valid_word || s_axis_tlast || s_axis_tdata>9) begin error<=1;state<=s_axis_tlast?HDR:DROP;end
                    else begin label<=s_axis_tdata[3:0];feature<=0;state<=INPUTS;end
                end
                INPUTS:if(accept) begin
                    if(!valid_word || (s_axis_tlast!=(feature==783))) begin error<=1;state<=s_axis_tlast?HDR:DROP;end
                    else if(feature==783) begin feature<=0;state<=INIT1;end
                    else feature<=feature+1'b1;
                end
                INIT1:begin feature<=0;bit_index<=0;state<=RUN1;end
                RUN1,RUN2:begin
                    if(feature_done) begin
                        bit_index<=0;
                        if(last_feature) state<=state==RUN1?ACT:CMP1;
                        else feature<=feature+1'b1;
                    end else bit_index<=bit_index+1'b1;
                end
                ACT:begin hidden_reg<=hidden;state<=INIT2;end
                INIT2:begin feature<=784;bit_index<=0;state<=RUN2;end
                CMP1:state<=CMP2;
                CMP2:state<=CMP3;
                CMP3:state<=CMP4;
                CMP4:state<=FINISH;
                FINISH:begin pred_reg<=pred;out_index<=0;done_reg<=1;state<=OUT;end
                OUT:if(m_axis_tready) begin
                    if(out_index==31)state<=HDR;else out_index<=out_index+1'b1;
                end
                DROP:if(accept && s_axis_tlast)state<=HDR;
                default:state<=HDR;
            endcase
        end
    end
endmodule
