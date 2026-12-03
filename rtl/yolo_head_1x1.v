`timescale 1ns / 1ps
// =============================================================================
// Module: yolo_head_1x1
// Description:
//   Synthesis-Hardened & 200MHz Timing-Closed Zero-Bubble 2D (P_IN x P_OUT)
//   YOLOv3-tiny 1x1 Detection Head Output Layer (`h1_out` / `h2_out`).
//   - STRICT ZERO-DSP (`(* use_dsp = "no" *)`).
//   - Explicit `(* rom_style = "block" *)` on `weight_rom`.
//   - Splits `S1a` (dot-product reduction) and `S1b` (32-bit accumulate) so
//     wide ROM routing + adder tree easily meets >= 200 MHz timing.
// =============================================================================

(* use_dsp = "no" *)
module yolo_head_1x1 #(
    parameter integer IMG_W           = 8,
    parameter integer IMG_H           = 8,
    parameter integer IN_CH           = 32,
    parameter integer OUT_CH          = 24,
    parameter integer P_IN            = 4,
    parameter integer P_OUT           = 4,
    parameter WEIGHT_MEM_FILE         = "",
    parameter BIAS_MEM_FILE           = ""
) (
    input  wire               clk,
    input  wire               rst_n,

    // Input `P_IN`-bit packed spike stream [y, x, ic_step]
    input  wire [P_IN-1:0]    s_spike,
    input  wire               s_valid,
    output wire               s_ready,

    // Output 32-bit signed integer stream [y, x, out_c]
    output reg  signed [31:0] m_conv_out,
    output reg                m_valid,
    input  wire               m_ready
);

    localparam integer IN_STEPS   = IN_CH / P_IN;
    localparam integer OUT_GROUPS = OUT_CH / P_OUT;
    localparam integer W_WORD_W   = P_OUT * P_IN * 8;
    localparam integer B_WORD_W   = P_OUT * 32;
    localparam integer ROM_DEPTH  = OUT_GROUPS * IN_STEPS;

    (* rom_style = "block", ram_style = "block" *)
    reg [W_WORD_W-1:0] weight_rom [0:ROM_DEPTH-1];

    (* rom_style = "distributed", ram_style = "distributed" *)
    reg [B_WORD_W-1:0] bias_rom   [0:OUT_GROUPS-1];

    (* ram_style = "distributed" *) reg [P_IN-1:0] ping_buf_0 [0:IN_STEPS-1];
    (* ram_style = "distributed" *) reg [P_IN-1:0] ping_buf_1 [0:IN_STEPS-1];

    initial begin
        if (WEIGHT_MEM_FILE != "") $readmemh(WEIGHT_MEM_FILE, weight_rom);
        if (BIAS_MEM_FILE   != "") $readmemh(BIAS_MEM_FILE,   bias_rom);
    end

    // -------------------------------------------------------------------------
    // 1. 2-Slot Ping-Pong Input Spike Loader
    // -------------------------------------------------------------------------
    reg        wr_slot;
    reg        rd_slot;
    reg [1:0]  slot_count;
    reg [15:0] wr_ic;

    assign s_ready   = (slot_count < 2'd2);
    wire   s_fire    = s_valid && s_ready;
    wire   slot_push = s_fire && (wr_ic == IN_STEPS - 1);

    reg                ser_busy;
    reg [15:0]         ser_idx;
    reg [B_WORD_W-1:0] ser_vec;

    wire ser_step_en = (~m_valid) | m_ready;

    reg  s1a_valid;
    reg  s1b_valid;
    reg  s1b_last_ic;
    wire s1_valid      = s1a_valid; // Alias for telemetry
    wire s1b_group_done = s1b_valid && s1b_last_ic;
    wire ser_ready_for_group = (~ser_busy) || (ser_step_en && (ser_idx == P_OUT - 1));
    wire pipe_en = (~s1b_group_done) | ser_ready_for_group;

    // Stage S0
    reg [15:0] s0_ic_step;
    reg [15:0] s0_oc_grp;

    wire        s0_fire     = (slot_count > 2'd0);
    wire        s0_first_ic = (s0_ic_step == 16'd0);
    wire        s0_last_ic  = (s0_ic_step == IN_STEPS - 1);
    wire        s0_last_oc  = (s0_oc_grp  == OUT_GROUPS - 1);
    wire [31:0] s0_rom_addr = s0_oc_grp * IN_STEPS + s0_ic_step;
    wire        slot_pop    = pipe_en && s0_fire && s0_last_ic && s0_last_oc;

    always @(posedge clk) begin
        if (s_fire) begin
            if (wr_slot == 1'b0)
                ping_buf_0[wr_ic] <= s_spike;
            else
                ping_buf_1[wr_ic] <= s_spike;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_slot    <= 1'b0;
            wr_ic      <= 16'd0;
            slot_count <= 2'd0;
        end else begin
            if (s_fire) begin
                if (wr_ic == IN_STEPS - 1) begin
                    wr_ic   <= 16'd0;
                    wr_slot <= ~wr_slot;
                end else begin
                    wr_ic   <= wr_ic + 16'd1;
                end
            end
            case ({slot_push, slot_pop})
                2'b10: slot_count <= slot_count + 2'd1;
                2'b01: slot_count <= slot_count - 2'd1;
                default: ;
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // 2. Stage S0 -> Stage S1a (Wide Weight & Bias ROM Fetch)
    // -------------------------------------------------------------------------
    reg                s1a_first_ic;
    reg                s1a_last_ic;
    reg [W_WORD_W-1:0] s1a_w_word;
    reg [P_IN-1:0]     s1a_spk_vec;
    reg [B_WORD_W-1:0] s1a_bias_word;

    always @(posedge clk) begin
        if (pipe_en) begin
            s1a_w_word    <= weight_rom[s0_rom_addr];
            s1a_spk_vec   <= (rd_slot == 1'b0) ? ping_buf_0[s0_ic_step] : ping_buf_1[s0_ic_step];
            s1a_bias_word <= bias_rom[s0_oc_grp];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rd_slot      <= 1'b0;
            s0_ic_step   <= 16'd0;
            s0_oc_grp    <= 16'd0;
            s1a_valid    <= 1'b0;
            s1a_first_ic <= 1'b0;
            s1a_last_ic  <= 1'b0;
        end else if (pipe_en) begin
            s1a_valid    <= s0_fire;
            s1a_first_ic <= s0_first_ic;
            s1a_last_ic  <= s0_last_ic;

            if (s0_fire) begin
                if (s0_last_ic) begin
                    s0_ic_step <= 16'd0;
                    if (s0_last_oc) begin
                        s0_oc_grp <= 16'd0;
                        rd_slot   <= ~rd_slot;
                    end else begin
                        s0_oc_grp <= s0_oc_grp + 16'd1;
                    end
                end else begin
                    s0_ic_step <= s0_ic_step + 16'd1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 3. Stage S1a -> S1b: Zero-DSP Dot-Product Reduction + 32-Bit Accumulate
    // -------------------------------------------------------------------------
    wire signed [31:0] row_sum_wire [0:P_OUT-1];
    reg  signed [31:0] s1b_dot_sum  [0:P_OUT-1];
    reg                s1b_first_ic;
    reg  [B_WORD_W-1:0] s1b_bias_word;

    genvar po, pi;
    generate
        for (po = 0; po < P_OUT; po = po + 1) begin : gen_head_po
            wire signed [31:0] gw_ext [0:P_IN-1];
            for (pi = 0; pi < P_IN; pi = pi + 1) begin : gen_head_pi
                localparam integer PE_IDX = po * P_IN + pi;
                wire signed [7:0] gw = s1a_spk_vec[pi]
                                       ? $signed(s1a_w_word[(PE_IDX * 8) +: 8])
                                       : 8'sd0;
                assign gw_ext[pi] = {{24{gw[7]}}, gw};
            end

            if (P_IN == 4) begin : gen_h_pin4
                wire signed [31:0] p0 = gw_ext[0] + gw_ext[1];
                wire signed [31:0] p1 = gw_ext[2] + gw_ext[3];
                assign row_sum_wire[po] = p0 + p1;
            end else begin : gen_h_pingen
                reg signed [31:0] rsum;
                integer k_i;
                always @(*) begin
                    rsum = 32'sd0;
                    for (k_i = 0; k_i < P_IN; k_i = k_i + 1) rsum = rsum + gw_ext[k_i];
                end
                assign row_sum_wire[po] = rsum;
            end
        end
    endgenerate

    integer d_j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1b_valid     <= 1'b0;
            s1b_first_ic  <= 1'b0;
            s1b_last_ic   <= 1'b0;
            s1b_bias_word <= {B_WORD_W{1'b0}};
            for (d_j = 0; d_j < P_OUT; d_j = d_j + 1) s1b_dot_sum[d_j] <= 32'sd0;
        end else if (pipe_en) begin
            s1b_valid     <= s1a_valid;
            s1b_first_ic  <= s1a_first_ic;
            s1b_last_ic   <= s1a_last_ic;
            s1b_bias_word <= s1a_bias_word;
            if (s1a_valid) begin
                for (d_j = 0; d_j < P_OUT; d_j = d_j + 1) s1b_dot_sum[d_j] <= row_sum_wire[d_j];
            end
        end
    end

    wire signed [31:0]  next_acc [0:P_OUT-1];
    reg  signed [31:0]  acc_reg  [0:P_OUT-1];
    wire [B_WORD_W-1:0] next_acc_packed;

    generate
        for (po = 0; po < P_OUT; po = po + 1) begin : gen_pack_head
            wire signed [31:0] bias_lane = $signed(s1b_bias_word[po * 32 +: 32]);
            wire signed [31:0] base_acc  = s1b_first_ic ? bias_lane : acc_reg[po];
            assign next_acc[po]          = base_acc + s1b_dot_sum[po];
            assign next_acc_packed[po * 32 +: 32] = next_acc[po];
        end
    endgenerate

    integer acc_j;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (acc_j = 0; acc_j < P_OUT; acc_j = acc_j + 1) begin
                acc_reg[acc_j] <= 32'sd0;
            end
        end else if (pipe_en && s1b_valid) begin
            for (acc_j = 0; acc_j < P_OUT; acc_j = acc_j + 1) begin
                acc_reg[acc_j] <= next_acc[acc_j];
            end
        end
    end

    // -------------------------------------------------------------------------
    // 4. Overlapped `P_OUT`-to-1 32-Bit Output Stream Serializer
    // -------------------------------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            ser_busy   <= 1'b0;
            ser_idx    <= 16'd0;
            ser_vec    <= {B_WORD_W{1'b0}};
            m_valid    <= 1'b0;
            m_conv_out <= 32'sd0;
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end

            if (ser_busy && ser_step_en) begin
                m_conv_out <= $signed(ser_vec[ser_idx * 32 +: 32]);
                m_valid    <= 1'b1;

                if (ser_idx == P_OUT - 1) begin
                    if (pipe_en && s1b_group_done) begin
                        ser_vec  <= next_acc_packed;
                        ser_idx  <= 16'd0;
                        ser_busy <= 1'b1;
                    end else begin
                        ser_idx  <= 16'd0;
                        ser_busy <= 1'b0;
                    end
                end else begin
                    ser_idx <= ser_idx + 16'd1;
                end
            end else if ((!ser_busy) && pipe_en && s1b_group_done) begin
                ser_vec  <= next_acc_packed;
                ser_idx  <= 16'd0;
                ser_busy <= 1'b1;
            end
        end
    end

endmodule
