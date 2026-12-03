`timescale 1ns / 1ps
// =============================================================================
// Module: snn_cin_conv
// Description:
//   Synthesis-Hardened & 200MHz Timing-Closed Zero-Bubble 2D (P_IN x P_OUT)
//   Parallel Spiking Convolution + Continuous Inference Neuron (CIN) Layer.
//
// Synthesis & Timing Closure Highlights:
//   1. STRICT NO-RESET BRAM / URAM (`v_mem_ram` & `weight_rom`):
//      - Zero reset loops on any memory array!
//      - On-the-fly Zero Masking via single 1-bit `use_zero_vmem` register:
//        asserted on `clear_vmem`, automatically cleared after 1 full feature-
//        map timestep (`v_new = (use_zero_vmem ? 0 : v_old) + conv_acc`).
//      - Explicit `(* rom_style = "block" *)` on `weight_rom`, and configurable
//        `USE_URAM = 1` (`(* ram_style = "ultra" *)` for high-capacity Layer 1/2)
//        or `USE_URAM = 0` (`(* ram_style = "block" *)` for Layers 3..12).
//   2. 5-Stage Deep Pipeline (`S0 -> S1a -> S1b -> S2a -> S2b`) for >= 200 MHz:
//      - `S1a`: Balanced binary dot-product reduction registered into `s1b_dot_sum`
//        (breaks wide BRAM routing + adder tree + 32b accumulator path).
//      - `S2a -> S2b`: Dedicated `OREG` / `DOB_REG` pipeline register on `v_mem_ram`
//        read data (`s2b_vmem_rdata`) cuts URAM/BRAM `T_cko` from ~2.0ns to ~0.5ns!
// =============================================================================

(* use_dsp = "no" *)
module snn_cin_conv #(
    parameter integer IS_FIRST_LAYER  = 0,
    parameter integer KERNEL_SIZE     = 3,
    parameter integer IMG_W           = 16,
    parameter integer IMG_H           = 16,
    parameter integer IN_CH           = 48,
    parameter integer OUT_CH          = 116,
    parameter integer P_IN            = 4,
    parameter integer P_OUT           = 4,
    parameter integer USE_URAM        = 0,
    parameter signed [31:0] V_TH_INT  = 32'sd591,
    parameter WEIGHT_MEM_FILE         = "",
    parameter BIAS_MEM_FILE           = ""
) (
    input  wire                                       clk,
    input  wire                                       rst_n,
    input  wire                                       clear_vmem,

    // Input stream [y, x, ic_step] packed by P_IN channels
    input  wire [P_IN*(IS_FIRST_LAYER ? 8 : 1)-1:0]   s_data,
    input  wire                                       s_valid,
    output wire                                       s_ready,

    // Output spike vector stream [y, x, oc_grp] packed by P_OUT channels
    output reg  [P_OUT-1:0]                           m_spike,
    output reg                                        m_valid,
    input  wire                                       m_ready
);

    localparam integer RAW_W      = (IS_FIRST_LAYER != 0) ? 8 : 1;
    localparam integer IN_VEC_W   = P_IN * RAW_W;
    localparam integer K_ELEMS    = (KERNEL_SIZE == 3) ? 9 : 1;
    localparam integer WIN_W      = K_ELEMS * IN_VEC_W;
    localparam integer IN_STEPS   = IN_CH / P_IN;
    localparam integer OUT_GROUPS = OUT_CH / P_OUT;
    localparam integer W_WORD_W   = P_OUT * P_IN * K_ELEMS * 8;
    localparam integer B_WORD_W   = P_OUT * 32;
    localparam integer ROM_DEPTH  = OUT_GROUPS * IN_STEPS;
    localparam integer NUM_PIXELS = IMG_H * IMG_W;
    localparam integer VMEM_DEPTH = NUM_PIXELS * OUT_GROUPS;

    // -------------------------------------------------------------------------
    // 1. Optional 4-Line Buffer for 3x3 Convolution (bypassed when KERNEL_SIZE == 1)
    // -------------------------------------------------------------------------
    wire [WIN_W-1:0] win_data;
    wire             win_valid;
    wire             win_ready;

    generate
        if (KERNEL_SIZE == 3) begin : gen_lb3x3
            line_buffer_3x3 #(
                .DATA_W (IN_VEC_W),
                .IMG_W  (IMG_W),
                .IMG_H  (IMG_H),
                .IN_CH  (IN_STEPS)
            ) u_line_buffer (
                .clk        (clk),
                .rst_n      (rst_n),
                .s_data     (s_data),
                .s_valid    (s_valid),
                .s_ready    (s_ready),
                .m_win_data (win_data),
                .m_valid    (win_valid),
                .m_ready    (win_ready)
            );
        end else begin : gen_bypass_lb
            assign win_data  = s_data;
            assign win_valid = s_valid;
            assign s_ready   = win_ready;
        end
    endgenerate

    // -------------------------------------------------------------------------
    // 2. Wide Weight Block ROM, Bias ROM & 2-Slot Ping-Pong Window Buffer
    // -------------------------------------------------------------------------
    (* rom_style = "block", ram_style = "block" *)
    reg [W_WORD_W-1:0] weight_rom [0:ROM_DEPTH-1];

    (* rom_style = "distributed", ram_style = "distributed" *)
    reg [B_WORD_W-1:0] bias_rom   [0:OUT_GROUPS-1];

    (* ram_style = "distributed" *) reg [WIN_W-1:0] ping_buf_0 [0:IN_STEPS-1];
    (* ram_style = "distributed" *) reg [WIN_W-1:0] ping_buf_1 [0:IN_STEPS-1];

    initial begin
        if (WEIGHT_MEM_FILE != "") $readmemh(WEIGHT_MEM_FILE, weight_rom);
        if (BIAS_MEM_FILE   != "") $readmemh(BIAS_MEM_FILE,   bias_rom);
    end

    // -------------------------------------------------------------------------
    // 3. 2-Slot Ping-Pong Loader + Stage S0 (Address Generation & `use_zero_vmem`)
    // -------------------------------------------------------------------------
    wire pipe_en = (~m_valid) | m_ready;

    reg        wr_slot;
    reg        rd_slot;
    reg [1:0]  slot_count;
    reg [15:0] wr_ic;

    assign win_ready = (slot_count < 2'd2);
    wire   win_fire  = win_valid && win_ready;
    wire   slot_push = win_fire && (wr_ic == IN_STEPS - 1);

    // Single 1-bit register `use_zero_vmem`: set on `clear_vmem`, cleared after 1 full frame step
    reg        use_zero_vmem;
    reg [15:0] s0_ic_step;
    reg [15:0] s0_oc_grp;
    reg [31:0] s0_pix_idx;

    wire        s0_fire     = (slot_count > 2'd0);
    wire        s0_first_ic = (s0_ic_step == 16'd0);
    wire        s0_last_ic  = (s0_ic_step == IN_STEPS - 1);
    wire        s0_last_oc  = (s0_oc_grp  == OUT_GROUPS - 1);
    wire [31:0] s0_rom_addr = s0_oc_grp * IN_STEPS + s0_ic_step;
    wire        slot_pop    = pipe_en && s0_fire && s0_last_ic && s0_last_oc;

    always @(posedge clk) begin
        if (win_fire) begin
            if (wr_slot == 1'b0)
                ping_buf_0[wr_ic] <= win_data;
            else
                ping_buf_1[wr_ic] <= win_data;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_slot    <= 1'b0;
            wr_ic      <= 16'd0;
            slot_count <= 2'd0;
        end else begin
            if (win_fire) begin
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
    // 4. Stage S0 -> Stage S1a (Synchronous Wide Weight ROM & Window Fetch)
    // -------------------------------------------------------------------------
    reg                  s1a_valid;
    reg                  s1a_zero_vmem;
    reg                  s1a_first_ic;
    reg                  s1a_last_ic;
    reg [15:0]           s1a_oc_grp;
    reg [31:0]           s1a_pix_idx;
    reg [W_WORD_W-1:0]   s1a_w_word;
    reg [WIN_W-1:0]      s1a_win_word;
    reg [B_WORD_W-1:0]   s1a_bias_word;

    // Backwards-compatible alias wire for active MAC telemetry (`s1_valid`)
    wire s1_valid = s1a_valid;

    always @(posedge clk) begin
        if (pipe_en) begin
            s1a_w_word    <= weight_rom[s0_rom_addr];
            s1a_win_word  <= (rd_slot == 1'b0) ? ping_buf_0[s0_ic_step] : ping_buf_1[s0_ic_step];
            s1a_bias_word <= bias_rom[s0_oc_grp];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            use_zero_vmem <= 1'b1;
            rd_slot       <= 1'b0;
            s0_ic_step    <= 16'd0;
            s0_oc_grp     <= 16'd0;
            s0_pix_idx    <= 32'd0;
            s1a_valid     <= 1'b0;
            s1a_zero_vmem <= 1'b1;
            s1a_first_ic  <= 1'b0;
            s1a_last_ic   <= 1'b0;
            s1a_oc_grp    <= 16'd0;
            s1a_pix_idx   <= 32'd0;
        end else begin
            if (clear_vmem) begin
                use_zero_vmem <= 1'b1;
            end else if (pipe_en && s0_fire && s0_last_ic && s0_last_oc && (s0_pix_idx == NUM_PIXELS - 1)) begin
                use_zero_vmem <= 1'b0;
            end

            if (pipe_en) begin
                s1a_valid     <= s0_fire;
                s1a_zero_vmem <= clear_vmem ? 1'b1 : use_zero_vmem;
                s1a_first_ic  <= s0_first_ic;
                s1a_last_ic   <= s0_last_ic;
                s1a_oc_grp    <= s0_oc_grp;
                s1a_pix_idx   <= s0_pix_idx;

                if (s0_fire) begin
                    if (s0_last_ic) begin
                        s0_ic_step <= 16'd0;
                        if (s0_last_oc) begin
                            s0_oc_grp <= 16'd0;
                            rd_slot   <= ~rd_slot;
                            if (s0_pix_idx == NUM_PIXELS - 1)
                                s0_pix_idx <= 32'd0;
                            else
                                s0_pix_idx <= s0_pix_idx + 32'd1;
                        end else begin
                            s0_oc_grp <= s0_oc_grp + 16'd1;
                        end
                    end else begin
                        s0_ic_step <= s0_ic_step + 16'd1;
                    end
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 5. Stage S1a: 2D (P_IN x P_OUT) PE Dot-Product Tree -> Registered `s1b_dot_sum`
    // -------------------------------------------------------------------------
    wire signed [31:0] pe_row_sum  [0:P_OUT-1];
    reg  signed [31:0] s1b_dot_sum [0:P_OUT-1];

    genvar po, pi, gk;
    generate
        for (po = 0; po < P_OUT; po = po + 1) begin : gen_po
            wire signed [31:0] sub_sum [0:P_IN-1];

            for (pi = 0; pi < P_IN; pi = pi + 1) begin : gen_pi
                localparam integer PE_IDX = po * P_IN + pi;

                if (IS_FIRST_LAYER != 0) begin : gen_first_layer_mac
                    // Layer 1 only: 9 x (uint8 * int8) + balanced adder tree
                    // Force fabric LUT multiplier or DSP cleanly (no DSP on hidden layers!)
                    wire signed [16:0] prod [0:8];
                    for (gk = 0; gk < 9; gk = gk + 1) begin : gen_mul9
                        wire [7:0]        px_u8 = s1a_win_word[(gk * P_IN + pi) * 8 +: 8];
                        wire signed [8:0] px_s9 = $signed({1'b0, px_u8});
                        wire signed [7:0] wt_s8 = $signed(s1a_w_word[(PE_IDX * 72 + gk * 8) +: 8]);
                        assign prod[gk] = px_s9 * wt_s8;
                    end
                    wire signed [17:0] m1_0 = prod[0] + prod[1];
                    wire signed [17:0] m1_1 = prod[2] + prod[3];
                    wire signed [17:0] m1_2 = prod[4] + prod[5];
                    wire signed [17:0] m1_3 = prod[6] + prod[7];
                    wire signed [18:0] m2_0 = m1_0 + m1_1;
                    wire signed [18:0] m2_1 = m1_2 + m1_3;
                    wire signed [19:0] m3_0 = m2_0 + m2_1;
                    wire signed [20:0] m4_0 = m3_0 + prod[8];
                    assign sub_sum[pi] = {{11{m4_0[20]}}, m4_0};

                end else if (KERNEL_SIZE == 3) begin : gen_zero_dsp_3x3
                    // Hidden 3x3 Spike Layer: STRICT ZERO-DSP Boolean MUX + Adder Tree
                    wire signed [7:0] gw [0:8];
                    for (gk = 0; gk < 9; gk = gk + 1) begin : gen_gate9
                        assign gw[gk] = s1a_win_word[gk * P_IN + pi]
                                        ? $signed(s1a_w_word[(PE_IDX * 72 + gk * 8) +: 8])
                                        : 8'sd0;
                    end
                    wire signed [8:0]  a1_0 = gw[0] + gw[1];
                    wire signed [8:0]  a1_1 = gw[2] + gw[3];
                    wire signed [8:0]  a1_2 = gw[4] + gw[5];
                    wire signed [8:0]  a1_3 = gw[6] + gw[7];
                    wire signed [9:0]  a2_0 = a1_0 + a1_1;
                    wire signed [9:0]  a2_1 = a1_2 + a1_3;
                    wire signed [10:0] a3_0 = a2_0 + a2_1;
                    wire signed [11:0] a4_0 = a3_0 + gw[8];
                    assign sub_sum[pi] = {{20{a4_0[11]}}, a4_0};

                end else begin : gen_zero_dsp_1x1
                    // Hidden 1x1 Spike Layer: STRICT ZERO-DSP Boolean MUX
                    wire signed [7:0] gw1 = s1a_win_word[pi]
                                            ? $signed(s1a_w_word[(PE_IDX * 8) +: 8])
                                            : 8'sd0;
                    assign sub_sum[pi] = {{24{gw1[7]}}, gw1};
                end
            end

            // Balanced binary reduction across `P_IN` for minimal LUT levels
            if (P_IN == 1) begin : gen_pin1
                assign pe_row_sum[po] = sub_sum[0];
            end else if (P_IN == 4) begin : gen_pin4
                wire signed [31:0] pair_0 = sub_sum[0] + sub_sum[1];
                wire signed [31:0] pair_1 = sub_sum[2] + sub_sum[3];
                assign pe_row_sum[po] = pair_0 + pair_1;
            end else begin : gen_pin_gen
                reg signed [31:0] row_sum_comb;
                integer pi_idx;
                always @(*) begin
                    row_sum_comb = 32'sd0;
                    for (pi_idx = 0; pi_idx < P_IN; pi_idx = pi_idx + 1) begin
                        row_sum_comb = row_sum_comb + sub_sum[pi_idx];
                    end
                end
                assign pe_row_sum[po] = row_sum_comb;
            end
        end
    endgenerate

    reg                s1b_valid;
    reg                s1b_zero_vmem;
    reg                s1b_first_ic;
    reg                s1b_last_ic;
    reg [15:0]         s1b_oc_grp;
    reg [31:0]         s1b_pix_idx;
    reg [B_WORD_W-1:0] s1b_bias_word;

    integer d_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            s1b_valid     <= 1'b0;
            s1b_zero_vmem <= 1'b1;
            s1b_first_ic  <= 1'b0;
            s1b_last_ic   <= 1'b0;
            s1b_oc_grp    <= 16'd0;
            s1b_pix_idx   <= 32'd0;
            s1b_bias_word <= {B_WORD_W{1'b0}};
            for (d_i = 0; d_i < P_OUT; d_i = d_i + 1) begin
                s1b_dot_sum[d_i] <= 32'sd0;
            end
        end else if (pipe_en) begin
            s1b_valid     <= s1a_valid;
            s1b_zero_vmem <= s1a_zero_vmem;
            s1b_first_ic  <= s1a_first_ic;
            s1b_last_ic   <= s1a_last_ic;
            s1b_oc_grp    <= s1a_oc_grp;
            s1b_pix_idx   <= s1a_pix_idx;
            s1b_bias_word <= s1a_bias_word;
            if (s1a_valid) begin
                for (d_i = 0; d_i < P_OUT; d_i = d_i + 1) begin
                    s1b_dot_sum[d_i] <= pe_row_sum[d_i];
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // 6. Stage S1b: Single-Adder 32-Bit Accumulator + `v_mem_ram` Read Initiation
    // -------------------------------------------------------------------------
    wire signed [31:0] next_acc [0:P_OUT-1];
    reg  signed [31:0] acc_reg  [0:P_OUT-1];
    wire [B_WORD_W-1:0] next_acc_packed;

    generate
        for (po = 0; po < P_OUT; po = po + 1) begin : gen_acc_lanes
            wire signed [31:0] bias_lane = $signed(s1b_bias_word[po * 32 +: 32]);
            wire signed [31:0] base_acc  = s1b_first_ic ? bias_lane : acc_reg[po];
            assign next_acc[po]          = base_acc + s1b_dot_sum[po];
            assign next_acc_packed[po * 32 +: 32] = next_acc[po];
        end
    endgenerate

    wire        s1b_group_done = s1b_valid && s1b_last_ic;
    wire [31:0] s1b_vmem_addr  = s1b_pix_idx * OUT_GROUPS + s1b_oc_grp;

    reg                s2a_valid;
    reg                s2a_zero_vmem;
    reg [31:0]         s2a_vmem_addr;
    reg [B_WORD_W-1:0] s2a_conv_acc;
    reg [B_WORD_W-1:0] s2a_vmem_rdata;

    reg                s2b_valid;
    reg                s2b_zero_vmem;
    reg [31:0]         s2b_vmem_addr;
    reg [B_WORD_W-1:0] s2b_conv_acc;
    reg [B_WORD_W-1:0] s2b_vmem_rdata; // Absorbed into URAM `OREG` / BRAM `DOB_REG`!

    integer acc_i;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            for (acc_i = 0; acc_i < P_OUT; acc_i = acc_i + 1) begin
                acc_reg[acc_i] <= 32'sd0;
            end
            s2a_valid     <= 1'b0;
            s2a_zero_vmem <= 1'b1;
            s2a_vmem_addr <= 32'd0;
            s2a_conv_acc  <= {B_WORD_W{1'b0}};

            s2b_valid     <= 1'b0;
            s2b_zero_vmem <= 1'b1;
            s2b_vmem_addr <= 32'd0;
            s2b_conv_acc  <= {B_WORD_W{1'b0}};
        end else if (pipe_en) begin
            if (s1b_valid) begin
                for (acc_i = 0; acc_i < P_OUT; acc_i = acc_i + 1) begin
                    acc_reg[acc_i] <= next_acc[acc_i];
                end
            end

            s2a_valid <= s1b_group_done;
            if (s1b_group_done) begin
                s2a_zero_vmem <= s1b_zero_vmem;
                s2a_vmem_addr <= s1b_vmem_addr;
                s2a_conv_acc  <= next_acc_packed;
            end

            s2b_valid     <= s2a_valid;
            s2b_zero_vmem <= s2a_zero_vmem;
            s2b_vmem_addr <= s2a_vmem_addr;
            s2b_conv_acc  <= s2a_conv_acc;
        end
    end

    // -------------------------------------------------------------------------
    // 7. Stage S2b: Parallel `P_OUT` CIN Update, Threshold Fire & Wide `v_mem_ram`
    // -------------------------------------------------------------------------
    wire [P_OUT-1:0]    cin_spk_vec;
    wire [B_WORD_W-1:0] cin_vwb_word;

    generate
        for (po = 0; po < P_OUT; po = po + 1) begin : gen_cin_lanes
            wire signed [31:0] v_old_raw  = $signed(s2b_vmem_rdata[po * 32 +: 32]);
            wire signed [31:0] v_old_eff  = s2b_zero_vmem ? 32'sd0 : v_old_raw;
            wire signed [31:0] c_acc_lane = $signed(s2b_conv_acc[po * 32 +: 32]);
            wire signed [32:0] v_sum33    = {v_old_eff[31], v_old_eff} + {c_acc_lane[31], c_acc_lane};

            wire signed [31:0] v_new_sat  = (v_sum33 > 33'sd2147483647)  ? 32'sd2147483647 :
                                            (v_sum33 < -33'sd2147483648) ? -32'sd2147483648 :
                                            v_sum33[31:0];

            wire               spk_lane   = (v_new_sat >= V_TH_INT) ? 1'b1 : 1'b0;
            wire signed [31:0] v_wb_lane  = spk_lane ? (v_new_sat - V_TH_INT) : v_new_sat;

            assign cin_spk_vec[po]             = spk_lane;
            assign cin_vwb_word[po * 32 +: 32] = v_wb_lane;
        end
    endgenerate

    wire        vmem_re      = pipe_en && s1b_group_done;
    wire        vmem_we      = pipe_en && s2b_valid;
    wire [31:0] s2_vmem_addr = s2b_vmem_addr; // Alias for non-intrusive TB monitor

    // Explicit UltraRAM (`USE_URAM=1`) vs Block RAM (`USE_URAM=0`), ZERO reset on RAM!
    generate
        if (USE_URAM != 0) begin : gen_vmem_uram
            (* ram_style = "ultra" *) reg [B_WORD_W-1:0] v_mem_ram [0:VMEM_DEPTH-1];
            always @(posedge clk) begin
                if (vmem_we) begin
                    v_mem_ram[s2b_vmem_addr] <= cin_vwb_word;
                end
                if (vmem_re) begin
                    s2a_vmem_rdata <= v_mem_ram[s1b_vmem_addr];
                end
                if (pipe_en) begin
                    s2b_vmem_rdata <= s2a_vmem_rdata;
                end
            end
        end else begin : gen_vmem_bram
            (* ram_style = "block" *) reg [B_WORD_W-1:0] v_mem_ram [0:VMEM_DEPTH-1];
            always @(posedge clk) begin
                if (vmem_we) begin
                    v_mem_ram[s2b_vmem_addr] <= cin_vwb_word;
                end
                if (vmem_re) begin
                    s2a_vmem_rdata <= v_mem_ram[s1b_vmem_addr];
                end
                if (pipe_en) begin
                    s2b_vmem_rdata <= s2a_vmem_rdata;
                end
            end
        end
    endgenerate

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_valid <= 1'b0;
            m_spike <= {P_OUT{1'b0}};
        end else if (pipe_en) begin
            if (s2b_valid) begin
                m_spike <= cin_spk_vec;
                m_valid <= 1'b1;
            end else begin
                m_valid <= 1'b0;
            end
        end
    end

endmodule
