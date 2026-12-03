`timescale 1ns / 1ps
// =============================================================================
// Testbench: tb_verify_layers
// Description:
//   Fast Unit & Multi-Module Cascade Bit-Exact Verification Testbench for the
//   Upgraded 2D (P_IN x P_OUT) Parallel & Vectorized RTL Modules:
//   - Subtest B: Layer 6 (8x8, 116->112, P_IN=4, P_OUT=4, Zero-DSP 3x3 CIN) +
//     Pool6_s1 (`STRIDE=1`, `VEC_W=4` Replicate-Padding OR-Pool) across Frames 1..4.
//   - Subtest C: Multi-Branch Head-2 Cascade: Layer 11 (`route_conv` 1x1 Zero-DSP,
//     P_IN=4, P_OUT=4) + `upsample_concat` (8x8->16x16 2x nearest + Layer-5 Skip FIFO,
//     `VEC_W=4`) + Layer 12 (`h2_conv` 3x3 Zero-DSP CIN, P_IN=4, P_OUT=4) +
//     Layer 13 (`h2_out` 1x1 32-bit Head, P_IN=4, P_OUT=4) across Frames 1..4.
//   - Subtest A: Layer 1 (`IS_FIRST_LAYER=1`, 256x256, 3->8, P_IN=1, P_OUT=8) +
//     Pool1 (`STRIDE=2`, `VEC_W=8`) + `axis_vec8_to_vec4` Gearbox across 5 frames
//     streamed back-to-back (`Frame 0`: T=8 warmup; `Frames 1..4`: T=1 continuous).
// =============================================================================

module tb_verify_layers;

    reg clk = 1'b0;
    always #2.5 clk = ~clk; // 200 MHz simulation clock

    reg rst_n;
    integer total_mismatches;
    integer sub_mismatches;

    // =========================================================================
    // DUT A: Layer 1 (P_IN=1, P_OUT=8) -> Pool1 (VEC_W=8) -> Gearbox (8->4)
    // =========================================================================
    reg        a_clear_vmem;
    reg  [7:0] a_pix_u8;
    reg        a_pix_valid;
    wire       a_pix_ready;

    wire [7:0] a_l1_spk;  wire a_l1_vld,  a_l1_rdy;
    wire [7:0] a_p1_spk8; wire a_p1_vld8, a_p1_rdy8;
    wire [3:0] a_p1_spk4; wire a_p1_vld4;
    reg        a_p1_rdy4;

    snn_cin_conv #(
        .IS_FIRST_LAYER  (1),
        .KERNEL_SIZE     (3),
        .IMG_W           (256),
        .IMG_H           (256),
        .IN_CH           (3),
        .OUT_CH          (8),
        .P_IN            (1),
        .P_OUT           (8),
        .V_TH_INT        (32'sd166265),
        .WEIGHT_MEM_FILE ("fpga_exports/layer1_w_2d_pe.mem"),
        .BIAS_MEM_FILE   ("fpga_exports/layer1_b_2d_pe.mem")
    ) u_dut_l1 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(a_clear_vmem),
        .s_data(a_pix_u8), .s_valid(a_pix_valid), .s_ready(a_pix_ready),
        .m_spike(a_l1_spk), .m_valid(a_l1_vld), .m_ready(a_l1_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(256), .IMG_H(256), .CHANNELS(8), .STRIDE(2), .VEC_W(8)
    ) u_dut_p1 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(a_l1_spk),  .s_valid(a_l1_vld),  .s_ready(a_l1_rdy),
        .m_spike(a_p1_spk8), .m_valid(a_p1_vld8), .m_ready(a_p1_rdy8)
    );

    axis_vec8_to_vec4 u_dut_gb1 (
        .clk(clk), .rst_n(rst_n),
        .s_data(a_p1_spk8), .s_valid(a_p1_vld8), .s_ready(a_p1_rdy8),
        .m_data(a_p1_spk4), .m_valid(a_p1_vld4), .m_ready(a_p1_rdy4)
    );

    // =========================================================================
    // DUT B: Layer 6 (8x8, 116->112, P_IN=4, P_OUT=4) -> Pool6_s1 (STRIDE=1)
    // =========================================================================
    reg        b_clear_vmem;
    reg  [3:0] b_in_spk;
    reg        b_in_vld;
    wire       b_in_rdy;
    wire [3:0] b_l6_spk; wire b_l6_vld, b_l6_rdy;
    wire [3:0] b_p6_spk; wire b_p6_vld;
    reg        b_p6_rdy;

    snn_cin_conv #(
        .IS_FIRST_LAYER  (0),
        .KERNEL_SIZE     (3),
        .IMG_W           (8),
        .IMG_H           (8),
        .IN_CH           (116),
        .OUT_CH          (112),
        .P_IN            (4),
        .P_OUT           (4),
        .V_TH_INT        (32'sd642),
        .WEIGHT_MEM_FILE ("fpga_exports/layer6_w_2d_pe.mem"),
        .BIAS_MEM_FILE   ("fpga_exports/layer6_b_2d_pe.mem")
    ) u_dut_l6 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(b_clear_vmem),
        .s_data(b_in_spk),  .s_valid(b_in_vld), .s_ready(b_in_rdy),
        .m_spike(b_l6_spk), .m_valid(b_l6_vld), .m_ready(b_l6_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(8), .IMG_H(8), .CHANNELS(112), .STRIDE(1), .VEC_W(4)
    ) u_dut_p6_s1 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(b_l6_spk), .s_valid(b_l6_vld), .s_ready(b_l6_rdy),
        .m_spike(b_p6_spk), .m_valid(b_p6_vld), .m_ready(b_p6_rdy)
    );

    // =========================================================================
    // DUT C: Route Cascade: Layer11 (1x1) + Skip(Layer5) -> UpsampleConcat ->
    //        Layer12 (3x3) -> Layer13 (`h2_out` 1x1 32-bit Detection Head)
    // =========================================================================
    reg                c_clear_vmem;
    reg  [3:0]         c_l8_spk;    reg  c_l8_vld;    wire c_l8_rdy;
    reg  [3:0]         c_skip5_spk; reg  c_skip5_vld; wire c_skip5_rdy;

    wire [3:0]         c_l11_spk; wire c_l11_vld, c_l11_rdy;
    wire [3:0]         c_cat_spk; wire c_cat_vld, c_cat_rdy;
    wire [3:0]         c_l12_spk; wire c_l12_vld, c_l12_rdy;
    wire signed [31:0] c_h2_data;
    wire               c_h2_vld;
    reg                c_h2_rdy;

    snn_cin_conv #(
        .IS_FIRST_LAYER  (0), .KERNEL_SIZE(1),
        .IMG_W(8), .IMG_H(8), .IN_CH(128), .OUT_CH(44),
        .P_IN(4), .P_OUT(4), .V_TH_INT(32'sd172),
        .WEIGHT_MEM_FILE ("fpga_exports/layer11_w_2d_pe.mem"),
        .BIAS_MEM_FILE   ("fpga_exports/layer11_b_2d_pe.mem")
    ) u_dut_l11 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(c_clear_vmem),
        .s_data(c_l8_spk),   .s_valid(c_l8_vld),  .s_ready(c_l8_rdy),
        .m_spike(c_l11_spk), .m_valid(c_l11_vld), .m_ready(c_l11_rdy)
    );

    upsample_concat #(
        .DEEP_W(8), .DEEP_H(8), .DEEP_CH(44), .SKIP_CH(116), .VEC_W(4)
    ) u_dut_upcat (
        .clk(clk), .rst_n(rst_n),
        .s_deep_spike(c_l11_spk),   .s_deep_valid(c_l11_vld),   .s_deep_ready(c_l11_rdy),
        .s_skip_spike(c_skip5_spk), .s_skip_valid(c_skip5_vld), .s_skip_ready(c_skip5_rdy),
        .m_spike(c_cat_spk),        .m_valid(c_cat_vld),        .m_ready(c_cat_rdy)
    );

    snn_cin_conv #(
        .IS_FIRST_LAYER  (0), .KERNEL_SIZE(3),
        .IMG_W(16), .IMG_H(16), .IN_CH(160), .OUT_CH(64),
        .P_IN(4), .P_OUT(4), .V_TH_INT(32'sd917),
        .WEIGHT_MEM_FILE ("fpga_exports/layer12_w_2d_pe.mem"),
        .BIAS_MEM_FILE   ("fpga_exports/layer12_b_2d_pe.mem")
    ) u_dut_l12 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(c_clear_vmem),
        .s_data(c_cat_spk),  .s_valid(c_cat_vld), .s_ready(c_cat_rdy),
        .m_spike(c_l12_spk), .m_valid(c_l12_vld), .m_ready(c_l12_rdy)
    );

    yolo_head_1x1 #(
        .IMG_W(16), .IMG_H(16), .IN_CH(64), .OUT_CH(24),
        .P_IN(4), .P_OUT(4),
        .WEIGHT_MEM_FILE ("fpga_exports/layer13_w_2d_pe.mem"),
        .BIAS_MEM_FILE   ("fpga_exports/layer13_b_2d_pe.mem")
    ) u_dut_l13 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(c_l12_spk),    .s_valid(c_l12_vld), .s_ready(c_l12_rdy),
        .m_conv_out(c_h2_data), .m_valid(c_h2_vld),  .m_ready(c_h2_rdy)
    );

    // =========================================================================
    // Testbench Buffers & Vectorized Capture Monitors
    // =========================================================================
    reg [7:0]         img_buf      [0:3*256*256-1];
    reg               cap_l1_spk   [0:8*256*256-1];
    reg               cap_p1_spk   [0:8*128*128-1];
    integer           cnt_l1_beats, cnt_p1_beats;

    reg               in_l6_buf    [0:116*8*8-1];
    reg               cap_l6_spk   [0:112*8*8-1];
    reg               cap_p6_spk   [0:112*8*8-1];
    integer           cnt_l6_beats, cnt_p6_beats;

    reg               in_l8_buf    [0:128*8*8-1];
    reg               in_skip5_buf [0:116*16*16-1];
    reg               cap_cat_spk  [0:160*16*16-1];
    reg               cap_l12_spk  [0:64*16*16-1];
    reg signed [31:0] cap_h2_out   [0:24*16*16-1];
    integer           cnt_cat_beats, cnt_l12_beats, cnt_h2_out;

    integer m_lane;
    always @(posedge clk) begin
        // Layer 1: P_OUT = 8 (1 beat/pixel)
        if (a_l1_vld && a_l1_rdy) begin
            for (m_lane = 0; m_lane < 8; m_lane = m_lane + 1)
                cap_l1_spk[m_lane * 65536 + cnt_l1_beats] <= a_l1_spk[m_lane];
            cnt_l1_beats <= cnt_l1_beats + 1;
        end
        // Pool1 + Gearbox: 4-bit beats (2 beats/pixel on 128x128)
        if (a_p1_vld4 && a_p1_rdy4) begin
            for (m_lane = 0; m_lane < 4; m_lane = m_lane + 1)
                cap_p1_spk[((cnt_p1_beats % 2) * 4 + m_lane) * 16384 + (cnt_p1_beats / 2)] <= a_p1_spk4[m_lane];
            cnt_p1_beats <= cnt_p1_beats + 1;
        end
        // Layer 6: 112 channels -> 28 groups of 4 on 8x8 (64 pixels)
        if (b_l6_vld && b_l6_rdy) begin
            for (m_lane = 0; m_lane < 4; m_lane = m_lane + 1)
                cap_l6_spk[((cnt_l6_beats % 28) * 4 + m_lane) * 64 + (cnt_l6_beats / 28)] <= b_l6_spk[m_lane];
            cnt_l6_beats <= cnt_l6_beats + 1;
        end
        // Pool6_s1: 28 groups of 4 on 8x8 (64 pixels)
        if (b_p6_vld && b_p6_rdy) begin
            for (m_lane = 0; m_lane < 4; m_lane = m_lane + 1)
                cap_p6_spk[((cnt_p6_beats % 28) * 4 + m_lane) * 64 + (cnt_p6_beats / 28)] <= b_p6_spk[m_lane];
            cnt_p6_beats <= cnt_p6_beats + 1;
        end
        // UpsampleConcat: 160 channels -> 40 groups of 4 on 16x16 (256 pixels)
        if (c_cat_vld && c_cat_rdy) begin
            for (m_lane = 0; m_lane < 4; m_lane = m_lane + 1)
                cap_cat_spk[((cnt_cat_beats % 40) * 4 + m_lane) * 256 + (cnt_cat_beats / 40)] <= c_cat_spk[m_lane];
            cnt_cat_beats <= cnt_cat_beats + 1;
        end
        // Layer 12: 64 channels -> 16 groups of 4 on 16x16 (256 pixels)
        if (c_l12_vld && c_l12_rdy) begin
            for (m_lane = 0; m_lane < 4; m_lane = m_lane + 1)
                cap_l12_spk[((cnt_l12_beats % 16) * 4 + m_lane) * 256 + (cnt_l12_beats / 16)] <= c_l12_spk[m_lane];
            cnt_l12_beats <= cnt_l12_beats + 1;
        end
        // Head 2 (Layer 13): scalar 32-bit stream (24 channels on 16x16)
        if (c_h2_vld && c_h2_rdy) begin
            cap_h2_out[((cnt_h2_out % 24) * 256) + (cnt_h2_out / 24)] <= c_h2_data;
            cnt_h2_out <= cnt_h2_out + 1;
        end
    end

    integer fd, rc, f_idx, t_step, c, cg, lane, h, w, idx;
    integer gold_val, hw_val;

    initial begin
        rst_n = 1'b0;
        a_clear_vmem = 1'b0; a_pix_u8 = 8'd0; a_pix_valid = 1'b0; a_p1_rdy4 = 1'b1;
        b_clear_vmem = 1'b0; b_in_spk = 4'd0; b_in_vld = 1'b0;    b_p6_rdy  = 1'b1;
        c_clear_vmem = 1'b0; c_l8_spk = 4'd0; c_l8_vld = 1'b0;
        c_skip5_spk  = 4'd0; c_skip5_vld = 1'b0; c_h2_rdy = 1'b1;

        total_mismatches = 0;
        cnt_l1_beats = 0; cnt_p1_beats = 0;
        cnt_l6_beats = 0; cnt_p6_beats = 0;
        cnt_cat_beats = 0; cnt_l12_beats = 0; cnt_h2_out = 0;

        repeat (6) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        $display("============================================================================");
        $display(" [TB_VERIFY_LAYERS] Starting 2D (P_IN x P_OUT) Module & Cascade Verification");
        $display("============================================================================");

        // =====================================================================
        // TEST B: Layer 6 (Zero-DSP 3x3 4x4 PE) + Pool6_s1 (STRIDE=1, VEC_W=4)
        // =====================================================================
        sub_mismatches = 0;
        u_dut_l6.use_zero_vmem = 1'b0;
        fd = $fopen("fpga_exports/golden_vectors/frame_0/layer6_v_mem.txt", "r");
        if (fd == 0) begin $display("ERROR opening frame_0/layer6_v_mem.txt"); $finish; end
        for (c = 0; c < 112; c = c + 1)
            for (h = 0; h < 8; h = h + 1)
                for (w = 0; w < 8; w = w + 1) begin
                    rc = $fscanf(fd, "%d", gold_val);
                    u_dut_l6.gen_vmem_bram.v_mem_ram[(h * 8 + w) * 28 + (c / 4)][(c % 4) * 32 +: 32] = gold_val;
                end
        $fclose(fd);

        for (f_idx = 1; f_idx <= 4; f_idx = f_idx + 1) begin
            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer6_in.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer6_in.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer6_in.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer6_in.txt", "r");
            endcase
            for (idx = 0; idx < 116*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                in_l6_buf[idx] = gold_val[0];
            end
            $fclose(fd);

            cnt_l6_beats = 0;
            cnt_p6_beats = 0;
            #1;
            for (h = 0; h < 8; h = h + 1)
                for (w = 0; w < 8; w = w + 1)
                    for (cg = 0; cg < 29; cg = cg + 1) begin
                        for (lane = 0; lane < 4; lane = lane + 1)
                            b_in_spk[lane] = in_l6_buf[(cg * 4 + lane) * 64 + h * 8 + w];
                        b_in_vld = 1'b1;
                        @(posedge clk);
                        while (b_in_rdy !== 1'b1) @(posedge clk);
                        #1;
                    end
            b_in_vld = 1'b0;

            wait (cnt_p6_beats == 28 * 64);
            repeat (4) @(posedge clk);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer6_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer6_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer6_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer6_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 112*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l6_spk[idx] !== gold_val[0]) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer6_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer6_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer6_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer6_v_mem.txt", "r");
            endcase
            for (c = 0; c < 112; c = c + 1)
                for (h = 0; h < 8; h = h + 1)
                    for (w = 0; w < 8; w = w + 1) begin
                        rc = $fscanf(fd, "%d", gold_val);
                        hw_val = $signed(u_dut_l6.gen_vmem_bram.v_mem_ram[(h * 8 + w) * 28 + (c / 4)][(c % 4) * 32 +: 32]);
                        if (hw_val !== gold_val) sub_mismatches = sub_mismatches + 1;
                    end
            $fclose(fd);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer7_in.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer7_in.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer7_in.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer7_in.txt", "r");
            endcase
            for (idx = 0; idx < 112*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_p6_spk[idx] !== gold_val[0]) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);
        end
        $display("  [Subtest B] Layer6 (4x4 PE) + Pool6_s1 (STRIDE=1, VEC_W=4) Frames 1..4 | Mismatches = %0d", sub_mismatches);
        total_mismatches = total_mismatches + sub_mismatches;

        // =====================================================================
        // TEST C: Route + Upsample2x + SkipFIFO Concat + Layer12 + Head2 (4x4 PE)
        // =====================================================================
        sub_mismatches = 0;
        u_dut_l11.use_zero_vmem = 1'b0;
        u_dut_l12.use_zero_vmem = 1'b0;

        fd = $fopen("fpga_exports/golden_vectors/frame_0/layer11_v_mem.txt", "r");
        for (c = 0; c < 44; c = c + 1)
            for (h = 0; h < 8; h = h + 1)
                for (w = 0; w < 8; w = w + 1) begin
                    rc = $fscanf(fd, "%d", gold_val);
                    u_dut_l11.gen_vmem_bram.v_mem_ram[(h * 8 + w) * 11 + (c / 4)][(c % 4) * 32 +: 32] = gold_val;
                end
        $fclose(fd);

        fd = $fopen("fpga_exports/golden_vectors/frame_0/layer12_v_mem.txt", "r");
        for (c = 0; c < 64; c = c + 1)
            for (h = 0; h < 16; h = h + 1)
                for (w = 0; w < 16; w = w + 1) begin
                    rc = $fscanf(fd, "%d", gold_val);
                    u_dut_l12.gen_vmem_bram.v_mem_ram[(h * 16 + w) * 16 + (c / 4)][(c % 4) * 32 +: 32] = gold_val;
                end
        $fclose(fd);

        for (f_idx = 1; f_idx <= 4; f_idx = f_idx + 1) begin
            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer11_in.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer11_in.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer11_in.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer11_in.txt", "r");
            endcase
            for (idx = 0; idx < 128*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                in_l8_buf[idx] = gold_val[0];
            end
            $fclose(fd);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer5_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer5_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer5_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer5_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 116*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                in_skip5_buf[idx] = gold_val[0];
            end
            $fclose(fd);

            cnt_cat_beats = 0; cnt_l12_beats = 0; cnt_h2_out = 0;

            #1;
            for (h = 0; h < 16; h = h + 1)
                for (w = 0; w < 16; w = w + 1)
                    for (cg = 0; cg < 29; cg = cg + 1) begin
                        for (lane = 0; lane < 4; lane = lane + 1)
                            c_skip5_spk[lane] = in_skip5_buf[(cg * 4 + lane) * 256 + h * 16 + w];
                        c_skip5_vld = 1'b1;
                        @(posedge clk);
                        while (c_skip5_rdy !== 1'b1) @(posedge clk);
                        #1;
                    end
            c_skip5_vld = 1'b0;

            for (h = 0; h < 8; h = h + 1)
                for (w = 0; w < 8; w = w + 1)
                    for (cg = 0; cg < 32; cg = cg + 1) begin
                        for (lane = 0; lane < 4; lane = lane + 1)
                            c_l8_spk[lane] = in_l8_buf[(cg * 4 + lane) * 64 + h * 8 + w];
                        c_l8_vld = 1'b1;
                        @(posedge clk);
                        while (c_l8_rdy !== 1'b1) @(posedge clk);
                        #1;
                    end
            c_l8_vld = 1'b0;

            wait (cnt_h2_out == 24 * 256);
            repeat (4) @(posedge clk);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer12_in.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer12_in.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer12_in.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer12_in.txt", "r");
            endcase
            for (idx = 0; idx < 160*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_cat_spk[idx] !== gold_val[0]) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer12_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer12_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer12_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer12_v_mem.txt", "r");
            endcase
            for (c = 0; c < 64; c = c + 1)
                for (h = 0; h < 16; h = h + 1)
                    for (w = 0; w < 16; w = w + 1) begin
                        rc = $fscanf(fd, "%d", gold_val);
                        hw_val = $signed(u_dut_l12.gen_vmem_bram.v_mem_ram[(h * 16 + w) * 16 + (c / 4)][(c % 4) * 32 +: 32]);
                        if (hw_val !== gold_val) sub_mismatches = sub_mismatches + 1;
                    end
            $fclose(fd);

            case (f_idx)
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer13_conv_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer13_conv_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer13_conv_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer13_conv_out.txt", "r");
            endcase
            for (idx = 0; idx < 24*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_h2_out[idx] !== gold_val) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);
        end
        $display("  [Subtest C] Layer11 + UpsampleConcat + Layer12 + Head2(Layer13) | Mismatches = %0d", sub_mismatches);
        total_mismatches = total_mismatches + sub_mismatches;

        // =====================================================================
        // TEST A: Layer 1 (256x256, P_IN=1, P_OUT=8) + Pool1 + Gearbox
        // =====================================================================
        sub_mismatches = 0;
        @(posedge clk); #1;
        a_clear_vmem = 1'b1;
        @(posedge clk); #1;
        a_clear_vmem = 1'b0;

        for (f_idx = 0; f_idx <= 4; f_idx = f_idx + 1) begin
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/raw_input_uint8.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/raw_input_uint8.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/raw_input_uint8.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/raw_input_uint8.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/raw_input_uint8.txt", "r");
            endcase
            for (idx = 0; idx < 3*65536; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                img_buf[idx] = gold_val[7:0];
            end
            $fclose(fd);

            for (t_step = 0; t_step < ((f_idx == 0) ? 8 : 1); t_step = t_step + 1) begin
                cnt_l1_beats = 0;
                cnt_p1_beats = 0;
                #1;
                for (h = 0; h < 256; h = h + 1)
                    for (w = 0; w < 256; w = w + 1)
                        for (c = 0; c < 3; c = c + 1) begin
                            a_pix_u8    = img_buf[c * 65536 + h * 256 + w];
                            a_pix_valid = 1'b1;
                            @(posedge clk);
                            while (a_pix_ready !== 1'b1) @(posedge clk);
                            #1;
                        end
                a_pix_valid = 1'b0;

                wait (cnt_p1_beats == 2 * 16384);
                repeat (4) @(posedge clk);
            end

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer1_spike_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer1_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer1_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer1_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer1_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 8*65536; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l1_spk[idx] !== gold_val[0]) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer1_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer1_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer1_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer1_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer1_v_mem.txt", "r");
            endcase
            for (c = 0; c < 8; c = c + 1)
                for (h = 0; h < 256; h = h + 1)
                    for (w = 0; w < 256; w = w + 1) begin
                        rc = $fscanf(fd, "%d", gold_val);
                        hw_val = $signed(u_dut_l1.gen_vmem_bram.v_mem_ram[h * 256 + w][c * 32 +: 32]);
                        if (hw_val !== gold_val) sub_mismatches = sub_mismatches + 1;
                    end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer2_in.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer2_in.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer2_in.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer2_in.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer2_in.txt", "r");
            endcase
            for (idx = 0; idx < 8*16384; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_p1_spk[idx] !== gold_val[0]) sub_mismatches = sub_mismatches + 1;
            end
            $fclose(fd);
            $display("    -> [Subtest A] Frame %0d (T=%0d) Layer1(1x8 PE)+Pool1+Gearbox verified, mismatches = %0d",
                     f_idx, (f_idx == 0) ? 8 : 1, sub_mismatches);
        end
        $display("  [Subtest A] Layer1 (1x8 PE) + Pool1 + Gearbox Frames 0..4 | Mismatches = %0d", sub_mismatches);
        total_mismatches = total_mismatches + sub_mismatches;

        $display("============================================================================");
        $display(" [TB_VERIFY_LAYERS] SUMMARY: Total Mismatch Count = %0d", total_mismatches);
        if (total_mismatches == 0)
            $display(" STATUS: ALL 2D-PE MODULE & CASCADE BIT-EXACT CHECKS PASSED!");
        else
            $display(" STATUS: FAILED WITH %0d MISMATCHES!", total_mismatches);
        $display("============================================================================");
        $finish;
    end

endmodule
