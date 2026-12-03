`timescale 1ns / 1ps
// =============================================================================
// Testbench: tb_yolov3_tiny_snn
// Description:
//   Full 13-Layer Cycle-Balanced & Frame-Level Pipelined YOLOv3-tiny SNN
//   Hardware Accelerator Verification & Throughput Benchmark.
//
//   Key Verification Capabilities:
//     1. ZERO-GAP FRAME-LEVEL PIPELINING:
//        Preloads all 5 raw video frames into host memory prior to simulation,
//        pulses `clear_vmem` ONCE, and streams all 12 steps (`Frame 0` T=8
//        warmup + `Frames 1..4` T=1 continuous inference) 100% BACK-TO-BACK
//        without waiting for downstream layers to drain! Frame k+1 Pixel (0,0)
//        enters Layer 1 on the exact next clock cycle after Frame k Pixel
//        (255,255) is accepted.
//     2. NON-INTRUSIVE MULTI-FRAME PIPELINE MONITORS:
//        Tracks per-layer active compute cycles, per-layer frame completion
//        intervals, and end-to-end continuous Frame Initiation Interval (II)
//        across all 13 layers simultaneously.
//     3. 100% BIT-EXACT GOLDEN VERIFICATION:
//        Verifies all 5,834,240 Golden Reference values (`spike_out`, residual
//        `v_mem_ram`, and 32-bit `h1_out` / `h2_out`) with Mismatch Count == 0!
// =============================================================================

module tb_yolov3_tiny_snn;

    reg clk = 1'b0;
    always #2.5 clk = ~clk; // 200 MHz simulation clock (5.0 ns period)

    reg                rst_n;
    reg                clear_vmem;
    reg  [7:0]         s_pixel_u8;
    reg                s_pixel_valid;
    wire               s_pixel_ready;

    wire signed [31:0] m_h1_data;
    wire               m_h1_valid;
    reg                m_h1_ready;

    wire signed [31:0] m_h2_data;
    wire               m_h2_valid;
    reg                m_h2_ready;

    yolov3_tiny_snn_top u_dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .clear_vmem    (clear_vmem),
        .s_pixel_u8    (s_pixel_u8),
        .s_pixel_valid (s_pixel_valid),
        .s_pixel_ready (s_pixel_ready),
        .m_h1_data     (m_h1_data),
        .m_h1_valid    (m_h1_valid),
        .m_h1_ready    (m_h1_ready),
        .m_h2_data     (m_h2_data),
        .m_h2_valid    (m_h2_valid),
        .m_h2_ready    (m_h2_ready)
    );

    // =========================================================================
    // 1. Preloaded 5-Frame Raw Image Memory (Zero File-I/O Bubble During Sim)
    // =========================================================================
    reg [7:0] raw_frames [0:5*3*65536-1];

    // =========================================================================
    // 2. Multi-Frame Non-Intrusive Golden Capture Buffers (Frames 0..4, i.e. Steps 7..11)
    // =========================================================================
    reg               cap_l1_spk   [0:5*8*65536-1];
    reg signed [31:0] cap_l1_vmem  [0:5*8*65536-1];

    reg               cap_l5_spk   [0:5*116*256-1];
    reg signed [31:0] cap_l5_vmem  [0:5*116*256-1];

    reg               cap_l8_spk   [0:5*128*64-1];
    reg signed [31:0] cap_l8_vmem  [0:5*128*64-1];

    reg signed [31:0] cap_l9_vmem  [0:5*32*64-1];

    reg               cap_l12_spk  [0:5*64*256-1];
    reg signed [31:0] cap_l12_vmem [0:5*64*256-1];

    reg signed [31:0] cap_h1_out   [0:5*24*64-1];
    reg signed [31:0] cap_h2_out   [0:5*24*256-1];

    // Global free-running hardware cycle counter & per-layer cycle telemetry
    integer sim_cycle;
    reg     telemetry_en;

    integer in_beats_cnt;
    integer in_step_done_cyc  [0:11];
    integer h1_step_done_cyc  [0:11];
    integer h2_step_done_cyc  [0:11];

    // Per-layer total output beats & per-layer active MAC cycles across 12 steps
    integer l_out_beats [1:13];
    integer l_mac_cycs  [1:13];
    integer l_step_done [1:13][0:11];

    // Per-layer V_mem writeback counters for non-intrusive cross-frame capture
    integer wb_cnt_l1, wb_cnt_l5, wb_cnt_l8, wb_cnt_l9, wb_cnt_l12;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sim_cycle <= 0;
        end else if (telemetry_en) begin
            sim_cycle <= sim_cycle + 1;
        end
    end

    // Track exact input frame ingestion boundaries (`s_pixel_valid && s_pixel_ready`)
    always @(posedge clk) begin
        if (telemetry_en && s_pixel_valid && s_pixel_ready) begin
            if ((in_beats_cnt % 196608) == 196607) begin
                in_step_done_cyc[in_beats_cnt / 196608] <= sim_cycle;
            end
            in_beats_cnt <= in_beats_cnt + 1;
        end
    end

    // Count exact active 2D-PE MAC cycles (`pipe_en && s1_valid`) per layer
    always @(posedge clk) begin
        if (telemetry_en) begin
            if (u_dut.u_layer1.pipe_en            && u_dut.u_layer1.s1_valid)            l_mac_cycs[1]  <= l_mac_cycs[1]  + 1;
            if (u_dut.u_layer2.pipe_en            && u_dut.u_layer2.s1_valid)            l_mac_cycs[2]  <= l_mac_cycs[2]  + 1;
            if (u_dut.u_layer3.pipe_en            && u_dut.u_layer3.s1_valid)            l_mac_cycs[3]  <= l_mac_cycs[3]  + 1;
            if (u_dut.u_layer4.pipe_en            && u_dut.u_layer4.s1_valid)            l_mac_cycs[4]  <= l_mac_cycs[4]  + 1;
            if (u_dut.u_layer5.pipe_en            && u_dut.u_layer5.s1_valid)            l_mac_cycs[5]  <= l_mac_cycs[5]  + 1;
            if (u_dut.u_layer6.pipe_en            && u_dut.u_layer6.s1_valid)            l_mac_cycs[6]  <= l_mac_cycs[6]  + 1;
            if (u_dut.u_layer7.pipe_en            && u_dut.u_layer7.s1_valid)            l_mac_cycs[7]  <= l_mac_cycs[7]  + 1;
            if (u_dut.u_layer8.pipe_en            && u_dut.u_layer8.s1_valid)            l_mac_cycs[8]  <= l_mac_cycs[8]  + 1;
            if (u_dut.u_layer9_h1_conv.pipe_en    && u_dut.u_layer9_h1_conv.s1_valid)    l_mac_cycs[9]  <= l_mac_cycs[9]  + 1;
            if (u_dut.u_layer10_h1_out.pipe_en    && u_dut.u_layer10_h1_out.s1_valid)    l_mac_cycs[10] <= l_mac_cycs[10] + 1;
            if (u_dut.u_layer11_route_conv.pipe_en && u_dut.u_layer11_route_conv.s1_valid) l_mac_cycs[11] <= l_mac_cycs[11] + 1;
            if (u_dut.u_layer12_h2_conv.pipe_en   && u_dut.u_layer12_h2_conv.s1_valid)   l_mac_cycs[12] <= l_mac_cycs[12] + 1;
            if (u_dut.u_layer13_h2_out.pipe_en    && u_dut.u_layer13_h2_out.s1_valid)    l_mac_cycs[13] <= l_mac_cycs[13] + 1;
        end
    end

    // Non-intrusive Output Spike, Wide V_mem Writeback & Detection Head Monitors
    integer ln;
    integer s_id, b_in_s, f_slot;
    always @(posedge clk) begin
        if (telemetry_en) begin
            // --- Layer 1 (256x256, OUT_CH=8, P_OUT=8 -> 65,536 beats/step) ---
            if (u_dut.l1_vld && u_dut.l1_rdy) begin
                s_id   = l_out_beats[1] / 65536;
                b_in_s = l_out_beats[1] % 65536;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 8; ln = ln + 1)
                        cap_l1_spk[f_slot * (8*65536) + ln * 65536 + b_in_s] <= u_dut.l1_spk[ln];
                end
                if (b_in_s == 65535) l_step_done[1][s_id] <= sim_cycle;
                l_out_beats[1] <= l_out_beats[1] + 1;
            end
            if (u_dut.u_layer1.vmem_we) begin
                s_id   = wb_cnt_l1 / 65536;
                b_in_s = u_dut.u_layer1.s2_vmem_addr;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 8; ln = ln + 1)
                        cap_l1_vmem[f_slot * (8*65536) + ln * 65536 + b_in_s] <= $signed(u_dut.u_layer1.cin_vwb_word[ln*32 +: 32]);
                end
                wb_cnt_l1 <= wb_cnt_l1 + 1;
            end

            // --- Layer 2 (128x128, OUT_CH=16, P_OUT=4 -> 65,536 beats/step) ---
            if (u_dut.l2_vld && u_dut.l2_rdy) begin
                if ((l_out_beats[2] % 65536) == 65535) l_step_done[2][l_out_beats[2] / 65536] <= sim_cycle;
                l_out_beats[2] <= l_out_beats[2] + 1;
            end

            // --- Layer 3 (64x64, OUT_CH=24, P_OUT=4 -> 24,576 beats/step) ---
            if (u_dut.l3_vld && u_dut.l3_rdy) begin
                if ((l_out_beats[3] % 24576) == 24575) l_step_done[3][l_out_beats[3] / 24576] <= sim_cycle;
                l_out_beats[3] <= l_out_beats[3] + 1;
            end

            // --- Layer 4 (32x32, OUT_CH=48, P_OUT=4 -> 12,288 beats/step) ---
            if (u_dut.l4_vld && u_dut.l4_rdy) begin
                if ((l_out_beats[4] % 12288) == 12287) l_step_done[4][l_out_beats[4] / 12288] <= sim_cycle;
                l_out_beats[4] <= l_out_beats[4] + 1;
            end

            // --- Layer 5 (16x16, OUT_CH=116, P_OUT=4 -> 256*29 = 7,424 beats/step) ---
            if (u_dut.l5_vld && u_dut.l5_rdy) begin
                s_id   = l_out_beats[5] / 7424;
                b_in_s = l_out_beats[5] % 7424;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l5_spk[f_slot * (116*256) + ((b_in_s % 29)*4 + ln)*256 + (b_in_s / 29)] <= u_dut.l5_spk[ln];
                end
                if (b_in_s == 7423) l_step_done[5][s_id] <= sim_cycle;
                l_out_beats[5] <= l_out_beats[5] + 1;
            end
            if (u_dut.u_layer5.vmem_we) begin
                s_id   = wb_cnt_l5 / 7424;
                b_in_s = u_dut.u_layer5.s2_vmem_addr;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l5_vmem[f_slot * (116*256) + ((b_in_s % 29)*4 + ln)*256 + (b_in_s / 29)] <= $signed(u_dut.u_layer5.cin_vwb_word[ln*32 +: 32]);
                end
                wb_cnt_l5 <= wb_cnt_l5 + 1;
            end

            // --- Layer 6 (8x8, OUT_CH=112, P_OUT=4 -> 64*28 = 1,792 beats/step) ---
            if (u_dut.l6_vld && u_dut.l6_rdy) begin
                if ((l_out_beats[6] % 1792) == 1791) l_step_done[6][l_out_beats[6] / 1792] <= sim_cycle;
                l_out_beats[6] <= l_out_beats[6] + 1;
            end

            // --- Layer 7 (8x8, OUT_CH=364, P_OUT=4 -> 64*91 = 5,824 beats/step) ---
            if (u_dut.l7_vld && u_dut.l7_rdy) begin
                if ((l_out_beats[7] % 5824) == 5823) l_step_done[7][l_out_beats[7] / 5824] <= sim_cycle;
                l_out_beats[7] <= l_out_beats[7] + 1;
            end

            // --- Layer 8 (8x8, OUT_CH=128, P_OUT=4 -> 64*32 = 2,048 beats/step) ---
            if (u_dut.l8_vld && u_dut.l8_rdy) begin
                s_id   = l_out_beats[8] / 2048;
                b_in_s = l_out_beats[8] % 2048;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l8_spk[f_slot * (128*64) + ((b_in_s % 32)*4 + ln)*64 + (b_in_s / 32)] <= u_dut.l8_spk[ln];
                end
                if (b_in_s == 2047) l_step_done[8][s_id] <= sim_cycle;
                l_out_beats[8] <= l_out_beats[8] + 1;
            end
            if (u_dut.u_layer8.vmem_we) begin
                s_id   = wb_cnt_l8 / 2048;
                b_in_s = u_dut.u_layer8.s2_vmem_addr;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l8_vmem[f_slot * (128*64) + ((b_in_s % 32)*4 + ln)*64 + (b_in_s / 32)] <= $signed(u_dut.u_layer8.cin_vwb_word[ln*32 +: 32]);
                end
                wb_cnt_l8 <= wb_cnt_l8 + 1;
            end

            // --- Layer 9 (8x8, OUT_CH=32, P_OUT=4 -> 64*8 = 512 beats/step) ---
            if (u_dut.l9_vld && u_dut.l9_rdy) begin
                if ((l_out_beats[9] % 512) == 511) l_step_done[9][l_out_beats[9] / 512] <= sim_cycle;
                l_out_beats[9] <= l_out_beats[9] + 1;
            end
            if (u_dut.u_layer9_h1_conv.vmem_we) begin
                s_id   = wb_cnt_l9 / 512;
                b_in_s = u_dut.u_layer9_h1_conv.s2_vmem_addr;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l9_vmem[f_slot * (32*64) + ((b_in_s % 8)*4 + ln)*64 + (b_in_s / 8)] <= $signed(u_dut.u_layer9_h1_conv.cin_vwb_word[ln*32 +: 32]);
                end
                wb_cnt_l9 <= wb_cnt_l9 + 1;
            end

            // --- Layer 10 (`h1_out` 8x8x24 = 1,536 scalar 32-bit outputs/step) ---
            if (m_h1_valid && m_h1_ready) begin
                s_id   = l_out_beats[10] / 1536;
                b_in_s = l_out_beats[10] % 1536;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    cap_h1_out[f_slot * 1536 + ((b_in_s % 24)*64) + (b_in_s / 24)] <= m_h1_data;
                end
                if (b_in_s == 1535) begin
                    l_step_done[10][s_id] <= sim_cycle;
                    h1_step_done_cyc[s_id] <= sim_cycle;
                end
                l_out_beats[10] <= l_out_beats[10] + 1;
            end

            // --- Layer 11 (`route_conv` 8x8, OUT_CH=44, P_OUT=4 -> 64*11 = 704 beats/step) ---
            if (u_dut.l11_vld && u_dut.l11_rdy) begin
                if ((l_out_beats[11] % 704) == 703) l_step_done[11][l_out_beats[11] / 704] <= sim_cycle;
                l_out_beats[11] <= l_out_beats[11] + 1;
            end

            // --- Layer 12 (`h2_conv` 16x16, OUT_CH=64, P_OUT=4 -> 256*16 = 4,096 beats/step) ---
            if (u_dut.l12_vld && u_dut.l12_rdy) begin
                s_id   = l_out_beats[12] / 4096;
                b_in_s = l_out_beats[12] % 4096;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l12_spk[f_slot * (64*256) + ((b_in_s % 16)*4 + ln)*256 + (b_in_s / 16)] <= u_dut.l12_spk[ln];
                end
                if (b_in_s == 4095) l_step_done[12][s_id] <= sim_cycle;
                l_out_beats[12] <= l_out_beats[12] + 1;
            end
            if (u_dut.u_layer12_h2_conv.vmem_we) begin
                s_id   = wb_cnt_l12 / 4096;
                b_in_s = u_dut.u_layer12_h2_conv.s2_vmem_addr;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    for (ln = 0; ln < 4; ln = ln + 1)
                        cap_l12_vmem[f_slot * (64*256) + ((b_in_s % 16)*4 + ln)*256 + (b_in_s / 16)] <= $signed(u_dut.u_layer12_h2_conv.cin_vwb_word[ln*32 +: 32]);
                end
                wb_cnt_l12 <= wb_cnt_l12 + 1;
            end

            // --- Layer 13 (`h2_out` 16x16x24 = 6,144 scalar 32-bit outputs/step) ---
            if (m_h2_valid && m_h2_ready) begin
                s_id   = l_out_beats[13] / 6144;
                b_in_s = l_out_beats[13] % 6144;
                if (s_id >= 7 && s_id <= 11) begin
                    f_slot = s_id - 7;
                    cap_h2_out[f_slot * 6144 + ((b_in_s % 24)*256) + (b_in_s / 24)] <= m_h2_data;
                end
                if (b_in_s == 6143) begin
                    l_step_done[13][s_id] <= sim_cycle;
                    h2_step_done_cyc[s_id] <= sim_cycle;
                end
                l_out_beats[13] <= l_out_beats[13] + 1;
            end
        end
    end

    integer fd, rc, f_idx, step_idx, src_frame, c, h, w, idx, li;
    integer gold_val, hw_ram_val;
    integer frame_spk_err, frame_vmem_err, frame_head_err;
    integer grand_total_mismatches;
    integer total_checked_values;
    integer ii_in_avg, ii_out_avg;
    real    fps_150mhz, fps_200mhz;

    initial begin
        rst_n         = 1'b0;
        clear_vmem    = 1'b0;
        s_pixel_u8    = 8'd0;
        s_pixel_valid = 1'b0;
        m_h1_ready    = 1'b1;
        m_h2_ready    = 1'b1;
        telemetry_en  = 1'b0;

        in_beats_cnt  = 0;
        wb_cnt_l1     = 0;
        wb_cnt_l5     = 0;
        wb_cnt_l8     = 0;
        wb_cnt_l9     = 0;
        wb_cnt_l12    = 0;
        for (li = 1; li <= 13; li = li + 1) begin
            l_out_beats[li] = 0;
            l_mac_cycs[li]  = 0;
        end

        grand_total_mismatches = 0;
        total_checked_values   = 0;

        // Preload all 5 raw uint8 frames prior to cycle 0 so streaming has ZERO testbench pause
        for (f_idx = 0; f_idx <= 4; f_idx = f_idx + 1) begin
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/raw_input_uint8.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/raw_input_uint8.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/raw_input_uint8.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/raw_input_uint8.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/raw_input_uint8.txt", "r");
            endcase
            if (fd == 0) begin
                $display("FATAL: Cannot open raw_input_uint8.txt for frame %0d", f_idx);
                $finish;
            end
            for (idx = 0; idx < 3*65536; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                raw_frames[f_idx * (3*65536) + idx] = gold_val[7:0];
            end
            $fclose(fd);
        end

        repeat (8) @(posedge clk);
        rst_n = 1'b1;
        repeat (4) @(posedge clk);

        $display("================================================================================");
        $display(" [TB_YOLOV3_TINY_SNN] High-Throughput 2D-PE + Frame-Level Pipelined Verification");
        $display(" Streaming 12 Consecutive Steps (Frame0 T=8 + Frames 1..4 T=1) ZERO-GAP!");
        $display("================================================================================");

        // Pulse clear_vmem ONCE prior to Frame 0!
        @(posedge clk); #1;
        clear_vmem = 1'b1;
        @(posedge clk); #1;
        clear_vmem   = 1'b0;
        telemetry_en = 1'b1;

        // ---------------------------------------------------------------------
        // Stream ALL 12 steps BACK-TO-BACK with ZERO pause between frames!
        // Steps 0..7 -> Frame 0 (T=8); Steps 8..11 -> Frames 1..4 (T=1 each)
        // ---------------------------------------------------------------------
        for (step_idx = 0; step_idx < 12; step_idx = step_idx + 1) begin
            src_frame = (step_idx < 8) ? 0 : (step_idx - 7);
            for (h = 0; h < 256; h = h + 1) begin
                for (w = 0; w < 256; w = w + 1) begin
                    for (c = 0; c < 3; c = c + 1) begin
                        s_pixel_u8    = raw_frames[src_frame * 196608 + c * 65536 + h * 256 + w];
                        s_pixel_valid = 1'b1;
                        @(posedge clk);
                        while (s_pixel_ready !== 1'b1) @(posedge clk);
                        #1;
                    end
                end
            end
            $display("  [Input Stream] Completed feeding Step %2d/12 (Frame %0d) at cycle %0d",
                     step_idx + 1, src_frame, sim_cycle);
        end
        s_pixel_valid = 1'b0;

        // Wait for the final Frame 4 outputs on both Detection Heads (`12 * 1536` & `12 * 6144`)
        wait ((l_out_beats[10] == 12 * 1536) && (l_out_beats[13] == 12 * 6144));
        repeat (10) @(posedge clk);
        telemetry_en = 1'b0;

        // ---------------------------------------------------------------------
        // Bit-Exact Golden Verification Across All 5 Frames (5,834,240 Elements)
        // ---------------------------------------------------------------------
        $display("--------------------------------------------------------------------------------");
        $display(" Verifying 5,834,240 Golden Elements Across Frames 0..4...");
        for (f_idx = 0; f_idx <= 4; f_idx = f_idx + 1) begin
            frame_spk_err  = 0;
            frame_vmem_err = 0;
            frame_head_err = 0;

            // Layer 1 Spike & V_mem
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer1_spike_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer1_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer1_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer1_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer1_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 8*65536; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l1_spk[f_idx * (8*65536) + idx] !== gold_val[0])
                    frame_spk_err = frame_spk_err + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer1_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer1_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer1_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer1_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer1_v_mem.txt", "r");
            endcase
            for (idx = 0; idx < 8*65536; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l1_vmem[f_idx * (8*65536) + idx] !== gold_val)
                    frame_vmem_err = frame_vmem_err + 1;
                if (f_idx == 4) begin
                    hw_ram_val = $signed(u_dut.u_layer1.gen_vmem_uram.v_mem_ram[idx % 65536][(idx / 65536)*32 +: 32]);
                    if (hw_ram_val !== gold_val) frame_vmem_err = frame_vmem_err + 1;
                end
            end
            $fclose(fd);

            // Layer 5 Spike & V_mem
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer5_spike_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer5_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer5_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer5_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer5_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 116*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l5_spk[f_idx * (116*256) + idx] !== gold_val[0])
                    frame_spk_err = frame_spk_err + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer5_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer5_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer5_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer5_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer5_v_mem.txt", "r");
            endcase
            for (idx = 0; idx < 116*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l5_vmem[f_idx * (116*256) + idx] !== gold_val)
                    frame_vmem_err = frame_vmem_err + 1;
            end
            $fclose(fd);

            // Layer 8 Spike & V_mem
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer8_spike_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer8_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer8_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer8_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer8_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 128*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l8_spk[f_idx * (128*64) + idx] !== gold_val[0])
                    frame_spk_err = frame_spk_err + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer8_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer8_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer8_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer8_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer8_v_mem.txt", "r");
            endcase
            for (idx = 0; idx < 128*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l8_vmem[f_idx * (128*64) + idx] !== gold_val)
                    frame_vmem_err = frame_vmem_err + 1;
            end
            $fclose(fd);

            // Layer 9 V_mem
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer9_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer9_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer9_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer9_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer9_v_mem.txt", "r");
            endcase
            for (idx = 0; idx < 32*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l9_vmem[f_idx * (32*64) + idx] !== gold_val)
                    frame_vmem_err = frame_vmem_err + 1;
            end
            $fclose(fd);

            // Layer 12 Spike & V_mem
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer12_spike_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer12_spike_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer12_spike_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer12_spike_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer12_spike_out.txt", "r");
            endcase
            for (idx = 0; idx < 64*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l12_spk[f_idx * (64*256) + idx] !== gold_val[0])
                    frame_spk_err = frame_spk_err + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer12_v_mem.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer12_v_mem.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer12_v_mem.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer12_v_mem.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer12_v_mem.txt", "r");
            endcase
            for (idx = 0; idx < 64*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_l12_vmem[f_idx * (64*256) + idx] !== gold_val)
                    frame_vmem_err = frame_vmem_err + 1;
            end
            $fclose(fd);

            // Head 1 (`layer10_conv_out`) & Head 2 (`layer13_conv_out`)
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer10_conv_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer10_conv_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer10_conv_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer10_conv_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer10_conv_out.txt", "r");
            endcase
            for (idx = 0; idx < 24*64; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_h1_out[f_idx * 1536 + idx] !== gold_val)
                    frame_head_err = frame_head_err + 1;
            end
            $fclose(fd);

            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer13_conv_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer13_conv_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer13_conv_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer13_conv_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer13_conv_out.txt", "r");
            endcase
            for (idx = 0; idx < 24*256; idx = idx + 1) begin
                rc = $fscanf(fd, "%d", gold_val);
                if (cap_h2_out[f_idx * 6144 + idx] !== gold_val)
                    frame_head_err = frame_head_err + 1;
            end
            $fclose(fd);

            total_checked_values   = total_checked_values + (8*65536*2) + (116*256*2) + (128*64*2) + (32*64) + (64*256*2) + (24*64) + (24*256);
            grand_total_mismatches = grand_total_mismatches + frame_spk_err + frame_vmem_err + frame_head_err;

            $display("  [Frame %0d | T=%0d | Pipelined] Spike_Err=%0d | V_mem_Err=%0d | Head1&2_Err=%0d",
                     f_idx, (f_idx == 0) ? 8 : 1, frame_spk_err, frame_vmem_err, frame_head_err);
        end

        // ---------------------------------------------------------------------
        // Print Per-Layer Cycle Table & Continuous Frame Initiation Interval (II)
        // ---------------------------------------------------------------------
        $display("================================================================================");
        $display(" [PER-LAYER 2D-PE CYCLE REPORT (MEASURED OVER 12 STEPS IN MODELSIM)]");
        for (li = 1; li <= 13; li = li + 1) begin
            $display("   Layer %2d : Single-Frame Active 2D-PE MAC Cycles = %7d | Steady-State Step II = %7d",
                     li, l_mac_cycs[li] / 12, l_step_done[li][11] - l_step_done[li][10]);
        end

        ii_in_avg  = (in_step_done_cyc[11] - in_step_done_cyc[7]) / 4;
        ii_out_avg = (h2_step_done_cyc[11] - h2_step_done_cyc[7]) / 4;
        fps_150mhz = 150000000.0 / ii_out_avg;
        fps_200mhz = 200000000.0 / ii_out_avg;

        $display("--------------------------------------------------------------------------------");
        $display(" [FRAME-LEVEL OVERLAPPING PIPELINE TELEMETRY]");
        $display("   - Frame 0 End Cycle (Input L1 / Output Head2) : %0d / %0d (Overlap = %0d cyc)",
                 in_step_done_cyc[7], h2_step_done_cyc[7], h2_step_done_cyc[7] - in_step_done_cyc[7]);
        $display("   - Frame 1 End Cycle (Input L1 / Output Head2) : %0d / %0d (II_out = %0d cyc)",
                 in_step_done_cyc[8], h2_step_done_cyc[8], h2_step_done_cyc[8] - h2_step_done_cyc[7]);
        $display("   - Frame 2 End Cycle (Input L1 / Output Head2) : %0d / %0d (II_out = %0d cyc)",
                 in_step_done_cyc[9], h2_step_done_cyc[9], h2_step_done_cyc[9] - h2_step_done_cyc[8]);
        $display("   - Frame 3 End Cycle (Input L1 / Output Head2) : %0d / %0d (II_out = %0d cyc)",
                 in_step_done_cyc[10], h2_step_done_cyc[10], h2_step_done_cyc[10] - h2_step_done_cyc[9]);
        $display("   - Frame 4 End Cycle (Input L1 / Output Head2) : %0d / %0d (II_out = %0d cyc)",
                 in_step_done_cyc[11], h2_step_done_cyc[11], h2_step_done_cyc[11] - h2_step_done_cyc[10]);
        $display("   - Continuous Frame Initiation Interval (II)   : %0d cycles/frame (Input II = %0d)",
                 ii_out_avg, ii_in_avg);
        $display("   - Measured Throughput @ 150 MHz               : %0.2f FPS (Target >= 681 FPS)", fps_150mhz);
        $display("   - Measured Throughput @ 200 MHz               : %0.2f FPS (Target >= 900 FPS)", fps_200mhz);
        $display("--------------------------------------------------------------------------------");
        $display("   - Total Elements Compared                     : %0d", total_checked_values);
        $display("   - Mismatch Count                              : %0d", grand_total_mismatches);
        if (grand_total_mismatches == 0 && ii_out_avg <= 220000)
            $display("   - STATUS : PASS (100%% BIT-EXACT + HIGH-FPS TARGET ACHIEVED!)");
        else
            $display("   - STATUS : CHECK FAILED (Mismatches=%0d, II=%0d)", grand_total_mismatches, ii_out_avg);
        $display("================================================================================");
        $finish;
    end

endmodule
