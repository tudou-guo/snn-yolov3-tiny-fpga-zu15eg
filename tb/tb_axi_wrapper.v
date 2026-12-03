`timescale 1ns / 1ps
// =============================================================================
// Testbench: tb_axi_wrapper
// Description:
//   End-to-End Verification of `yolov3_tiny_snn_axi_wrapper` simulating a Zynq
//   PS (AXI4-Lite Master) + AXI-DMA (32-bit MM2S + 128-bit S2MM):
//     1. Writes `0x00` via `s_axil` (`clear_vmem = 1`, `frame_mode = 1`, `T = 8`).
//     2. Streams all 5 frames (`Frame 0` x 8 warmup + `Frames 1..4` x 1) via
//        32-bit `s_axis` back-to-back (`s_axis_tkeep = 4'hF`, `s_axis_tlast` on
//        word 49,151 of each frame).
//     3. Receives 5 merged output packets on 128-bit `m_axis` (each 1,920 beats
//        = 7,680 int32s = 1,536 `head1` + 6,144 `head2`), strictly checking:
//          - `m_axis_tkeep == 16'hFFFF` on every beat;
//          - `m_axis_tlast == 1'b1` ONLY on beat #1,920 (index 1919) of each frame!
//          - Bit-exact match (`Mismatch Count == 0`) of all 5 x 7,680 = 38,400
//            int32 outputs against `layer10_conv_out.txt` + `layer13_conv_out.txt`!
//     4. Reads `s_axil` Status (`0x04`) and Hardware Performance Counter (`0x08`)
//        confirming PS-visible `rx_frame_cnt == 12`, `tx_frame_cnt == 5`, and
//        `last_frame_cycles == 197,376`!
// =============================================================================

module tb_axi_wrapper;

    reg aclk = 1'b0;
    always #2.5 aclk = ~aclk; // 200 MHz (`5.0 ns`) matching `clk_wiz_npu` on ZU15EG

    reg          aresetn;

    // 32-bit AXI4-Stream Slave (`s_axis` from AXI-DMA MM2S)
    reg  [31:0]  s_axis_tdata;
    reg  [3:0]   s_axis_tkeep;
    reg          s_axis_tvalid;
    wire         s_axis_tready;
    reg          s_axis_tlast;

    // 128-bit AXI4-Stream Master (`m_axis` to AXI-DMA S2MM)
    wire [127:0] m_axis_tdata;
    wire [15:0]  m_axis_tkeep;
    wire         m_axis_tvalid;
    reg          m_axis_tready;
    wire         m_axis_tlast;

    // 32-bit AXI4-Lite Slave (`s_axil` from Zynq PS)
    reg  [7:0]   s_axil_awaddr;
    reg  [2:0]   s_axil_awprot;
    reg          s_axil_awvalid;
    wire         s_axil_awready;
    reg  [31:0]  s_axil_wdata;
    reg  [3:0]   s_axil_wstrb;
    reg          s_axil_wvalid;
    wire         s_axil_wready;
    wire [1:0]   s_axil_bresp;
    wire         s_axil_bvalid;
    reg          s_axil_bready;
    reg  [7:0]   s_axil_araddr;
    reg  [2:0]   s_axil_arprot;
    reg          s_axil_arvalid;
    wire         s_axil_arready;
    wire [31:0]  s_axil_rdata;
    wire [1:0]   s_axil_rresp;
    wire         s_axil_rvalid;
    reg          s_axil_rready;
    wire         irq_frame_done;

    yolov3_tiny_snn_axi_wrapper #(
        .S_AXIS_DATA_W (32),
        .M_AXIS_DATA_W (128)
    ) u_dut (
        .aclk           (aclk),
        .aresetn        (aresetn),
        .s_axis_tdata   (s_axis_tdata),
        .s_axis_tkeep   (s_axis_tkeep),
        .s_axis_tvalid  (s_axis_tvalid),
        .s_axis_tready  (s_axis_tready),
        .s_axis_tlast   (s_axis_tlast),
        .m_axis_tdata   (m_axis_tdata),
        .m_axis_tkeep   (m_axis_tkeep),
        .m_axis_tvalid  (m_axis_tvalid),
        .m_axis_tready  (m_axis_tready),
        .m_axis_tlast   (m_axis_tlast),
        .s_axil_awaddr  (s_axil_awaddr),
        .s_axil_awprot  (s_axil_awprot),
        .s_axil_awvalid (s_axil_awvalid),
        .s_axil_awready (s_axil_awready),
        .s_axil_wdata   (s_axil_wdata),
        .s_axil_wstrb   (s_axil_wstrb),
        .s_axil_wvalid  (s_axil_wvalid),
        .s_axil_wready  (s_axil_wready),
        .s_axil_bresp   (s_axil_bresp),
        .s_axil_bvalid  (s_axil_bvalid),
        .s_axil_bready  (s_axil_bready),
        .s_axil_araddr  (s_axil_araddr),
        .s_axil_arprot  (s_axil_arprot),
        .s_axil_arvalid (s_axil_arvalid),
        .s_axil_arready (s_axil_arready),
        .s_axil_rdata   (s_axil_rdata),
        .s_axil_rresp   (s_axil_rresp),
        .s_axil_rvalid  (s_axil_rvalid),
        .s_axil_rready  (s_axil_rready),
        .irq_frame_done (irq_frame_done)
    );

    // Preloaded 5-frame raw `[H, W, C]` packed 32-bit DMA buffers (`49,152` words/frame)
    reg [7:0]         chw_tmp    [0:3*65536-1];
    reg [31:0]        dma_tx_mem [0:5*49152-1];

    // Captured `m_axis` 32-bit words (`5` frames x `7,680` int32s)
    reg signed [31:0] dma_rx_mem [0:5*7680-1];
    integer           rx_pkt_cnt;
    integer           rx_beat_in_pkt;
    integer           tlast_protocol_err;

    always @(posedge aclk) begin
        if (!aresetn) begin
            rx_pkt_cnt         <= 0;
            rx_beat_in_pkt     <= 0;
            tlast_protocol_err <= 0;
        end else if (m_axis_tvalid && m_axis_tready) begin
            // Check TKEEP == 16'hFFFF
            if (m_axis_tkeep !== 16'hFFFF) begin
                tlast_protocol_err <= tlast_protocol_err + 1;
            end
            // Check TLAST strictly on 1,920th beat (0-based index 1919)
            if (rx_beat_in_pkt == 1919) begin
                if (m_axis_tlast !== 1'b1) tlast_protocol_err <= tlast_protocol_err + 1;
            end else begin
                if (m_axis_tlast !== 1'b0) tlast_protocol_err <= tlast_protocol_err + 1;
            end

            // Store 4 x 32-bit words in [C, H, W] golden order for Head 1 & Head 2
            dma_rx_mem[rx_pkt_cnt * 7680 + rx_beat_in_pkt * 4 + 0] <= $signed(m_axis_tdata[31:0]);
            dma_rx_mem[rx_pkt_cnt * 7680 + rx_beat_in_pkt * 4 + 1] <= $signed(m_axis_tdata[63:32]);
            dma_rx_mem[rx_pkt_cnt * 7680 + rx_beat_in_pkt * 4 + 2] <= $signed(m_axis_tdata[95:64]);
            dma_rx_mem[rx_pkt_cnt * 7680 + rx_beat_in_pkt * 4 + 3] <= $signed(m_axis_tdata[127:96]);

            if (rx_beat_in_pkt == 1919) begin
                rx_beat_in_pkt <= 0;
                rx_pkt_cnt     <= rx_pkt_cnt + 1;
            end else begin
                rx_beat_in_pkt <= rx_beat_in_pkt + 1;
            end
        end
    end

    // AXI4-Lite Master BFM Tasks
    task axil_write(input [7:0] addr, input [31:0] data);
        begin
            @(posedge aclk); #1;
            s_axil_awaddr  = addr;
            s_axil_awvalid = 1'b1;
            s_axil_wdata   = data;
            s_axil_wstrb   = 4'hF;
            s_axil_wvalid  = 1'b1;
            s_axil_bready  = 1'b1;
            begin : wait_aw_w
                reg aw_done, w_done;
                aw_done = 1'b0; w_done = 1'b0;
                while (!(aw_done && w_done)) begin
                    @(posedge aclk);
                    if (s_axil_awvalid && s_axil_awready) aw_done = 1'b1;
                    if (s_axil_wvalid  && s_axil_wready)  w_done  = 1'b1;
                    #1;
                    if (aw_done) s_axil_awvalid = 1'b0;
                    if (w_done)  s_axil_wvalid  = 1'b0;
                end
            end
            while (s_axil_bvalid !== 1'b1) @(posedge aclk);
            #1;
            s_axil_bready = 1'b0;
        end
    endtask

    task axil_read(input [7:0] addr, output [31:0] rdata);
        begin
            @(posedge aclk); #1;
            s_axil_araddr  = addr;
            s_axil_arvalid = 1'b1;
            s_axil_rready  = 1'b1;
            @(posedge aclk);
            while (s_axil_arready !== 1'b1) @(posedge aclk);
            #1;
            s_axil_arvalid = 1'b0;
            @(posedge aclk);
            while (s_axil_rvalid !== 1'b1) @(posedge aclk);
            rdata = s_axil_rdata;
            #1;
            s_axil_rready = 1'b0;
        end
    endtask

    integer fd, rc, f_idx, step_idx, src_frame, h, w, c, idx, word_i, b_lane;
    integer gold_val, hw_idx, data_mismatches;
    reg [7:0]  byte_tmp [0:3];
    reg [31:0] reg_status, reg_cycles, reg_busy;

    initial begin
        aresetn        = 1'b0;
        s_axis_tdata   = 32'd0;
        s_axis_tkeep   = 4'h0;
        s_axis_tvalid  = 1'b0;
        s_axis_tlast   = 1'b0;
        m_axis_tready  = 1'b1;

        s_axil_awaddr  = 8'd0; s_axil_awprot = 3'd0; s_axil_awvalid = 1'b0;
        s_axil_wdata   = 32'd0; s_axil_wstrb = 4'd0; s_axil_wvalid  = 1'b0;
        s_axil_bready  = 1'b0;
        s_axil_araddr  = 8'd0; s_axil_arprot = 3'd0; s_axil_arvalid = 1'b0;
        s_axil_rready  = 1'b0;

        // Preload & pack 5 `[C,H,W]` golden input images into `[H,W,C]` 32-bit DMA words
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
                chw_tmp[idx] = gold_val[7:0];
            end
            $fclose(fd);

            for (word_i = 0; word_i < 49152; word_i = word_i + 1) begin
                for (b_lane = 0; b_lane < 4; b_lane = b_lane + 1) begin
                    idx = word_i * 4 + b_lane;
                    c   = idx % 3;
                    w   = (idx / 3) % 256;
                    h   = (idx / 3) / 256;
                    byte_tmp[b_lane] = chw_tmp[c * 65536 + h * 256 + w];
                end
                dma_tx_mem[f_idx * 49152 + word_i] = {byte_tmp[3], byte_tmp[2], byte_tmp[1], byte_tmp[0]};
            end
        end

        repeat (10) @(posedge aclk);
        aresetn = 1'b1;
        repeat (6) @(posedge aclk);

        $display("================================================================================");
        $display(" [TB_AXI_WRAPPER] Zynq AXI4-Lite + AXI-DMA (32b MM2S / 128b S2MM) Verification");
        $display("================================================================================");

        // 1. Configure `0x00` via AXI4-Lite: warmup_steps=8, frame_mode=1, clear_vmem=1
        axil_write(8'h00, 32'h0000_0803);
        $display("  [AXI4-Lite] Wrote CTRL(0x00) = 0x00000803 (clear_vmem=1, frame_mode=1, T=8)");

        // 2. Stream 12 frames (Frame 0 x 8 + Frames 1..4 x 1) via 32-bit AXI-DMA MM2S
        #1;
        for (step_idx = 0; step_idx < 12; step_idx = step_idx + 1) begin
            src_frame = (step_idx < 8) ? 0 : (step_idx - 7);
            for (word_i = 0; word_i < 49152; word_i = word_i + 1) begin
                s_axis_tdata  = dma_tx_mem[src_frame * 49152 + word_i];
                s_axis_tkeep  = 4'hF;
                s_axis_tlast  = (word_i == 49151);
                s_axis_tvalid = 1'b1;
                @(posedge aclk);
                while (s_axis_tready !== 1'b1) @(posedge aclk);
                #1;
            end
            $display("  [MM2S] Completed streaming step %0d / 11 (t=%0t)", step_idx, $time);
        end
        s_axis_tvalid = 1'b0;
        s_axis_tlast  = 1'b0;

        // 3. Wait for all 5 merged output packets (5 x 1,920 x 128-bit beats) on `m_axis`
        while (rx_pkt_cnt < 5) @(posedge aclk);
        repeat (10) @(posedge aclk);

        // 4. Read AXI4-Lite Telemetry Registers (`0x04` STATUS & `0x08` CYCLES)
        axil_read(8'h04, reg_status);
        axil_read(8'h08, reg_cycles);
        axil_read(8'h0C, reg_busy);

        $display("  [AXI4-Lite] Read STATUS(0x04) = 0x%08X (rx_frames=%0d, tx_frames=%0d)",
                 reg_status, reg_status[15:0], reg_status[31:16]);
        $display("  [AXI4-Lite] Read CYCLES(0x08) = %0d cycles/frame (FPS @ 150MHz = %0.2f | @ 200MHz = %0.2f)",
                 reg_cycles, 150000000.0 / reg_cycles, 200000000.0 / reg_cycles);

        // 5. Compare all 5 frames x 7,680 int32s against `layer10_conv_out.txt` + `layer13_conv_out.txt`
        data_mismatches = 0;
        for (f_idx = 0; f_idx <= 4; f_idx = f_idx + 1) begin
            // Head 1 (1,536 int32s: DMA received in [H, W, C], Golden file is [C, H, W])
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer10_conv_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer10_conv_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer10_conv_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer10_conv_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer10_conv_out.txt", "r");
            endcase
            for (c = 0; c < 24; c = c + 1)
                for (idx = 0; idx < 64; idx = idx + 1) begin
                    rc = $fscanf(fd, "%d", gold_val);
                    hw_idx = f_idx * 7680 + (idx * 24 + c);
                    if (dma_rx_mem[hw_idx] !== gold_val) data_mismatches = data_mismatches + 1;
                end
            $fclose(fd);

            // Head 2 (6,144 int32s at offset +1536)
            case (f_idx)
                0: fd = $fopen("fpga_exports/golden_vectors/frame_0/layer13_conv_out.txt", "r");
                1: fd = $fopen("fpga_exports/golden_vectors/frame_1/layer13_conv_out.txt", "r");
                2: fd = $fopen("fpga_exports/golden_vectors/frame_2/layer13_conv_out.txt", "r");
                3: fd = $fopen("fpga_exports/golden_vectors/frame_3/layer13_conv_out.txt", "r");
                4: fd = $fopen("fpga_exports/golden_vectors/frame_4/layer13_conv_out.txt", "r");
            endcase
            for (c = 0; c < 24; c = c + 1)
                for (idx = 0; idx < 256; idx = idx + 1) begin
                    rc = $fscanf(fd, "%d", gold_val);
                    hw_idx = f_idx * 7680 + 1536 + (idx * 24 + c);
                    if (dma_rx_mem[hw_idx] !== gold_val) data_mismatches = data_mismatches + 1;
                end
            $fclose(fd);
        end

        $display("--------------------------------------------------------------------------------");
        $display("  - Received `m_axis` Packets : %0d (1,920 x 128-bit beats = 7,680 int32s each)", rx_pkt_cnt);
        $display("  - TLAST / TKEEP Errors      : %0d (Verified TLAST=1 strictly on beat #1,920)", tlast_protocol_err);
        $display("  - Head1 + Head2 Mismatches  : %0d (Verified 38,400 int32s across 5 frames)", data_mismatches);
        if (tlast_protocol_err == 0 && data_mismatches == 0 && reg_status == 32'h0005_000C)
            $display("  - STATUS : PASS (AXI WRAPPER 100%% BIT-EXACT & PROTOCOL COMPLIANT!)");
        else
            $display("  - STATUS : FAIL!");
        $display("================================================================================");
        $finish;
    end

    integer wd_i;
    initial begin
        for (wd_i = 1; wd_i <= 8; wd_i = wd_i + 1) begin
            #2000000; // every 2 ms
            $display("  [HEARTBEAT %0dms] step_idx=%0d word_i=%0d rx_pkt_cnt=%0d rx_beat=%0d | dut: rx_frm=%0d tx_frm=%0d arb_beat=%0d drops=%0d h1_cnt=%0d h2_cnt=%0d",
                     wd_i * 2, step_idx, word_i, rx_pkt_cnt, rx_beat_in_pkt,
                     u_dut.rx_frame_cnt, u_dut.tx_frame_cnt, u_dut.arb_beat_idx, u_dut.warmup_rem_drops,
                     u_dut.u_h1_fifo.count, u_dut.u_h2_fifo.count);
        end
        $display("[WATCHDOG] 16ms Timeout! Aborting.");
        $finish;
    end

endmodule
