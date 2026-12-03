`timescale 1ns / 1ps
// =============================================================================
// Module: axis_fork_2way
// Description:
//   Deadlock-free 1-to-2 AXI-Stream broadcast splitter ensuring each beat is
//   delivered once and only once to both downstream branches.
// =============================================================================
module axis_fork_2way #(
    parameter integer DATA_W = 4
) (
    input  wire              clk,
    input  wire              rst_n,

    input  wire [DATA_W-1:0] s_data,
    input  wire              s_valid,
    output wire              s_ready,

    output wire [DATA_W-1:0] m0_data,
    output wire              m0_valid,
    input  wire              m0_ready,

    output wire [DATA_W-1:0] m1_data,
    output wire              m1_valid,
    input  wire              m1_ready
);
    reg sent_0, sent_1;

    assign m0_data  = s_data;
    assign m1_data  = s_data;
    assign m0_valid = s_valid && (!sent_0);
    assign m1_valid = s_valid && (!sent_1);

    wire done_0 = sent_0 || m0_ready;
    wire done_1 = sent_1 || m1_ready;
    assign s_ready = done_0 && done_1;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            sent_0 <= 1'b0;
            sent_1 <= 1'b0;
        end else if (s_valid && s_ready) begin
            sent_0 <= 1'b0;
            sent_1 <= 1'b0;
        end else if (s_valid) begin
            if (m0_ready) sent_0 <= 1'b1;
            if (m1_ready) sent_1 <= 1'b1;
        end
    end
endmodule


// =============================================================================
// Module: axis_vec8_to_vec4
// Description:
//   Zero-bubble 8-bit to 4-bit spike vector gearbox bridging Pool1 (`P_OUT=8`)
//   to Layer 2 (`P_IN=4`): emits `[3:0]` (channels 0..3) then `[7:4]` (4..7).
// =============================================================================
module axis_vec8_to_vec4 (
    input  wire       clk,
    input  wire       rst_n,

    input  wire [7:0] s_data,
    input  wire       s_valid,
    output wire       s_ready,

    output wire [3:0] m_data,
    output wire       m_valid,
    input  wire       m_ready
);
    reg [3:0] upper_half;
    reg       has_upper;

    assign m_valid = has_upper ? 1'b1       : s_valid;
    assign m_data  = has_upper ? upper_half : s_data[3:0];
    assign s_ready = (!has_upper) && m_ready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            upper_half <= 4'd0;
            has_upper  <= 1'b0;
        end else if (has_upper) begin
            if (m_ready) begin
                has_upper <= 1'b0;
            end
        end else if (s_valid && m_ready) begin
            upper_half <= s_data[7:4];
            has_upper  <= 1'b1;
        end
    end
endmodule


// =============================================================================
// Module: yolov3_tiny_snn_top
// Description:
//   Full 13-Layer Cycle-Balanced & Frame-Level Pipelined YOLOv3-tiny SNN
//   Hardware Accelerator Top-Level Module:
//     - 2D (P_IN x P_OUT) Parallel PE Arrays across all 13 layers ensuring
//       `Cycles_l <= 200,000` for every single layer (`max = 196,608` MAC cycles,
//       steady-state Frame Initiation Interval = `197,376` cycles -> 760 FPS @
//       150 MHz, 1,013 FPS @ 200 MHz).
//     - Strict Zero-DSP hidden spiking convolutions (`IS_FIRST_LAYER = 0`).
//     - Seamless Frame-Level Overlapping Execution across independent per-layer
//       wide `v_mem_ram` memories without waiting for downstream layers.
// =============================================================================
module yolov3_tiny_snn_top #(
    parameter integer IMG_SIZE = 256,
    parameter integer C1       = 8,
    parameter integer C2       = 16,
    parameter integer C3       = 24,
    parameter integer C4       = 48,
    parameter integer C5       = 116,
    parameter integer C6       = 112,
    parameter integer C7       = 364,
    parameter integer C8       = 128,
    parameter integer C_H1     = 32,
    parameter integer C_ROUTE  = 44,
    parameter integer C_H2     = 64,
    parameter integer OUT_HEAD = 24,

    // Per-Layer Pipeline Cycle-Balanced 2D Parallelism `(P_IN, P_OUT)`
    parameter integer L1_P_IN  = 1, parameter integer L1_P_OUT  = 8,
    parameter integer L2_P_IN  = 4, parameter integer L2_P_OUT  = 4,
    parameter integer L3_P_IN  = 4, parameter integer L3_P_OUT  = 4,
    parameter integer L4_P_IN  = 4, parameter integer L4_P_OUT  = 4,
    parameter integer L5_P_IN  = 4, parameter integer L5_P_OUT  = 4,
    parameter integer L6_P_IN  = 4, parameter integer L6_P_OUT  = 4,
    parameter integer L7_P_IN  = 4, parameter integer L7_P_OUT  = 4,
    parameter integer L8_P_IN  = 4, parameter integer L8_P_OUT  = 4,
    parameter integer L9_P_IN  = 4, parameter integer L9_P_OUT  = 4,
    parameter integer L10_P_IN = 4, parameter integer L10_P_OUT = 4,
    parameter integer L11_P_IN = 4, parameter integer L11_P_OUT = 4,
    parameter integer L12_P_IN = 4, parameter integer L12_P_OUT = 4,
    parameter integer L13_P_IN = 4, parameter integer L13_P_OUT = 4,

    parameter signed [31:0] VTH_1  = 32'sd9737,
    parameter signed [31:0] VTH_2  = 32'sd114,
    parameter signed [31:0] VTH_3  = 32'sd115,
    parameter signed [31:0] VTH_4  = 32'sd246,
    parameter signed [31:0] VTH_5  = 32'sd175,
    parameter signed [31:0] VTH_6  = 32'sd216,
    parameter signed [31:0] VTH_7  = 32'sd309,
    parameter signed [31:0] VTH_8  = 32'sd166,
    parameter signed [31:0] VTH_9  = 32'sd385,
    parameter signed [31:0] VTH_11 = 32'sd275,
    parameter signed [31:0] VTH_12 = 32'sd243,

    parameter L1_W_FILE  = "fpga_exports/layer1_w_2d_pe.mem",
    parameter L1_B_FILE  = "fpga_exports/layer1_b_2d_pe.mem",
    parameter L2_W_FILE  = "fpga_exports/layer2_w_2d_pe.mem",
    parameter L2_B_FILE  = "fpga_exports/layer2_b_2d_pe.mem",
    parameter L3_W_FILE  = "fpga_exports/layer3_w_2d_pe.mem",
    parameter L3_B_FILE  = "fpga_exports/layer3_b_2d_pe.mem",
    parameter L4_W_FILE  = "fpga_exports/layer4_w_2d_pe.mem",
    parameter L4_B_FILE  = "fpga_exports/layer4_b_2d_pe.mem",
    parameter L5_W_FILE  = "fpga_exports/layer5_w_2d_pe.mem",
    parameter L5_B_FILE  = "fpga_exports/layer5_b_2d_pe.mem",
    parameter L6_W_FILE  = "fpga_exports/layer6_w_2d_pe.mem",
    parameter L6_B_FILE  = "fpga_exports/layer6_b_2d_pe.mem",
    parameter L7_W_FILE  = "fpga_exports/layer7_w_2d_pe.mem",
    parameter L7_B_FILE  = "fpga_exports/layer7_b_2d_pe.mem",
    parameter L8_W_FILE  = "fpga_exports/layer8_w_2d_pe.mem",
    parameter L8_B_FILE  = "fpga_exports/layer8_b_2d_pe.mem",
    parameter L9_W_FILE  = "fpga_exports/layer9_w_2d_pe.mem",
    parameter L9_B_FILE  = "fpga_exports/layer9_b_2d_pe.mem",
    parameter L10_W_FILE = "fpga_exports/layer10_w_2d_pe.mem",
    parameter L10_B_FILE = "fpga_exports/layer10_b_2d_pe.mem",
    parameter L11_W_FILE = "fpga_exports/layer11_w_2d_pe.mem",
    parameter L11_B_FILE = "fpga_exports/layer11_b_2d_pe.mem",
    parameter L12_W_FILE = "fpga_exports/layer12_w_2d_pe.mem",
    parameter L12_B_FILE = "fpga_exports/layer12_b_2d_pe.mem",
    parameter L13_W_FILE = "fpga_exports/layer13_w_2d_pe.mem",
    parameter L13_B_FILE = "fpga_exports/layer13_b_2d_pe.mem"
) (
    input  wire               clk,
    input  wire               rst_n,
    input  wire               clear_vmem,   // Pulsed ONCE prior to Frame 0

    // Input 8-bit [0..255] image stream [y=0..255, x=0..255, c=0..2]
    input  wire [7:0]         s_pixel_u8,
    input  wire               s_pixel_valid,
    output wire               s_pixel_ready,

    // Detection Head 1 Output (8x8x24 32-bit signed integers)
    output wire signed [31:0] m_h1_data,
    output wire               m_h1_valid,
    input  wire               m_h1_ready,

    // Detection Head 2 Output (16x16x24 32-bit signed integers)
    output wire signed [31:0] m_h2_data,
    output wire               m_h2_valid,
    input  wire               m_h2_ready
);

    // Vectorized inter-stage spike streams
    wire [L1_P_OUT-1:0] l1_spk;
    wire                l1_vld, l1_rdy;
    wire [L1_P_OUT-1:0] p1_spk8;
    wire                p1_vld8, p1_rdy8;
    wire [3:0]          p1_spk;
    wire                p1_vld, p1_rdy;

    wire [3:0] l2_spk; wire l2_vld, l2_rdy;
    wire [3:0] p2_spk; wire p2_vld, p2_rdy;

    wire [3:0] l3_spk; wire l3_vld, l3_rdy;
    wire [3:0] p3_spk; wire p3_vld, p3_rdy;

    wire [3:0] l4_spk; wire l4_vld, l4_rdy;
    wire [3:0] p4_spk; wire p4_vld, p4_rdy;

    wire [3:0] l5_spk;         wire l5_vld,         l5_rdy;
    wire [3:0] l5_to_p5_spk;   wire l5_to_p5_vld,   l5_to_p5_rdy;
    wire [3:0] l5_to_skip_spk; wire l5_to_skip_vld, l5_to_skip_rdy;
    wire [3:0] p5_spk;         wire p5_vld,         p5_rdy;

    wire [3:0] l6_spk; wire l6_vld, l6_rdy;
    wire [3:0] p6_spk; wire p6_vld, p6_rdy;

    wire [3:0] l7_spk; wire l7_vld, l7_rdy;
    wire [3:0] l8_spk; wire l8_vld, l8_rdy;

    wire [3:0] l8_to_l9_spk;  wire l8_to_l9_vld,  l8_to_l9_rdy;
    wire [3:0] l8_to_l11_spk; wire l8_to_l11_vld, l8_to_l11_rdy;

    wire [3:0] l9_spk;  wire l9_vld,  l9_rdy;
    wire [3:0] l11_spk; wire l11_vld, l11_rdy;
    wire [3:0] cat_spk; wire cat_vld, cat_rdy;
    wire [3:0] l12_spk; wire l12_vld, l12_rdy;

    // -------------------------------------------------------------------------
    // Layer 1 (256x256, 3->8, P_IN=1, P_OUT=8 -> 196,608 MAC cycles) -> Pool1 -> 8to4
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER  (1),
        .KERNEL_SIZE     (3),
        .IMG_W           (IMG_SIZE),
        .IMG_H           (IMG_SIZE),
        .IN_CH           (3),
        .OUT_CH          (C1),
        .P_IN            (L1_P_IN),
        .P_OUT           (L1_P_OUT),
        .USE_URAM        (1),
        .V_TH_INT        (VTH_1),
        .WEIGHT_MEM_FILE (L1_W_FILE),
        .BIAS_MEM_FILE   (L1_B_FILE)
    ) u_layer1 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(s_pixel_u8), .s_valid(s_pixel_valid), .s_ready(s_pixel_ready),
        .m_spike(l1_spk),    .m_valid(l1_vld),        .m_ready(l1_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE), .IMG_H(IMG_SIZE), .CHANNELS(C1), .STRIDE(2), .VEC_W(L1_P_OUT)
    ) u_pool1 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l1_spk),  .s_valid(l1_vld),  .s_ready(l1_rdy),
        .m_spike(p1_spk8), .m_valid(p1_vld8), .m_ready(p1_rdy8)
    );

    axis_vec8_to_vec4 u_gearbox_p1 (
        .clk(clk), .rst_n(rst_n),
        .s_data(p1_spk8), .s_valid(p1_vld8), .s_ready(p1_rdy8),
        .m_data(p1_spk),  .m_valid(p1_vld),  .m_ready(p1_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 2 (128x128, 8->16, P_IN=4, P_OUT=4 -> 131,072 MAC cycles) -> Pool2
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/2), .IMG_H(IMG_SIZE/2), .IN_CH(C1), .OUT_CH(C2),
        .P_IN(L2_P_IN), .P_OUT(L2_P_OUT), .USE_URAM(1), .V_TH_INT(VTH_2),
        .WEIGHT_MEM_FILE(L2_W_FILE), .BIAS_MEM_FILE(L2_B_FILE)
    ) u_layer2 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p1_spk),  .s_valid(p1_vld), .s_ready(p1_rdy),
        .m_spike(l2_spk), .m_valid(l2_vld), .m_ready(l2_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE/2), .IMG_H(IMG_SIZE/2), .CHANNELS(C2), .STRIDE(2), .VEC_W(4)
    ) u_pool2 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l2_spk), .s_valid(l2_vld), .s_ready(l2_rdy),
        .m_spike(p2_spk), .m_valid(p2_vld), .m_ready(p2_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 3 (64x64, 16->24, P_IN=4, P_OUT=4 -> 98,304 MAC cycles) -> Pool3
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/4), .IMG_H(IMG_SIZE/4), .IN_CH(C2), .OUT_CH(C3),
        .P_IN(L3_P_IN), .P_OUT(L3_P_OUT), .V_TH_INT(VTH_3),
        .WEIGHT_MEM_FILE(L3_W_FILE), .BIAS_MEM_FILE(L3_B_FILE)
    ) u_layer3 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p2_spk),  .s_valid(p2_vld), .s_ready(p2_rdy),
        .m_spike(l3_spk), .m_valid(l3_vld), .m_ready(l3_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE/4), .IMG_H(IMG_SIZE/4), .CHANNELS(C3), .STRIDE(2), .VEC_W(4)
    ) u_pool3 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l3_spk), .s_valid(l3_vld), .s_ready(l3_rdy),
        .m_spike(p3_spk), .m_valid(p3_vld), .m_ready(p3_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 4 (32x32, 24->48, P_IN=4, P_OUT=4 -> 73,728 MAC cycles) -> Pool4
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/8), .IMG_H(IMG_SIZE/8), .IN_CH(C3), .OUT_CH(C4),
        .P_IN(L4_P_IN), .P_OUT(L4_P_OUT), .V_TH_INT(VTH_4),
        .WEIGHT_MEM_FILE(L4_W_FILE), .BIAS_MEM_FILE(L4_B_FILE)
    ) u_layer4 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p3_spk),  .s_valid(p3_vld), .s_ready(p3_rdy),
        .m_spike(l4_spk), .m_valid(l4_vld), .m_ready(l4_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE/8), .IMG_H(IMG_SIZE/8), .CHANNELS(C4), .STRIDE(2), .VEC_W(4)
    ) u_pool4 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l4_spk), .s_valid(l4_vld), .s_ready(l4_rdy),
        .m_spike(p4_spk), .m_valid(p4_vld), .m_ready(p4_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 5 (16x16, 48->116, P_IN=4, P_OUT=4 -> 89,088 MAC cycles) -> Fork
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/16), .IMG_H(IMG_SIZE/16), .IN_CH(C4), .OUT_CH(C5),
        .P_IN(L5_P_IN), .P_OUT(L5_P_OUT), .V_TH_INT(VTH_5),
        .WEIGHT_MEM_FILE(L5_W_FILE), .BIAS_MEM_FILE(L5_B_FILE)
    ) u_layer5 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p4_spk),  .s_valid(p4_vld), .s_ready(p4_rdy),
        .m_spike(l5_spk), .m_valid(l5_vld), .m_ready(l5_rdy)
    );

    axis_fork_2way #(.DATA_W(4)) u_fork_l5 (
        .clk(clk), .rst_n(rst_n),
        .s_data(l5_spk),          .s_valid(l5_vld),          .s_ready(l5_rdy),
        .m0_data(l5_to_p5_spk),   .m0_valid(l5_to_p5_vld),   .m0_ready(l5_to_p5_rdy),
        .m1_data(l5_to_skip_spk), .m1_valid(l5_to_skip_vld), .m1_ready(l5_to_skip_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE/16), .IMG_H(IMG_SIZE/16), .CHANNELS(C5), .STRIDE(2), .VEC_W(4)
    ) u_pool5 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l5_to_p5_spk), .s_valid(l5_to_p5_vld), .s_ready(l5_to_p5_rdy),
        .m_spike(p5_spk),       .m_valid(p5_vld),       .m_ready(p5_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 6 (8x8, 116->112, P_IN=4, P_OUT=4 -> 51,968 MAC cycles) -> Pool6_s1
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C5), .OUT_CH(C6),
        .P_IN(L6_P_IN), .P_OUT(L6_P_OUT), .V_TH_INT(VTH_6),
        .WEIGHT_MEM_FILE(L6_W_FILE), .BIAS_MEM_FILE(L6_B_FILE)
    ) u_layer6 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p5_spk),  .s_valid(p5_vld), .s_ready(p5_rdy),
        .m_spike(l6_spk), .m_valid(l6_vld), .m_ready(l6_rdy)
    );

    spike_maxpool_2x2 #(
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .CHANNELS(C6), .STRIDE(1), .VEC_W(4)
    ) u_pool6_s1 (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l6_spk), .s_valid(l6_vld), .s_ready(l6_rdy),
        .m_spike(p6_spk), .m_valid(p6_vld), .m_ready(p6_rdy)
    );

    // -------------------------------------------------------------------------
    // Layer 7 (8x8, 112->364, 3x3 -> 163,072) -> Layer 8 (8x8, 364->128, 1x1 -> 186,368)
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C6), .OUT_CH(C7),
        .P_IN(L7_P_IN), .P_OUT(L7_P_OUT), .V_TH_INT(VTH_7),
        .WEIGHT_MEM_FILE(L7_W_FILE), .BIAS_MEM_FILE(L7_B_FILE)
    ) u_layer7 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(p6_spk),  .s_valid(p6_vld), .s_ready(p6_rdy),
        .m_spike(l7_spk), .m_valid(l7_vld), .m_ready(l7_rdy)
    );

    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(1),
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C7), .OUT_CH(C8),
        .P_IN(L8_P_IN), .P_OUT(L8_P_OUT), .V_TH_INT(VTH_8),
        .WEIGHT_MEM_FILE(L8_W_FILE), .BIAS_MEM_FILE(L8_B_FILE)
    ) u_layer8 (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(l7_spk),  .s_valid(l7_vld), .s_ready(l7_rdy),
        .m_spike(l8_spk), .m_valid(l8_vld), .m_ready(l8_rdy)
    );

    axis_fork_2way #(.DATA_W(4)) u_fork_l8 (
        .clk(clk), .rst_n(rst_n),
        .s_data(l8_spk),         .s_valid(l8_vld),         .s_ready(l8_rdy),
        .m0_data(l8_to_l9_spk),  .m0_valid(l8_to_l9_vld),  .m0_ready(l8_to_l9_rdy),
        .m1_data(l8_to_l11_spk), .m1_valid(l8_to_l11_vld), .m1_ready(l8_to_l11_rdy)
    );

    // -------------------------------------------------------------------------
    // Head 1 (8x8): Layer 9 (`h1_conv`, 3x3 -> 16,384) -> Layer 10 (`h1_out` -> 3,072)
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C8), .OUT_CH(C_H1),
        .P_IN(L9_P_IN), .P_OUT(L9_P_OUT), .V_TH_INT(VTH_9),
        .WEIGHT_MEM_FILE(L9_W_FILE), .BIAS_MEM_FILE(L9_B_FILE)
    ) u_layer9_h1_conv (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(l8_to_l9_spk), .s_valid(l8_to_l9_vld), .s_ready(l8_to_l9_rdy),
        .m_spike(l9_spk),      .m_valid(l9_vld),       .m_ready(l9_rdy)
    );

    yolo_head_1x1 #(
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C_H1), .OUT_CH(OUT_HEAD),
        .P_IN(L10_P_IN), .P_OUT(L10_P_OUT),
        .WEIGHT_MEM_FILE(L10_W_FILE), .BIAS_MEM_FILE(L10_B_FILE)
    ) u_layer10_h1_out (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l9_spk),       .s_valid(l9_vld),     .s_ready(l9_rdy),
        .m_conv_out(m_h1_data), .m_valid(m_h1_valid), .m_ready(m_h1_ready)
    );

    // -------------------------------------------------------------------------
    // Head 2 Route (8x8 -> 16x16): Layer 11 (`route_conv` -> 22,528) ->
    // Upsample2x + Concat(Layer5) -> Layer 12 (`h2_conv` -> 163,840) -> Layer 13 (24,576)
    // -------------------------------------------------------------------------
    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(1),
        .IMG_W(IMG_SIZE/32), .IMG_H(IMG_SIZE/32), .IN_CH(C8), .OUT_CH(C_ROUTE),
        .P_IN(L11_P_IN), .P_OUT(L11_P_OUT), .V_TH_INT(VTH_11),
        .WEIGHT_MEM_FILE(L11_W_FILE), .BIAS_MEM_FILE(L11_B_FILE)
    ) u_layer11_route_conv (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(l8_to_l11_spk), .s_valid(l8_to_l11_vld), .s_ready(l8_to_l11_rdy),
        .m_spike(l11_spk),      .m_valid(l11_vld),       .m_ready(l11_rdy)
    );

    upsample_concat #(
        .DEEP_W(IMG_SIZE/32), .DEEP_H(IMG_SIZE/32), .DEEP_CH(C_ROUTE), .SKIP_CH(C5), .VEC_W(4)
    ) u_upsample_concat (
        .clk(clk), .rst_n(rst_n),
        .s_deep_spike(l11_spk),        .s_deep_valid(l11_vld),        .s_deep_ready(l11_rdy),
        .s_skip_spike(l5_to_skip_spk), .s_skip_valid(l5_to_skip_vld), .s_skip_ready(l5_to_skip_rdy),
        .m_spike(cat_spk),             .m_valid(cat_vld),             .m_ready(cat_rdy)
    );

    snn_cin_conv #(
        .IS_FIRST_LAYER(0), .KERNEL_SIZE(3),
        .IMG_W(IMG_SIZE/16), .IMG_H(IMG_SIZE/16), .IN_CH(C_ROUTE + C5), .OUT_CH(C_H2),
        .P_IN(L12_P_IN), .P_OUT(L12_P_OUT), .V_TH_INT(VTH_12),
        .WEIGHT_MEM_FILE(L12_W_FILE), .BIAS_MEM_FILE(L12_B_FILE)
    ) u_layer12_h2_conv (
        .clk(clk), .rst_n(rst_n), .clear_vmem(clear_vmem),
        .s_data(cat_spk),  .s_valid(cat_vld), .s_ready(cat_rdy),
        .m_spike(l12_spk), .m_valid(l12_vld), .m_ready(l12_rdy)
    );

    yolo_head_1x1 #(
        .IMG_W(IMG_SIZE/16), .IMG_H(IMG_SIZE/16), .IN_CH(C_H2), .OUT_CH(OUT_HEAD),
        .P_IN(L13_P_IN), .P_OUT(L13_P_OUT),
        .WEIGHT_MEM_FILE(L13_W_FILE), .BIAS_MEM_FILE(L13_B_FILE)
    ) u_layer13_h2_out (
        .clk(clk), .rst_n(rst_n),
        .s_spike(l12_spk),      .s_valid(l12_vld),    .s_ready(l12_rdy),
        .m_conv_out(m_h2_data), .m_valid(m_h2_valid), .m_ready(m_h2_ready)
    );

endmodule
