`timescale 1ns / 1ps
// =============================================================================
// Helper Module: snn_sync_bram_fifo
// Description:
//   Synthesis-clean Synchronous Block RAM FIFO with 1-word FWFT output stage.
//   - Zero reset on `mem` array -> 100% inferred as Xilinx RAMB36E2 Block RAM.
// =============================================================================
module snn_sync_bram_fifo #(
    parameter integer DATA_W = 128,
    parameter integer DEPTH  = 2048
) (
    input  wire              clk,
    input  wire              rst_n,
    input  wire              clear_ptrs,

    input  wire [DATA_W-1:0] wr_data,
    input  wire              wr_en,
    output wire              full_n,

    output reg  [DATA_W-1:0] rd_data,
    output reg               rd_valid,
    input  wire              rd_pop
);
    (* ram_style = "block" *) reg [DATA_W-1:0] mem [0:DEPTH-1];

    reg [15:0] wptr;
    reg [15:0] rptr;
    reg [16:0] count;

    assign full_n = (count < (DEPTH - 4));
    wire push     = wr_en && full_n;
    wire pop_bram = (count > 17'd0) && ((!rd_valid) || rd_pop);

    // Pure synchronous Simple Dual-Port BRAM (NO reset on `mem` or `rd_data`!)
    always @(posedge clk) begin
        if (push) begin
            mem[wptr] <= wr_data;
        end
        if (pop_bram) begin
            rd_data <= mem[rptr];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wptr     <= 16'd0;
            rptr     <= 16'd0;
            count    <= 17'd0;
            rd_valid <= 1'b0;
        end else if (clear_ptrs) begin
            wptr     <= 16'd0;
            rptr     <= 16'd0;
            count    <= 17'd0;
            rd_valid <= 1'b0;
        end else begin
            if (push) begin
                wptr <= (wptr == DEPTH - 1) ? 16'd0 : (wptr + 16'd1);
            end
            if (pop_bram) begin
                rptr <= (rptr == DEPTH - 1) ? 16'd0 : (rptr + 16'd1);
            end
            case ({push, pop_bram})
                2'b10: count <= count + 17'd1;
                2'b01: count <= count - 17'd1;
                default: ;
            endcase

            if (pop_bram) begin
                rd_valid <= 1'b1;
            end else if (rd_pop) begin
                rd_valid <= 1'b0;
            end
        end
    end
endmodule


// =============================================================================
// Top-Level Zynq / Zynq UltraScale+ MPSoC AXI Wrapper:
//   `yolov3_tiny_snn_axi_wrapper`
//
// Interfaces (Standard Xilinx Vivado IP Integrator Auto-Inferred Bus Naming):
//   1. `s_axis_*`: AXI4-Stream Slave (32-bit default or 8-bit) from AXI-DMA MM2S
//      receiving 256x256x3 = 196,608 uint8 image bytes per frame.
//   2. `m_axis_*`: AXI4-Stream Master (128-bit default or 64-bit) to AXI-DMA S2MM
//      arbitrating & merging `head1` (1,536 int32) + `head2` (6,144 int32) =
//      7,680 int32s (1,920 x 128-bit beats) per frame, asserting `m_axis_tlast=1`
//      and `m_axis_tkeep=16'hFFFF` strictly on the 1,920th beat!
//   3. `s_axil_*`: 32-bit AXI4-Lite Slave from Zynq PS (`M_AXI_HPM0_FPD`):
//      - `0x00` CTRL   : Bit 0 = `clear_vmem` (W1P), Bit 1 = `frame_mode`
//                        (0: 1 packet/step; 1: auto-suppress first T-1 warmup steps),
//                        Bit 2 = `clear_stats` (W1P), Bits [15:8] = `warmup_steps` (def 8).
//      - `0x04` STATUS : Bits [15:0] = `rx_frame_cnt`, Bits [31:16] = `tx_frame_cnt`.
//      - `0x08` CYCLES : 32-bit hardware cycle count of most recent completed frame.
//      - `0x0C` BUSY   : 32-bit cumulative active hardware cycles.
// =============================================================================

module yolov3_tiny_snn_axi_wrapper #(
    parameter integer S_AXIS_DATA_W = 32,   // 32 or 8
    parameter integer M_AXIS_DATA_W = 128,  // 128 (1,920 beats/frame) or 64 (3,840 beats/frame)
    parameter integer AXIL_ADDR_W   = 8,
    parameter integer IMG_SIZE      = 256,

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
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK" *)
    (* X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axis:m_axis:s_axil, ASSOCIATED_RESET aresetn" *)
    input  wire                           aclk,

    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST" *)
    (* X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input  wire                           aresetn,

    // -------------------------------------------------------------------------
    // 1. AXI4-Stream Slave `s_axis` (From Zynq AXI-DMA MM2S)
    // -------------------------------------------------------------------------
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TDATA" *)
    input  wire [S_AXIS_DATA_W-1:0]       s_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TKEEP" *)
    input  wire [(S_AXIS_DATA_W/8)-1:0]   s_axis_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TVALID" *)
    input  wire                           s_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TREADY" *)
    output wire                           s_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 s_axis TLAST" *)
    input  wire                           s_axis_tlast,

    // -------------------------------------------------------------------------
    // 2. AXI4-Stream Master `m_axis` (To Zynq AXI-DMA S2MM)
    // -------------------------------------------------------------------------
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TDATA" *)
    output reg  [M_AXIS_DATA_W-1:0]       m_axis_tdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TKEEP" *)
    output reg  [(M_AXIS_DATA_W/8)-1:0]   m_axis_tkeep,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TVALID" *)
    output reg                            m_axis_tvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TREADY" *)
    input  wire                           m_axis_tready,
    (* X_INTERFACE_INFO = "xilinx.com:interface:axis:1.0 m_axis TLAST" *)
    output reg                            m_axis_tlast,

    // -------------------------------------------------------------------------
    // 3. AXI4-Lite Slave `s_axil` (From Zynq PS Control Interconnect)
    // -------------------------------------------------------------------------
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWADDR" *)
    input  wire [AXIL_ADDR_W-1:0]         s_axil_awaddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWPROT" *)
    input  wire [2:0]                     s_axil_awprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWVALID" *)
    input  wire                           s_axil_awvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil AWREADY" *)
    output reg                            s_axil_awready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WDATA" *)
    input  wire [31:0]                    s_axil_wdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WSTRB" *)
    input  wire [3:0]                     s_axil_wstrb,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WVALID" *)
    input  wire                           s_axil_wvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil WREADY" *)
    output reg                            s_axil_wready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BRESP" *)
    output reg  [1:0]                     s_axil_bresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BVALID" *)
    output reg                            s_axil_bvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil BREADY" *)
    input  wire                           s_axil_bready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARADDR" *)
    input  wire [AXIL_ADDR_W-1:0]         s_axil_araddr,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARPROT" *)
    input  wire [2:0]                     s_axil_arprot,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARVALID" *)
    input  wire                           s_axil_arvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil ARREADY" *)
    output reg                            s_axil_arready,

    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RDATA" *)
    output reg  [31:0]                    s_axil_rdata,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RRESP" *)
    output reg  [1:0]                     s_axil_rresp,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RVALID" *)
    output reg                            s_axil_rvalid,
    (* X_INTERFACE_INFO = "xilinx.com:interface:aximm:1.0 s_axil RREADY" *)
    input  wire                           s_axil_rready,

    // Frame-Done Interrupt Pulse (optional connection to Zynq `pl_ps_irq`)
    output reg                            irq_frame_done
);

    localparam integer FRAME_BYTES     = IMG_SIZE * IMG_SIZE * 3; // 196,608 bytes
    localparam integer WORDS_PER_BEAT  = M_AXIS_DATA_W / 32;      // 4 (for 128b) or 2 (for 64b)
    localparam integer H1_SCALARS      = (IMG_SIZE / 32) * (IMG_SIZE / 32) * 24; // 1,536
    localparam integer H2_SCALARS      = (IMG_SIZE / 16) * (IMG_SIZE / 16) * 24; // 6,144
    localparam integer H1_BEATS        = H1_SCALARS / WORDS_PER_BEAT;            // 384
    localparam integer H2_BEATS        = H2_SCALARS / WORDS_PER_BEAT;            // 1,536
    localparam integer TOTAL_OUT_BEATS = H1_BEATS + H2_BEATS;                    // 1,920

    // =========================================================================
    // 1. AXI4-Lite Control & Telemetry Registers (`0x00`, `0x04`, `0x08`, `0x0C`)
    // =========================================================================
    reg        ctrl_clear_vmem_pulse;
    reg        ctrl_clear_stats_pulse;
    reg        ctrl_frame_mode;      // 0: 1 packet/step; 1: drop first (warmup_steps - 1) steps
    reg [7:0]  ctrl_warmup_steps;    // Default 8

    reg [15:0] rx_frame_cnt;
    reg [15:0] tx_frame_cnt;
    reg [31:0] last_frame_cycles;
    reg [31:0] busy_total_cycles;

    // Independent AW & W channel latches supporting simultaneous or staggered AXI4-Lite writes
    reg                   aw_latched;
    reg [AXIL_ADDR_W-1:0] aw_addr_reg;
    reg                   w_latched;
    reg [31:0]            w_data_reg;
    reg [3:0]             w_strb_reg;

    wire axil_wr_commit = (aw_latched || (s_axil_awvalid && s_axil_awready)) &&
                          (w_latched  || (s_axil_wvalid  && s_axil_wready));
    wire [AXIL_ADDR_W-1:0] eff_awaddr = aw_latched ? aw_addr_reg : s_axil_awaddr;
    wire [31:0]            eff_wdata  = w_latched  ? w_data_reg  : s_axil_wdata;
    wire [3:0]             eff_wstrb  = w_latched  ? w_strb_reg  : s_axil_wstrb;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_axil_awready         <= 1'b0;
            s_axil_wready          <= 1'b0;
            s_axil_bvalid          <= 1'b0;
            s_axil_bresp           <= 2'b00;
            aw_latched             <= 1'b0;
            aw_addr_reg            <= {AXIL_ADDR_W{1'b0}};
            w_latched              <= 1'b0;
            w_data_reg             <= 32'd0;
            w_strb_reg             <= 4'd0;

            ctrl_clear_vmem_pulse  <= 1'b0;
            ctrl_clear_stats_pulse <= 1'b0;
            ctrl_frame_mode        <= 1'b0;
            ctrl_warmup_steps      <= 8'd8;
        end else begin
            // Self-clearing single-cycle pulses
            ctrl_clear_vmem_pulse  <= 1'b0;
            ctrl_clear_stats_pulse <= 1'b0;

            // AW handshake
            if (!aw_latched && !s_axil_bvalid) begin
                s_axil_awready <= 1'b1;
                if (s_axil_awvalid && s_axil_awready) begin
                    s_axil_awready <= 1'b0;
                    aw_latched     <= 1'b1;
                    aw_addr_reg    <= s_axil_awaddr;
                end
            end else begin
                s_axil_awready <= 1'b0;
            end

            // W handshake
            if (!w_latched && !s_axil_bvalid) begin
                s_axil_wready <= 1'b1;
                if (s_axil_wvalid && s_axil_wready) begin
                    s_axil_wready <= 1'b0;
                    w_latched     <= 1'b1;
                    w_data_reg    <= s_axil_wdata;
                    w_strb_reg    <= s_axil_wstrb;
                end
            end else begin
                s_axil_wready <= 1'b0;
            end

            // Commit register write & issue BVALID
            if (axil_wr_commit && !s_axil_bvalid) begin
                aw_latched    <= 1'b0;
                w_latched     <= 1'b0;
                s_axil_bvalid <= 1'b1;
                s_axil_bresp  <= 2'b00;

                if (eff_awaddr[5:2] == 4'h0) begin
                    if (eff_wstrb[0]) begin
                        ctrl_clear_vmem_pulse  <= eff_wdata[0];
                        ctrl_frame_mode        <= eff_wdata[1];
                        ctrl_clear_stats_pulse <= eff_wdata[2];
                    end
                    if (eff_wstrb[1] && (eff_wdata[15:8] != 8'd0)) begin
                        ctrl_warmup_steps <= eff_wdata[15:8];
                    end
                end
            end else if (s_axil_bvalid && s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end
        end
    end

    // AXI4-Lite Read Channel (Standard Xilinx 2-Phase AR -> R Handshake)
    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_axil_arready <= 1'b0;
            s_axil_rvalid  <= 1'b0;
            s_axil_rresp   <= 2'b00;
            s_axil_rdata   <= 32'd0;
        end else begin
            if (!s_axil_rvalid) begin
                if (s_axil_arvalid && s_axil_arready) begin
                    s_axil_arready <= 1'b0;
                    s_axil_rvalid  <= 1'b1;
                    s_axil_rresp   <= 2'b00;
                    case (s_axil_araddr[5:2])
                        4'h0: s_axil_rdata <= {16'd0, ctrl_warmup_steps, 6'd0, ctrl_frame_mode, 1'b0};
                        4'h1: s_axil_rdata <= {tx_frame_cnt, rx_frame_cnt};
                        4'h2: s_axil_rdata <= last_frame_cycles;
                        4'h3: s_axil_rdata <= busy_total_cycles;
                        default: s_axil_rdata <= 32'h534E_4E33; // "SNN3" signature
                    endcase
                end else begin
                    s_axil_arready <= 1'b1;
                end
            end else if (s_axil_rvalid && s_axil_rready) begin
                s_axil_rvalid  <= 1'b0;
                s_axil_arready <= 1'b1;
            end
        end
    end

    // =========================================================================
    // 2. `s_axis` Input Unpacker (Zero-Bubble 2-Slot Ping-Pong 32b->8b or Direct 8b)
    // =========================================================================
    wire [7:0] core_pix_u8;
    wire       core_pix_valid;
    wire       core_pix_ready;

    generate
        if (S_AXIS_DATA_W == 8) begin : gen_s_axis_8b
            // 1-stage registered slice for clean input timing
            reg [7:0] r_d0, r_d1;
            reg       w_sel, r_sel;
            reg [1:0] cnt;

            assign s_axis_tready  = (cnt < 2'd2);
            assign core_pix_valid = (cnt > 2'd0);
            assign core_pix_u8    = (r_sel == 1'b0) ? r_d0 : r_d1;

            wire push_8 = s_axis_tvalid && s_axis_tready && s_axis_tkeep[0];
            wire pop_8  = core_pix_valid && core_pix_ready;

            always @(posedge aclk or negedge aresetn) begin
                if (!aresetn) begin
                    r_d0 <= 8'd0; r_d1 <= 8'd0;
                    w_sel <= 1'b0; r_sel <= 1'b0; cnt <= 2'd0;
                end else begin
                    if (push_8) begin
                        if (w_sel == 1'b0) r_d0 <= s_axis_tdata;
                        else               r_d1 <= s_axis_tdata;
                        w_sel <= ~w_sel;
                    end
                    if (pop_8) r_sel <= ~r_sel;
                    case ({push_8, pop_8})
                        2'b10: cnt <= cnt + 2'd1;
                        2'b01: cnt <= cnt - 2'd1;
                        default: ;
                    endcase
                end
            end
        end else begin : gen_s_axis_32b
            reg [31:0] slot_d0, slot_d1;
            reg        w_slot, r_slot;
            reg [1:0]  slot_cnt;
            reg [1:0]  byte_lane;

            assign s_axis_tready  = (slot_cnt < 2'd2);
            wire   push_32        = s_axis_tvalid && s_axis_tready && (|s_axis_tkeep);
            wire [31:0] cur_word  = (r_slot == 1'b0) ? slot_d0 : slot_d1;

            assign core_pix_valid = (slot_cnt > 2'd0);
            assign core_pix_u8    = cur_word[byte_lane * 8 +: 8];

            wire beat_consumed = core_pix_valid && core_pix_ready;
            wire pop_32        = beat_consumed && (byte_lane == 2'd3);

            always @(posedge aclk or negedge aresetn) begin
                if (!aresetn) begin
                    slot_d0   <= 32'd0;
                    slot_d1   <= 32'd0;
                    w_slot    <= 1'b0;
                    r_slot    <= 1'b0;
                    slot_cnt  <= 2'd0;
                    byte_lane <= 2'd0;
                end else begin
                    if (push_32) begin
                        if (w_slot == 1'b0) slot_d0 <= s_axis_tdata;
                        else                slot_d1 <= s_axis_tdata;
                        w_slot <= ~w_slot;
                    end
                    if (beat_consumed) begin
                        if (byte_lane == 2'd3) begin
                            byte_lane <= 2'd0;
                            r_slot    <= ~r_slot;
                        end else begin
                            byte_lane <= byte_lane + 2'd1;
                        end
                    end
                    case ({push_32, pop_32})
                        2'b10: slot_cnt <= slot_cnt + 2'd1;
                        2'b01: slot_cnt <= slot_cnt - 2'd1;
                        default: ;
                    endcase
                end
            end
        end
    endgenerate

    // =========================================================================
    // 3. Instantiate 13-Layer YOLOv3-tiny SNN + CIN Accelerator Core
    // =========================================================================
    wire signed [31:0] core_h1_data;
    wire               core_h1_valid;
    wire               core_h1_ready;

    wire signed [31:0] core_h2_data;
    wire               core_h2_valid;
    wire               core_h2_ready;

    yolov3_tiny_snn_top #(
        .IMG_SIZE  (IMG_SIZE),
        .L1_W_FILE (L1_W_FILE),  .L1_B_FILE (L1_B_FILE),
        .L2_W_FILE (L2_W_FILE),  .L2_B_FILE (L2_B_FILE),
        .L3_W_FILE (L3_W_FILE),  .L3_B_FILE (L3_B_FILE),
        .L4_W_FILE (L4_W_FILE),  .L4_B_FILE (L4_B_FILE),
        .L5_W_FILE (L5_W_FILE),  .L5_B_FILE (L5_B_FILE),
        .L6_W_FILE (L6_W_FILE),  .L6_B_FILE (L6_B_FILE),
        .L7_W_FILE (L7_W_FILE),  .L7_B_FILE (L7_B_FILE),
        .L8_W_FILE (L8_W_FILE),  .L8_B_FILE (L8_B_FILE),
        .L9_W_FILE (L9_W_FILE),  .L9_B_FILE (L9_B_FILE),
        .L10_W_FILE(L10_W_FILE), .L10_B_FILE(L10_B_FILE),
        .L11_W_FILE(L11_W_FILE), .L11_B_FILE(L11_B_FILE),
        .L12_W_FILE(L12_W_FILE), .L12_B_FILE(L12_B_FILE),
        .L13_W_FILE(L13_W_FILE), .L13_B_FILE(L13_B_FILE)
    ) u_snn_core (
        .clk           (aclk),
        .rst_n         (aresetn),
        .clear_vmem    (ctrl_clear_vmem_pulse),
        .s_pixel_u8    (core_pix_u8),
        .s_pixel_valid (core_pix_valid),
        .s_pixel_ready (core_pix_ready),
        .m_h1_data     (core_h1_data),
        .m_h1_valid    (core_h1_valid),
        .m_h1_ready    (core_h1_ready),
        .m_h2_data     (core_h2_data),
        .m_h2_valid    (core_h2_valid),
        .m_h2_ready    (core_h2_ready)
    );

    // =========================================================================
    // 4. Dual-Head 32b->128b Packers + Synchronous BRAM FIFOs + `m_axis` Arbiter
    // =========================================================================
    reg [M_AXIS_DATA_W-1:0] h1_pack_reg;
    reg [2:0]               h1_pack_cnt;
    reg [M_AXIS_DATA_W-1:0] h2_pack_reg;
    reg [2:0]               h2_pack_cnt;

    wire                     h1_fifo_full_n;
    wire [M_AXIS_DATA_W-1:0] h1_fifo_dout;
    wire                     h1_fifo_valid;
    wire                     h1_fifo_pop;

    wire                     h2_fifo_full_n;
    wire [M_AXIS_DATA_W-1:0] h2_fifo_dout;
    wire                     h2_fifo_valid;
    wire                     h2_fifo_pop;

    assign core_h1_ready = h1_fifo_full_n;
    assign core_h2_ready = h2_fifo_full_n;

    wire h1_in_fire  = core_h1_valid && core_h1_ready;
    wire h2_in_fire  = core_h2_valid && core_h2_ready;
    wire h1_fifo_wr  = h1_in_fire && (h1_pack_cnt == WORDS_PER_BEAT - 1);
    wire h2_fifo_wr  = h2_in_fire && (h2_pack_cnt == WORDS_PER_BEAT - 1);

    reg [M_AXIS_DATA_W-1:0] h1_wr_word_comb;
    reg [M_AXIS_DATA_W-1:0] h2_wr_word_comb;

    always @(*) begin
        h1_wr_word_comb = h1_pack_reg;
        h1_wr_word_comb[(WORDS_PER_BEAT - 1) * 32 +: 32] = core_h1_data;
        h2_wr_word_comb = h2_pack_reg;
        h2_wr_word_comb[(WORDS_PER_BEAT - 1) * 32 +: 32] = core_h2_data;
    end

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            h1_pack_reg <= {M_AXIS_DATA_W{1'b0}};
            h1_pack_cnt <= 3'd0;
            h2_pack_reg <= {M_AXIS_DATA_W{1'b0}};
            h2_pack_cnt <= 3'd0;
        end else begin
            if (h1_in_fire) begin
                h1_pack_reg[h1_pack_cnt * 32 +: 32] <= core_h1_data;
                h1_pack_cnt <= (h1_pack_cnt == WORDS_PER_BEAT - 1) ? 3'd0 : (h1_pack_cnt + 3'd1);
            end
            if (h2_in_fire) begin
                h2_pack_reg[h2_pack_cnt * 32 +: 32] <= core_h2_data;
                h2_pack_cnt <= (h2_pack_cnt == WORDS_PER_BEAT - 1) ? 3'd0 : (h2_pack_cnt + 3'd1);
            end
        end
    end

    snn_sync_bram_fifo #(
        .DATA_W (M_AXIS_DATA_W),
        .DEPTH  (2048)
    ) u_h1_fifo (
        .clk        (aclk),
        .rst_n      (aresetn),
        .clear_ptrs (1'b0),
        .wr_data    (h1_wr_word_comb),
        .wr_en      (h1_fifo_wr),
        .full_n     (h1_fifo_full_n),
        .rd_data    (h1_fifo_dout),
        .rd_valid   (h1_fifo_valid),
        .rd_pop     (h1_fifo_pop)
    );

    snn_sync_bram_fifo #(
        .DATA_W (M_AXIS_DATA_W),
        .DEPTH  (4096)
    ) u_h2_fifo (
        .clk        (aclk),
        .rst_n      (aresetn),
        .clear_ptrs (1'b0),
        .wr_data    (h2_wr_word_comb),
        .wr_en      (h2_fifo_wr),
        .full_n     (h2_fifo_full_n),
        .rd_data    (h2_fifo_dout),
        .rd_valid   (h2_fifo_valid),
        .rd_pop     (h2_fifo_pop)
    );

    // Frame-Deterministic Arbiter: emits 384 beats of `head1` then 1,536 beats of `head2`,
    // asserting `m_axis_tlast = 1'b1` strictly on beat 1,919 (the 1,920th beat)!
    reg [12:0] arb_beat_idx;
    reg [7:0]  warmup_rem_drops;

    wire                     sel_h2      = (arb_beat_idx >= H1_BEATS);
    wire                     src_valid   = sel_h2 ? h2_fifo_valid : h1_fifo_valid;
    wire [M_AXIS_DATA_W-1:0] src_dout    = sel_h2 ? h2_fifo_dout  : h1_fifo_dout;
    wire                     drop_mode   = (warmup_rem_drops > 8'd0);
    wire                     out_can_adv = (~m_axis_tvalid) | m_axis_tready;
    wire                     arb_step    = src_valid && (drop_mode || out_can_adv);

    assign h1_fifo_pop = (!sel_h2) && arb_step;
    assign h2_fifo_pop = sel_h2    && arb_step;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            arb_beat_idx     <= 13'd0;
            warmup_rem_drops <= 8'd0;
            m_axis_tdata     <= {M_AXIS_DATA_W{1'b0}};
            m_axis_tkeep     <= {(M_AXIS_DATA_W/8){1'b0}};
            m_axis_tvalid    <= 1'b0;
            m_axis_tlast     <= 1'b0;
        end else begin
            if (ctrl_clear_vmem_pulse) begin
                if (ctrl_frame_mode && (ctrl_warmup_steps > 8'd1))
                    warmup_rem_drops <= ctrl_warmup_steps - 8'd1;
                else
                    warmup_rem_drops <= 8'd0;
            end

            if (m_axis_tvalid && m_axis_tready) begin
                m_axis_tvalid <= 1'b0;
                m_axis_tlast  <= 1'b0;
            end

            if (arb_step) begin
                if (drop_mode) begin
                    // Discard intermediate Frame-0 warmup step internally
                    if (arb_beat_idx == TOTAL_OUT_BEATS - 1) begin
                        arb_beat_idx     <= 13'd0;
                        warmup_rem_drops <= warmup_rem_drops - 8'd1;
                    end else begin
                        arb_beat_idx <= arb_beat_idx + 13'd1;
                    end
                end else begin
                    m_axis_tdata  <= src_dout;
                    m_axis_tkeep  <= {(M_AXIS_DATA_W/8){1'b1}}; // 16'hFFFF for 128-bit
                    m_axis_tvalid <= 1'b1;
                    m_axis_tlast  <= (arb_beat_idx == TOTAL_OUT_BEATS - 1);

                    if (arb_beat_idx == TOTAL_OUT_BEATS - 1)
                        arb_beat_idx <= 13'd0;
                    else
                        arb_beat_idx <= arb_beat_idx + 13'd1;
                end
            end
        end
    end

    // =========================================================================
    // 5. Hardware Frame Counters (`0x04`) & Real-Time Cycle Counter (`0x08`)
    // =========================================================================
    reg [17:0] rx_byte_cnt;
    reg [15:0] steps_in_flight;
    reg [31:0] cur_frame_timer;

    wire pix_ingested    = core_pix_valid && core_pix_ready;
    wire step_started    = pix_ingested && (rx_byte_cnt == 18'd0);
    wire step_rx_done    = pix_ingested && (rx_byte_cnt == FRAME_BYTES - 1);
    wire step_dropped    = arb_step && drop_mode && (arb_beat_idx == TOTAL_OUT_BEATS - 1);
    wire pkt_tx_done     = m_axis_tvalid && m_axis_tready && m_axis_tlast;
    wire step_completed  = step_dropped || pkt_tx_done;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            rx_byte_cnt       <= 18'd0;
            steps_in_flight   <= 16'd0;
            cur_frame_timer   <= 32'd0;
            rx_frame_cnt      <= 16'd0;
            tx_frame_cnt      <= 16'd0;
            last_frame_cycles <= 32'd0;
            busy_total_cycles <= 32'd0;
            irq_frame_done    <= 1'b0;
        end else if (ctrl_clear_stats_pulse) begin
            rx_frame_cnt      <= 16'd0;
            tx_frame_cnt      <= 16'd0;
            last_frame_cycles <= 32'd0;
            busy_total_cycles <= 32'd0;
            cur_frame_timer   <= 32'd0;
            irq_frame_done    <= 1'b0;
        end else begin
            irq_frame_done <= pkt_tx_done;

            if (pix_ingested) begin
                if (rx_byte_cnt == FRAME_BYTES - 1) begin
                    rx_byte_cnt  <= 18'd0;
                    rx_frame_cnt <= rx_frame_cnt + 16'd1;
                end else begin
                    rx_byte_cnt <= rx_byte_cnt + 18'd1;
                end
            end

            case ({step_started, step_completed})
                2'b10: steps_in_flight <= steps_in_flight + 16'd1;
                2'b01: steps_in_flight <= steps_in_flight - 16'd1;
                default: ;
            endcase

            if (pkt_tx_done) begin
                tx_frame_cnt      <= tx_frame_cnt + 16'd1;
                last_frame_cycles <= cur_frame_timer + 32'd1;
                cur_frame_timer   <= 32'd0;
            end else if ((steps_in_flight > 16'd0) || step_started) begin
                cur_frame_timer <= cur_frame_timer + 32'd1;
            end

            if ((steps_in_flight > 16'd0) || step_started) begin
                busy_total_cycles <= busy_total_cycles + 32'd1;
            end
        end
    end

endmodule
