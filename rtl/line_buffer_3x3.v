`timescale 1ns / 1ps
// =============================================================================
// Module: line_buffer_3x3
// Description:
//   Parameterized 4-Line Buffer sliding window generator with automatic border
//   zero-padding (padding = 1) and ZERO-GAP Cross-Frame Overlapping Pipelining.
//   - Synthesis-hardened: `line_buf_0..3` use synchronous Simple Dual-Port
//     Block RAM (`ram_style = "block"`) with zero reset logic; `col_d1`/`col_d2`
//     use reset-free synchronous Distributed LUTRAM (`ram_style = "distributed"`).
// =============================================================================

module line_buffer_3x3 #(
    parameter integer DATA_W = 4,
    parameter integer IMG_W  = 256,
    parameter integer IMG_H  = 256,
    parameter integer IN_CH  = 3
) (
    input  wire                  clk,
    input  wire                  rst_n,

    // Upstream pixel/spike vector stream [y, x, ic_step]
    input  wire [DATA_W-1:0]     s_data,
    input  wire                  s_valid,
    output wire                  s_ready,

    // Downstream 3x3 window stream [y, x, ic_step]
    output reg  [9*DATA_W-1:0]   m_win_data,
    output reg                   m_valid,
    input  wire                  m_ready
);

    localparam integer ROW_DEPTH = IMG_W * IN_CH;

    // 4 Rotating Simple Dual-Port Line Buffers (NO reset on RAM arrays -> 100% BRAM)
    (* ram_style = "block" *) reg [DATA_W-1:0] line_buf_0 [0:ROW_DEPTH-1];
    (* ram_style = "block" *) reg [DATA_W-1:0] line_buf_1 [0:ROW_DEPTH-1];
    (* ram_style = "block" *) reg [DATA_W-1:0] line_buf_2 [0:ROW_DEPTH-1];
    (* ram_style = "block" *) reg [DATA_W-1:0] line_buf_3 [0:ROW_DEPTH-1];

    // Per-channel-step 2-column horizontal shift delay lines (NO reset -> Distributed LUTRAM)
    (* ram_style = "distributed" *) reg [3*DATA_W-1:0] col_d1 [0:IN_CH-1];
    (* ram_style = "distributed" *) reg [3*DATA_W-1:0] col_d2 [0:IN_CH-1];

    // Monotonic cross-frame write & read row counters (zero inter-frame bubble)
    reg [31:0] abs_wr_row;
    reg [31:0] wr_addr;

    reg [31:0] abs_rd_row;
    reg [15:0] rd_row;         // Intra-frame row 0 .. IMG_H - 1
    reg [15:0] fetch_x;        // 0 .. IMG_W (IMG_W is right-padding flush column)
    reg [15:0] fetch_c;        // 0 .. IN_CH - 1

    // Stage 1 pipeline registers (aligned with 1-cycle synchronous BRAM read)
    reg                s1_valid;
    reg [1:0]          s1_bank_mid;
    reg [15:0]         s1_rd_row;
    reg [15:0]         s1_fetch_x;
    reg [15:0]         s1_fetch_c;
    reg [DATA_W-1:0]   rdata_0;
    reg [DATA_W-1:0]   rdata_1;
    reg [DATA_W-1:0]   rdata_2;
    reg [DATA_W-1:0]   rdata_3;

    wire        pipe_en       = (~m_valid) | m_ready;
    wire [31:0] buffered_rows = abs_wr_row - abs_rd_row;

    wire row_can_read = (rd_row < IMG_H - 1) ? (buffered_rows >= 32'd2)
                                             : (buffered_rows >= 32'd1);

    assign s_ready = (buffered_rows <= 32'd2);
    wire wr_fire   = s_valid && s_ready;

    // -------------------------------------------------------------------------
    // Write Port Logic (Seamless Cross-Frame Circular 4-Bank Write)
    // -------------------------------------------------------------------------
    always @(posedge clk) begin
        if (wr_fire) begin
            case (abs_wr_row[1:0])
                2'd0: line_buf_0[wr_addr] <= s_data;
                2'd1: line_buf_1[wr_addr] <= s_data;
                2'd2: line_buf_2[wr_addr] <= s_data;
                2'd3: line_buf_3[wr_addr] <= s_data;
            endcase
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            abs_wr_row <= 32'd0;
            wr_addr    <= 32'd0;
        end else if (wr_fire) begin
            if (wr_addr == ROW_DEPTH - 1) begin
                wr_addr    <= 32'd0;
                abs_wr_row <= abs_wr_row + 32'd1;
            end else begin
                wr_addr    <= wr_addr + 32'd1;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Read Stage 0: Synchronous BRAM Read & Coordinate Counters
    // -------------------------------------------------------------------------
    wire [31:0] raddr_wire = (fetch_x < IMG_W) ? (fetch_x * IN_CH + fetch_c) : 32'd0;

    always @(posedge clk) begin
        if (pipe_en) begin
            rdata_0 <= line_buf_0[raddr_wire];
            rdata_1 <= line_buf_1[raddr_wire];
            rdata_2 <= line_buf_2[raddr_wire];
            rdata_3 <= line_buf_3[raddr_wire];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            abs_rd_row  <= 32'd0;
            rd_row      <= 16'd0;
            fetch_x     <= 16'd0;
            fetch_c     <= 16'd0;
            s1_valid    <= 1'b0;
            s1_bank_mid <= 2'd0;
            s1_rd_row   <= 16'd0;
            s1_fetch_x  <= 16'd0;
            s1_fetch_c  <= 16'd0;
        end else if (pipe_en) begin
            s1_valid    <= row_can_read;
            s1_bank_mid <= abs_rd_row[1:0];
            s1_rd_row   <= rd_row;
            s1_fetch_x  <= fetch_x;
            s1_fetch_c  <= fetch_c;

            if (row_can_read) begin
                if (fetch_c == IN_CH - 1) begin
                    fetch_c <= 16'd0;
                    if (fetch_x == IMG_W) begin
                        fetch_x    <= 16'd0;
                        abs_rd_row <= abs_rd_row + 32'd1;
                        if (rd_row == IMG_H - 1) begin
                            rd_row <= 16'd0;
                        end else begin
                            rd_row <= rd_row + 16'd1;
                        end
                    end else begin
                        fetch_x <= fetch_x + 16'd1;
                    end
                end else begin
                    fetch_c <= fetch_c + 16'd1;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Read Stage 1: Row Bank MUX, Border Zero-Padding & 3x3 Window Assembly
    // -------------------------------------------------------------------------
    function [DATA_W-1:0] select_bank;
        input [1:0]        sel;
        input [DATA_W-1:0] b0, b1, b2, b3;
        begin
            case (sel)
                2'd0: select_bank = b0;
                2'd1: select_bank = b1;
                2'd2: select_bank = b2;
                2'd3: select_bank = b3;
            endcase
        end
    endfunction

    wire [1:0] top_sel = s1_bank_mid - 2'd1;
    wire [1:0] mid_sel = s1_bank_mid;
    wire [1:0] bot_sel = s1_bank_mid + 2'd1;

    wire [DATA_W-1:0] raw_top = select_bank(top_sel, rdata_0, rdata_1, rdata_2, rdata_3);
    wire [DATA_W-1:0] raw_mid = select_bank(mid_sel, rdata_0, rdata_1, rdata_2, rdata_3);
    wire [DATA_W-1:0] raw_bot = select_bank(bot_sel, rdata_0, rdata_1, rdata_2, rdata_3);

    wire is_right_pad  = (s1_fetch_x == IMG_W);
    wire is_top_pad    = (s1_rd_row == 16'd0);
    wire is_bottom_pad = (s1_rd_row == IMG_H - 1);

    wire [DATA_W-1:0] cur_top = (is_right_pad || is_top_pad)    ? {DATA_W{1'b0}} : raw_top;
    wire [DATA_W-1:0] cur_mid = is_right_pad                    ? {DATA_W{1'b0}} : raw_mid;
    wire [DATA_W-1:0] cur_bot = (is_right_pad || is_bottom_pad) ? {DATA_W{1'b0}} : raw_bot;

    wire [3*DATA_W-1:0] right_col_vec  = {cur_bot, cur_mid, cur_top};
    wire [3*DATA_W-1:0] center_col_vec = col_d1[s1_fetch_c];
    wire [3*DATA_W-1:0] left_col_vec   = (s1_fetch_x == 16'd1) ? {(3*DATA_W){1'b0}} : col_d2[s1_fetch_c];

    // Pure synchronous Distributed LUTRAM update (no async reset -> clean LUT64M inference)
    always @(posedge clk) begin
        if (pipe_en && s1_valid) begin
            if (s1_fetch_x == 16'd0) begin
                col_d1[s1_fetch_c] <= right_col_vec;
                col_d2[s1_fetch_c] <= {(3*DATA_W){1'b0}};
            end else begin
                col_d2[s1_fetch_c] <= col_d1[s1_fetch_c];
                col_d1[s1_fetch_c] <= right_col_vec;
            end
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            m_valid    <= 1'b0;
            m_win_data <= {(9*DATA_W){1'b0}};
        end else if (pipe_en) begin
            if (s1_valid && (s1_fetch_x != 16'd0)) begin
                m_win_data[0*DATA_W +: DATA_W] <= left_col_vec  [0*DATA_W +: DATA_W];
                m_win_data[1*DATA_W +: DATA_W] <= center_col_vec[0*DATA_W +: DATA_W];
                m_win_data[2*DATA_W +: DATA_W] <= right_col_vec [0*DATA_W +: DATA_W];

                m_win_data[3*DATA_W +: DATA_W] <= left_col_vec  [1*DATA_W +: DATA_W];
                m_win_data[4*DATA_W +: DATA_W] <= center_col_vec[1*DATA_W +: DATA_W];
                m_win_data[5*DATA_W +: DATA_W] <= right_col_vec [1*DATA_W +: DATA_W];

                m_win_data[6*DATA_W +: DATA_W] <= left_col_vec  [2*DATA_W +: DATA_W];
                m_win_data[7*DATA_W +: DATA_W] <= center_col_vec[2*DATA_W +: DATA_W];
                m_win_data[8*DATA_W +: DATA_W] <= right_col_vec [2*DATA_W +: DATA_W];

                m_valid <= 1'b1;
            end else begin
                m_valid <= 1'b0;
            end
        end
    end

endmodule
