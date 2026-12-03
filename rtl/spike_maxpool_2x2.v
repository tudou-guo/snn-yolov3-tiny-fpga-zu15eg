`timescale 1ns / 1ps
// =============================================================================
// Module: spike_maxpool_2x2
// Description:
//   Vectorized `VEC_W`-bit Spike 2x2 Max-Pooling implemented purely with
//   parallel bitwise OR gates (`|`):
//       out_spike_vec = s00 | s01 | s10 | s11
//   Synthesis-hardened: all line/row buffers are reset-free synchronous
//   Distributed LUTRAM (`ram_style = "distributed"`).
// =============================================================================

module spike_maxpool_2x2 #(
    parameter integer IMG_W    = 16,
    parameter integer IMG_H    = 16,
    parameter integer CHANNELS = 64,
    parameter integer STRIDE   = 2,
    parameter integer VEC_W    = 4
) (
    input  wire             clk,
    input  wire             rst_n,

    // Input `VEC_W`-bit packed spike stream [y, x, cg]
    input  wire [VEC_W-1:0] s_spike,
    input  wire             s_valid,
    output wire             s_ready,

    // Output `VEC_W`-bit pooled spike stream [out_y, out_x, cg]
    output reg  [VEC_W-1:0] m_spike,
    output reg              m_valid,
    input  wire             m_ready
);

    localparam integer CH_GROUPS = CHANNELS / VEC_W;

    generate
        // =====================================================================
        // Mode A: STRIDE == 2 (Standard 2x2 Downsampling)
        // =====================================================================
        if (STRIDE == 2) begin : gen_stride2
            localparam integer HALF_W    = IMG_W / 2;
            localparam integer BUF_DEPTH = HALF_W * CH_GROUPS;

            (* ram_style = "distributed" *) reg [VEC_W-1:0] row_or_buf [0:BUF_DEPTH-1];
            (* ram_style = "distributed" *) reg [VEC_W-1:0] even_x_buf [0:CH_GROUPS-1];

            reg [15:0] in_y;
            reg [15:0] in_x;
            reg [15:0] in_cg;

            wire can_advance = (~m_valid) | m_ready;
            assign s_ready   = can_advance;
            wire fire        = s_valid && s_ready;

            wire [31:0]      half_addr  = (in_x >> 1) * CH_GROUPS + in_cg;
            wire [VEC_W-1:0] row_or_rd  = row_or_buf[half_addr];
            wire [VEC_W-1:0] even_x_rd  = even_x_buf[in_cg];

            // Reset-free synchronous LUTRAM writes
            always @(posedge clk) begin
                if (can_advance && fire) begin
                    if (in_y[0] == 1'b0) begin
                        if (in_x[0] == 1'b0)
                            row_or_buf[half_addr] <= s_spike;
                        else
                            row_or_buf[half_addr] <= row_or_rd | s_spike;
                    end else if (in_x[0] == 1'b0) begin
                        even_x_buf[in_cg] <= s_spike;
                    end
                end
            end

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    in_y    <= 16'd0;
                    in_x    <= 16'd0;
                    in_cg   <= 16'd0;
                    m_valid <= 1'b0;
                    m_spike <= {VEC_W{1'b0}};
                end else if (can_advance) begin
                    m_valid <= 1'b0;
                    if (fire) begin
                        if ((in_y[0] == 1'b1) && (in_x[0] == 1'b1)) begin
                            m_spike <= row_or_rd | even_x_rd | s_spike;
                            m_valid <= 1'b1;
                        end

                        if (in_cg == CH_GROUPS - 1) begin
                            in_cg <= 16'd0;
                            if (in_x == IMG_W - 1) begin
                                in_x <= 16'd0;
                                if (in_y == IMG_H - 1)
                                    in_y <= 16'd0;
                                else
                                    in_y <= in_y + 16'd1;
                            end else begin
                                in_x <= in_x + 16'd1;
                            end
                        end else begin
                            in_cg <= in_cg + 16'd1;
                        end
                    end
                end
            end

        // =====================================================================
        // Mode B: STRIDE == 1 (YOLOv3-tiny Layer 6 with Bottom/Right Replicate Pad)
        // =====================================================================
        end else begin : gen_stride1
            localparam integer ROW_DEPTH = IMG_W * CH_GROUPS;

            (* ram_style = "distributed" *) reg [VEC_W-1:0] line_0 [0:ROW_DEPTH-1];
            (* ram_style = "distributed" *) reg [VEC_W-1:0] line_1 [0:ROW_DEPTH-1];
            (* ram_style = "distributed" *) reg [VEC_W-1:0] line_2 [0:ROW_DEPTH-1];
            (* ram_style = "distributed" *) reg [VEC_W-1:0] line_3 [0:ROW_DEPTH-1];

            (* ram_style = "distributed" *) reg [VEC_W-1:0] prev_top [0:CH_GROUPS-1];
            (* ram_style = "distributed" *) reg [VEC_W-1:0] prev_bot [0:CH_GROUPS-1];

            reg [31:0] abs_wr_row;
            reg [31:0] wr_addr;

            reg [31:0] abs_rd_row;
            reg [15:0] rd_row;
            reg [15:0] fx;
            reg [15:0] fcg;

            wire        pipe_en       = (~m_valid) | m_ready;
            wire [31:0] buffered_rows = abs_wr_row - abs_rd_row;
            wire        row_ready     = (rd_row < IMG_H - 1) ? (buffered_rows >= 32'd2)
                                                             : (buffered_rows >= 32'd1);

            assign s_ready = (buffered_rows <= 32'd2);
            wire wr_fire   = s_valid && s_ready;

            always @(posedge clk) begin
                if (wr_fire) begin
                    case (abs_wr_row[1:0])
                        2'd0: line_0[wr_addr] <= s_spike;
                        2'd1: line_1[wr_addr] <= s_spike;
                        2'd2: line_2[wr_addr] <= s_spike;
                        2'd3: line_3[wr_addr] <= s_spike;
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

            wire [15:0] x_clamped = (fx < IMG_W) ? fx : (IMG_W - 1);
            wire [31:0] raddr     = x_clamped * CH_GROUPS + fcg;
            wire [1:0]  top_bank  = abs_rd_row[1:0];
            wire [1:0]  bot_bank  = (rd_row == IMG_H - 1) ? abs_rd_row[1:0] : (abs_rd_row[1:0] + 2'd1);

            reg [VEC_W-1:0] r_top_vec, r_bot_vec;
            always @(*) begin
                case (top_bank)
                    2'd0: r_top_vec = line_0[raddr];
                    2'd1: r_top_vec = line_1[raddr];
                    2'd2: r_top_vec = line_2[raddr];
                    2'd3: r_top_vec = line_3[raddr];
                endcase
                case (bot_bank)
                    2'd0: r_bot_vec = line_0[raddr];
                    2'd1: r_bot_vec = line_1[raddr];
                    2'd2: r_bot_vec = line_2[raddr];
                    2'd3: r_bot_vec = line_3[raddr];
                endcase
            end

            wire [VEC_W-1:0] s00 = prev_top[fcg];
            wire [VEC_W-1:0] s01 = r_top_vec;
            wire [VEC_W-1:0] s10 = prev_bot[fcg];
            wire [VEC_W-1:0] s11 = r_bot_vec;

            // Reset-free synchronous LUTRAM update for `prev_top`/`prev_bot`
            always @(posedge clk) begin
                if (pipe_en && row_ready) begin
                    prev_top[fcg] <= r_top_vec;
                    prev_bot[fcg] <= r_bot_vec;
                end
            end

            always @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    abs_rd_row <= 32'd0;
                    rd_row     <= 16'd0;
                    fx         <= 16'd0;
                    fcg        <= 16'd0;
                    m_valid    <= 1'b0;
                    m_spike    <= {VEC_W{1'b0}};
                end else if (pipe_en) begin
                    if (row_ready) begin
                        if (fx == 16'd0) begin
                            m_valid <= 1'b0;
                        end else begin
                            m_spike <= s00 | s01 | s10 | s11;
                            m_valid <= 1'b1;
                        end

                        if (fcg == CH_GROUPS - 1) begin
                            fcg <= 16'd0;
                            if (fx == IMG_W) begin
                                fx         <= 16'd0;
                                abs_rd_row <= abs_rd_row + 32'd1;
                                if (rd_row == IMG_H - 1)
                                    rd_row <= 16'd0;
                                else
                                    rd_row <= rd_row + 16'd1;
                            end else begin
                                fx <= fx + 16'd1;
                            end
                        end else begin
                            fcg <= fcg + 16'd1;
                        end
                    end else begin
                        m_valid <= 1'b0;
                    end
                end
            end
        end
    endgenerate

endmodule
