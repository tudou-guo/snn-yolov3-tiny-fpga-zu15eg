`timescale 1ns / 1ps
// =============================================================================
// Module: upsample_concat
// Description:
//   Vectorized (`VEC_W`-bit) YOLOv3-tiny shallow-head route:
//   - Synthesis-hardened: `skip_fifo_mem` uses a 100% synchronous-read Simple
//     Dual-Port Block RAM (`ram_style = "block"`) paired with a 1-word FWFT
//     (First-Word Fall-Through) prefetch stage so Vivado infers pure RAMB36E2
//     with zero LUTRAM explosion!
// =============================================================================

module upsample_concat #(
    parameter integer DEEP_W  = 8,
    parameter integer DEEP_H  = 8,
    parameter integer DEEP_CH = 44,
    parameter integer SKIP_CH = 116,
    parameter integer VEC_W   = 4
) (
    input  wire             clk,
    input  wire             rst_n,

    // Deep branch input (8x8xDEEP_CH from route_conv / layer11)
    input  wire [VEC_W-1:0] s_deep_spike,
    input  wire             s_deep_valid,
    output wire             s_deep_ready,

    // Skip branch input (16x16xSKIP_CH from conv5 / layer5 before pool5)
    input  wire [VEC_W-1:0] s_skip_spike,
    input  wire             s_skip_valid,
    output wire             s_skip_ready,

    // Concatenated output (16x16x(DEEP_CH + SKIP_CH) -> h2_conv / layer12)
    output reg  [VEC_W-1:0] m_spike,
    output reg              m_valid,
    input  wire             m_ready
);

    localparam integer OUT_W          = DEEP_W * 2;
    localparam integer OUT_H          = DEEP_H * 2;
    localparam integer DEEP_GROUPS    = DEEP_CH / VEC_W;
    localparam integer SKIP_GROUPS    = SKIP_CH / VEC_W;
    localparam integer TOTAL_GROUPS   = DEEP_GROUPS + SKIP_GROUPS;
    localparam integer DEEP_ROW_DEPTH = DEEP_W * DEEP_GROUPS;
    // 4-frame skip FIFO (~32K x 4b = 4 RAMB36 blocks) guarantees zero backpressure
    localparam integer FIFO_DEPTH     = 32768;

    // -------------------------------------------------------------------------
    // 1. On-Chip Synchronous Block RAM Skip Feature FIFO with FWFT Prefetch
    // -------------------------------------------------------------------------
    (* ram_style = "block" *) reg [VEC_W-1:0] skip_fifo_mem [0:FIFO_DEPTH-1];
    reg [15:0]      bram_wptr;
    reg [15:0]      bram_rptr;
    reg [16:0]      bram_count;
    reg [VEC_W-1:0] fwft_dout;
    reg             fwft_valid;

    wire fifo_pop;
    assign s_skip_ready  = (bram_count < (FIFO_DEPTH - 8));
    wire   bram_push     = s_skip_valid && s_skip_ready;
    wire   bram_pop      = (bram_count > 17'd0) && ((!fwft_valid) || fifo_pop);

    // Pure synchronous Simple Dual-Port BRAM (NO reset -> 100% RAMB36E2 inference!)
    always @(posedge clk) begin
        if (bram_push) begin
            skip_fifo_mem[bram_wptr] <= s_skip_spike;
        end
        if (bram_pop) begin
            fwft_dout <= skip_fifo_mem[bram_rptr];
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            bram_wptr  <= 16'd0;
            bram_rptr  <= 16'd0;
            bram_count <= 17'd0;
            fwft_valid <= 1'b0;
        end else begin
            if (bram_push) begin
                bram_wptr <= (bram_wptr == FIFO_DEPTH - 1) ? 16'd0 : (bram_wptr + 16'd1);
            end
            if (bram_pop) begin
                bram_rptr <= (bram_rptr == FIFO_DEPTH - 1) ? 16'd0 : (bram_rptr + 16'd1);
            end
            case ({bram_push, bram_pop})
                2'b10: bram_count <= bram_count + 17'd1;
                2'b01: bram_count <= bram_count - 17'd1;
                default: ;
            endcase

            if (bram_pop) begin
                fwft_valid <= 1'b1;
            end else if (fifo_pop) begin
                fwft_valid <= 1'b0;
            end
        end
    end

    // -------------------------------------------------------------------------
    // 2. Deep Branch 2-Row Ping-Pong Buffer + 2x Nearest Upsample & Concat
    // -------------------------------------------------------------------------
    (* ram_style = "distributed" *) reg [VEC_W-1:0] deep_row_0 [0:DEEP_ROW_DEPTH-1];
    (* ram_style = "distributed" *) reg [VEC_W-1:0] deep_row_1 [0:DEEP_ROW_DEPTH-1];

    reg        wr_slot;
    reg        rd_slot;
    reg [1:0]  deep_slot_cnt;
    reg [15:0] fill_idx;

    reg        rep_y;
    reg [15:0] out_x16;
    reg [15:0] out_cg;

    assign s_deep_ready  = (deep_slot_cnt < 2'd2);
    wire   deep_wr_fire  = s_deep_valid && s_deep_ready;
    wire   deep_row_push = deep_wr_fire && (fill_idx == DEEP_ROW_DEPTH - 1);

    wire pipe_en       = (~m_valid) | m_ready;
    wire has_deep_row  = (deep_slot_cnt > 2'd0);
    wire is_skip_phase = (out_cg >= DEEP_GROUPS);
    wire can_emit_beat = has_deep_row && pipe_en &&
                         ((!is_skip_phase) || fwft_valid);

    assign fifo_pop      = can_emit_beat && is_skip_phase;
    wire   deep_row_pop  = can_emit_beat && (out_cg == TOTAL_GROUPS - 1) &&
                           (out_x16 == OUT_W - 1) && (rep_y == 1'b1);

    wire [15:0]      src_x8        = out_x16 >> 1;
    wire [31:0]      deep_buf_addr = src_x8 * DEEP_GROUPS + out_cg;
    wire [VEC_W-1:0] deep_cur_vec  = (rd_slot == 1'b0) ? deep_row_0[deep_buf_addr]
                                                       : deep_row_1[deep_buf_addr];

    always @(posedge clk) begin
        if (deep_wr_fire) begin
            if (wr_slot == 1'b0)
                deep_row_0[fill_idx] <= s_deep_spike;
            else
                deep_row_1[fill_idx] <= s_deep_spike;
        end
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_slot       <= 1'b0;
            rd_slot       <= 1'b0;
            deep_slot_cnt <= 2'd0;
            fill_idx      <= 16'd0;
            rep_y         <= 1'b0;
            out_x16       <= 16'd0;
            out_cg        <= 16'd0;
            m_valid       <= 1'b0;
            m_spike       <= {VEC_W{1'b0}};
        end else begin
            if (m_valid && m_ready) begin
                m_valid <= 1'b0;
            end

            if (deep_wr_fire) begin
                if (fill_idx == DEEP_ROW_DEPTH - 1) begin
                    fill_idx <= 16'd0;
                    wr_slot  <= ~wr_slot;
                end else begin
                    fill_idx <= fill_idx + 16'd1;
                end
            end

            case ({deep_row_push, deep_row_pop})
                2'b10: deep_slot_cnt <= deep_slot_cnt + 2'd1;
                2'b01: deep_slot_cnt <= deep_slot_cnt - 2'd1;
                default: ;
            endcase

            if (can_emit_beat) begin
                m_spike <= is_skip_phase ? fwft_dout : deep_cur_vec;
                m_valid <= 1'b1;

                if (out_cg == TOTAL_GROUPS - 1) begin
                    out_cg <= 16'd0;
                    if (out_x16 == OUT_W - 1) begin
                        out_x16 <= 16'd0;
                        if (rep_y == 1'b1) begin
                            rep_y   <= 1'b0;
                            rd_slot <= ~rd_slot;
                        end else begin
                            rep_y <= 1'b1;
                        end
                    end else begin
                        out_x16 <= out_x16 + 16'd1;
                    end
                end else begin
                    out_cg <= out_cg + 16'd1;
                end
            end
        end
    end

endmodule
