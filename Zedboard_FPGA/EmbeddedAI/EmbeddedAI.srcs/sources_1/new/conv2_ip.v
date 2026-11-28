`timescale 1ns / 1ps

// Streaming 3x3 Multi-Channel 2D Convolution + ReLU IP (Conv2: 32 -> 64 channels, 14x14)
// Protocol per output channel (k_out):
//   1. 1 word: bias (signed int32)
//   2. Repeat IN_CHANNELS (32) times:
//        - 9 words: 3x3 kernel weights (signed int16/int32, row-major)
//        - 196 words: 14x14 input feature map (signed int32)
// Output per output channel:
//   - 196 x 64-bit ReLU-activated sums streamed as 392 x 32-bit words (low 32 bits, then high 32 bits)
module conv2_ip #(
    parameter integer DATA_WIDTH  = 32,
    parameter integer IMG_WIDTH   = 14,
    parameter integer IMG_HEIGHT  = 14,
    parameter integer IN_CHANNELS = 32
)(
    input  wire                        aclk,
    input  wire                        aresetn,

    // AXI4-Stream Slave (from DMA MM2S)
    input  wire [DATA_WIDTH-1:0]       s_axis_tdata,
    input  wire [(DATA_WIDTH/8)-1:0]   s_axis_tkeep,
    input  wire                        s_axis_tvalid,
    output wire                        s_axis_tready,
    input  wire                        s_axis_tlast,

    // AXI4-Stream Master (to DMA S2MM)
    output reg  [DATA_WIDTH-1:0]       m_axis_tdata,
    output wire [(DATA_WIDTH/8)-1:0]   m_axis_tkeep,
    output reg                         m_axis_tvalid,
    input  wire                        m_axis_tready,
    output reg                         m_axis_tlast
);

    localparam integer TOTAL_PIXELS = IMG_WIDTH * IMG_HEIGHT; // 196
    localparam integer FLUSH_CYCLES = IMG_WIDTH + 1;          // 15

    localparam [1:0] S_LOAD_BIAS    = 2'd0,
                     S_LOAD_WEIGHTS = 2'd1,
                     S_STREAM       = 2'd2,
                     S_FLUSH        = 2'd3;

    reg [1:0] state;

    reg signed [31:0] bias_reg;
    reg signed [15:0] weights [0:8];
    reg [3:0]         w_cnt;
    reg [5:0]         ch_cnt;

    // 14-deep line buffers for 3x3 sliding window
    reg signed [31:0] line_buf_1 [0:IMG_WIDTH-1];
    reg signed [31:0] line_buf_2 [0:IMG_WIDTH-1];

    reg signed [31:0] p11, p12, p13;
    reg signed [31:0] p21, p22, p23;
    reg signed [31:0] p31, p32, p33;

    reg [3:0]  in_col;
    reg [7:0]  in_cnt;
    reg [3:0]  flush_cnt;

    // On-chip 196 x 48-bit accumulator RAM
    (* ram_style = "distributed" *) reg signed [47:0] accum [0:TOTAL_PIXELS-1];

    // 64-bit output serialization state
    reg        sending_hi;
    reg [31:0] hi_word_reg;
    reg        hi_tlast_reg;

    wire out_stall = (m_axis_tvalid && !m_axis_tready) || sending_hi;
    assign m_axis_tkeep  = {(DATA_WIDTH/8){1'b1}};
    assign s_axis_tready = !out_stall && (state == S_LOAD_BIAS || state == S_LOAD_WEIGHTS || state == S_STREAM);

    wire accept_in = s_axis_tvalid && s_axis_tready;
    wire signed [31:0] pixel_in_s = (state == S_STREAM) ? $signed(s_axis_tdata) : 32'sd0;
    wire shift_en = !out_stall && ((state == S_STREAM && accept_in) || (state == S_FLUSH));

    // Stage 0: Window valid & output coordinate
    reg        win_valid_s0;
    reg [3:0]  out_row_s0, out_col_s0;
    reg [7:0]  out_cnt_s0;
    reg [5:0]  ch_cnt_s0;

    wire top_ok   = (out_row_s0 > 0);
    wire bot_ok   = (out_row_s0 < IMG_HEIGHT - 1);
    wire left_ok  = (out_col_s0 > 0);
    wire right_ok = (out_col_s0 < IMG_WIDTH - 1);

    wire signed [31:0] t11 = (top_ok  && left_ok)  ? p11 : 32'sd0;
    wire signed [31:0] t12 = (top_ok)              ? p12 : 32'sd0;
    wire signed [31:0] t13 = (top_ok  && right_ok) ? p13 : 32'sd0;
    wire signed [31:0] t21 = (left_ok)             ? p21 : 32'sd0;
    wire signed [31:0] t22 =                         p22;
    wire signed [31:0] t23 = (right_ok)            ? p23 : 32'sd0;
    wire signed [31:0] t31 = (bot_ok  && left_ok)  ? p31 : 32'sd0;
    wire signed [31:0] t32 = (bot_ok)              ? p32 : 32'sd0;
    wire signed [31:0] t33 = (bot_ok  && right_ok) ? p33 : 32'sd0;

    // Stage 1: 9 parallel 32x16 multiplications + synchronous accumulator read
    reg signed [47:0] prod_s1 [0:8];
    reg signed [47:0] accum_rd_s1;
    reg               valid_s1;
    reg [7:0]         out_cnt_s1;
    reg [5:0]         ch_cnt_s1;

    // Stage 2: Partial adder tree
    reg signed [47:0] psum0_s2, psum1_s2, psum2_s2, accum_rd_s2;
    reg               valid_s2;
    reg [7:0]         out_cnt_s2;
    reg [5:0]         ch_cnt_s2;

    // Stage 3: Final sum + ReLU
    wire signed [47:0] total_s2 = accum_rd_s2 + psum0_s2 + psum1_s2 + psum2_s2;
    wire signed [63:0] relu_s2  = (total_s2 > 48'sd0) ? {{16{total_s2[47]}}, total_s2} : 64'sd0;

    integer i;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            state         <= S_LOAD_BIAS;
            bias_reg      <= 0;
            w_cnt         <= 0;
            ch_cnt        <= 0;
            in_col        <= 0;
            in_cnt        <= 0;
            flush_cnt     <= 0;
            win_valid_s0  <= 0;
            out_row_s0    <= 0;
            out_col_s0    <= 0;
            out_cnt_s0    <= 0;
            ch_cnt_s0     <= 0;
            valid_s1      <= 0;
            out_cnt_s1    <= 0;
            ch_cnt_s1     <= 0;
            accum_rd_s1   <= 0;
            valid_s2      <= 0;
            out_cnt_s2    <= 0;
            ch_cnt_s2     <= 0;
            psum0_s2      <= 0;
            psum1_s2      <= 0;
            psum2_s2      <= 0;
            accum_rd_s2   <= 0;
            sending_hi    <= 0;
            hi_word_reg   <= 0;
            hi_tlast_reg  <= 0;
            m_axis_tvalid <= 0;
            m_axis_tdata  <= 0;
            m_axis_tlast  <= 0;
            p11 <= 0; p12 <= 0; p13 <= 0;
            p21 <= 0; p22 <= 0; p23 <= 0;
            p31 <= 0; p32 <= 0; p33 <= 0;
            for (i = 0; i < 9; i = i + 1) begin
                weights[i] <= 0;
                prod_s1[i] <= 0;
            end
        end else begin
            // Handle 2nd half of 64-bit output word when m_axis is ready
            if (sending_hi && (!m_axis_tvalid || m_axis_tready)) begin
                m_axis_tvalid <= 1'b1;
                m_axis_tdata  <= hi_word_reg;
                m_axis_tlast  <= hi_tlast_reg;
                sending_hi    <= 1'b0;
            end else if (!out_stall) begin
                // Stage 1: Multiply + Accumulator Read
                valid_s1   <= win_valid_s0;
                out_cnt_s1 <= out_cnt_s0;
                ch_cnt_s1  <= ch_cnt_s0;
                if (win_valid_s0) begin
                    prod_s1[0]  <= t11 * weights[0];
                    prod_s1[1]  <= t12 * weights[1];
                    prod_s1[2]  <= t13 * weights[2];
                    prod_s1[3]  <= t21 * weights[3];
                    prod_s1[4]  <= t22 * weights[4];
                    prod_s1[5]  <= t23 * weights[5];
                    prod_s1[6]  <= t31 * weights[6];
                    prod_s1[7]  <= t32 * weights[7];
                    prod_s1[8]  <= t33 * weights[8];
                    accum_rd_s1 <= accum[out_cnt_s0];
                end

                // Stage 2: Partial sums + Seed bias on ch_cnt == 0
                valid_s2   <= valid_s1;
                out_cnt_s2 <= out_cnt_s1;
                ch_cnt_s2  <= ch_cnt_s1;
                if (valid_s1) begin
                    psum0_s2    <= prod_s1[0] + prod_s1[1] + prod_s1[2];
                    psum1_s2    <= prod_s1[3] + prod_s1[4] + prod_s1[5];
                    psum2_s2    <= prod_s1[6] + prod_s1[7] + prod_s1[8];
                    accum_rd_s2 <= (ch_cnt_s1 == 0) ? {{16{bias_reg[31]}}, bias_reg} : accum_rd_s1;
                end

                // Stage 3: Writeback or Stream out 64-bit ReLU on final channel
                if (valid_s2) begin
                    if (ch_cnt_s2 < IN_CHANNELS - 1) begin
                        accum[out_cnt_s2] <= total_s2;
                        m_axis_tvalid     <= 1'b0;
                        m_axis_tlast      <= 1'b0;
                    end else begin
                        // Final channel: send low 32 bits now, high 32 bits next cycle
                        m_axis_tvalid <= 1'b1;
                        m_axis_tdata  <= relu_s2[31:0];
                        m_axis_tlast  <= 1'b0;
                        hi_word_reg   <= relu_s2[63:32];
                        hi_tlast_reg  <= (out_cnt_s2 == TOTAL_PIXELS - 1);
                        sending_hi    <= 1'b1;
                    end
                end else begin
                    m_axis_tvalid <= 1'b0;
                    m_axis_tlast  <= 1'b0;
                end

                // Stage 0: Input / Window FSM
                win_valid_s0 <= 1'b0;

                case (state)
                    S_LOAD_BIAS: begin
                        if (accept_in) begin
                            bias_reg <= $signed(s_axis_tdata);
                            ch_cnt   <= 0;
                            w_cnt    <= 0;
                            state    <= S_LOAD_WEIGHTS;
                        end
                    end

                    S_LOAD_WEIGHTS: begin
                        if (accept_in) begin
                            weights[w_cnt] <= $signed(s_axis_tdata[15:0]);
                            if (w_cnt == 4'd8) begin
                                w_cnt      <= 0;
                                in_col     <= 0;
                                in_cnt     <= 0;
                                flush_cnt  <= 0;
                                out_cnt_s0 <= 0;
                                p11 <= 0; p12 <= 0; p13 <= 0;
                                p21 <= 0; p22 <= 0; p23 <= 0;
                                p31 <= 0; p32 <= 0; p33 <= 0;
                                state      <= S_STREAM;
                            end else begin
                                w_cnt <= w_cnt + 1'b1;
                            end
                        end
                    end

                    S_STREAM, S_FLUSH: begin
                        if (shift_en) begin
                            p11 <= p12; p12 <= p13; p13 <= line_buf_2[in_col];
                            p21 <= p22; p22 <= p23; p23 <= line_buf_1[in_col];
                            p31 <= p32; p32 <= p33; p33 <= pixel_in_s;

                            line_buf_1[in_col] <= pixel_in_s;
                            line_buf_2[in_col] <= line_buf_1[in_col];

                            if (in_col == IMG_WIDTH - 1)
                                in_col <= 0;
                            else
                                in_col <= in_col + 1'b1;

                            if ((state == S_STREAM && in_cnt >= FLUSH_CYCLES) || (state == S_FLUSH)) begin
                                win_valid_s0 <= 1'b1;
                                ch_cnt_s0    <= ch_cnt;
                                if (state == S_STREAM && in_cnt == FLUSH_CYCLES) begin
                                    out_row_s0 <= 0;
                                    out_col_s0 <= 0;
                                    out_cnt_s0 <= 0;
                                end else begin
                                    out_cnt_s0 <= out_cnt_s0 + 1'b1;
                                    if (out_col_s0 == IMG_WIDTH - 1) begin
                                        out_col_s0 <= 0;
                                        out_row_s0 <= out_row_s0 + 1'b1;
                                    end else begin
                                        out_col_s0 <= out_col_s0 + 1'b1;
                                    end
                                end
                            end

                            if (state == S_STREAM) begin
                                if (in_cnt == TOTAL_PIXELS - 1 || s_axis_tlast) begin
                                    flush_cnt <= 0;
                                    state     <= S_FLUSH;
                                end else begin
                                    in_cnt <= in_cnt + 1'b1;
                                end
                            end else begin
                                if (flush_cnt == FLUSH_CYCLES - 1) begin
                                    if (ch_cnt == IN_CHANNELS - 1) begin
                                        state <= S_LOAD_BIAS;
                                    end else begin
                                        ch_cnt <= ch_cnt + 1'b1;
                                        w_cnt  <= 0;
                                        state  <= S_LOAD_WEIGHTS;
                                    end
                                end else begin
                                    flush_cnt <= flush_cnt + 1'b1;
                                end
                            end
                        end
                    end

                    default: state <= S_LOAD_BIAS;
                endcase
            end
        end
    end

endmodule
