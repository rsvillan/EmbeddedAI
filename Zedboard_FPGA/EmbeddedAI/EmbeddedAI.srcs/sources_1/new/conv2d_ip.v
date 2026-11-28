`timescale 1ns / 1ps

// Streaming 3x3 2D Convolution + ReLU IP (AXI4-Stream)
// Protocol per frame:
//   1. 10-word header: w[0..8] (3x3 kernel weights, row-major), followed by bias
//   2. IMG_WIDTH * IMG_HEIGHT input pixels (784 words for 28x28)
// Output:
//   IMG_WIDTH * IMG_HEIGHT ReLU-activated int32 feature map values (padding=1)
module conv2d_ip #(
    parameter integer DATA_WIDTH = 32,
    parameter integer IMG_WIDTH  = 28,
    parameter integer IMG_HEIGHT = 28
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

    localparam integer TOTAL_PIXELS = IMG_WIDTH * IMG_HEIGHT;
    localparam integer FLUSH_CYCLES = IMG_WIDTH + 1;

    localparam [1:0] S_LOAD_HEADER = 2'd0,
                     S_STREAM      = 2'd1,
                     S_FLUSH       = 2'd2;

    reg [1:0] state;

    // Kernel weights (3x3 row-major) and bias
    reg signed [15:0] weights [0:8];
    reg signed [31:0] bias;
    reg [3:0]         header_cnt;

    // Line buffers for 2 previous rows (kept in LUTRAM/registers)
    reg signed [15:0] line_buf_1 [0:IMG_WIDTH-1];
    reg signed [15:0] line_buf_2 [0:IMG_WIDTH-1];

    // 3x3 sliding window registers
    reg signed [15:0] p11, p12, p13;
    reg signed [15:0] p21, p22, p23;
    reg signed [15:0] p31, p32, p33;

    reg [4:0]  in_col;
    reg [4:0]  in_row;
    reg [9:0]  in_cnt;
    reg [5:0]  flush_cnt;

    // Backpressure handling: advance pipeline only when output is ready
    wire out_stall = m_axis_tvalid && !m_axis_tready;
    assign m_axis_tkeep  = {(DATA_WIDTH/8){1'b1}};
    assign s_axis_tready = !out_stall && (state == S_LOAD_HEADER || state == S_STREAM);

    wire accept_in = s_axis_tvalid && s_axis_tready;

    // Output coordinate tracking (center of 3x3 window is 1 row, 1 col behind input)
    reg        win_valid_s0;
    reg [4:0]  out_row_s0, out_col_s0;
    reg [9:0]  out_cnt_s0;

    // Stage 1: Border-masked taps & 9 parallel multipliers
    reg signed [31:0] prod_s1 [0:8];
    reg               valid_s1;
    reg [9:0]         out_cnt_s1;

    // Stage 2: Partial adder tree (3+3+4) for clean 100MHz timing closure
    reg signed [31:0] psum0_s2, psum1_s2, psum2_s2;
    reg               valid_s2;
    reg [9:0]         out_cnt_s2;

    // Stage 3: Final sum + ReLU -> output registers
    wire signed [31:0] sum_s2 = psum0_s2 + psum1_s2 + psum2_s2;

    wire signed [15:0] pixel_in_s = (state == S_STREAM) ? $signed(s_axis_tdata[15:0]) : 16'sd0;
    wire               shift_en   = !out_stall && ((state == S_STREAM && accept_in) || (state == S_FLUSH));

    // Combinational border masks for current p11..p33 window
    wire top_ok   = (out_row_s0 > 0);
    wire bot_ok   = (out_row_s0 < IMG_HEIGHT - 1);
    wire left_ok  = (out_col_s0 > 0);
    wire right_ok = (out_col_s0 < IMG_WIDTH - 1);

    wire signed [15:0] t11 = (top_ok  && left_ok)  ? p11 : 16'sd0;
    wire signed [15:0] t12 = (top_ok)              ? p12 : 16'sd0;
    wire signed [15:0] t13 = (top_ok  && right_ok) ? p13 : 16'sd0;
    wire signed [15:0] t21 = (left_ok)             ? p21 : 16'sd0;
    wire signed [15:0] t22 =                         p22;
    wire signed [15:0] t23 = (right_ok)            ? p23 : 16'sd0;
    wire signed [15:0] t31 = (bot_ok  && left_ok)  ? p31 : 16'sd0;
    wire signed [15:0] t32 = (bot_ok)              ? p32 : 16'sd0;
    wire signed [15:0] t33 = (bot_ok  && right_ok) ? p33 : 16'sd0;

    integer i;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            state         <= S_LOAD_HEADER;
            header_cnt    <= 0;
            bias          <= 0;
            in_col        <= 0;
            in_row        <= 0;
            in_cnt        <= 0;
            flush_cnt     <= 0;
            win_valid_s0  <= 0;
            out_row_s0    <= 0;
            out_col_s0    <= 0;
            out_cnt_s0    <= 0;
            valid_s1      <= 0;
            out_cnt_s1    <= 0;
            psum0_s2      <= 0;
            psum1_s2      <= 0;
            psum2_s2      <= 0;
            valid_s2      <= 0;
            out_cnt_s2    <= 0;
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
        end else if (!out_stall) begin
            // Stage 1: 9 parallel multiplications
            valid_s1   <= win_valid_s0;
            out_cnt_s1 <= out_cnt_s0;

            if (win_valid_s0) begin
                prod_s1[0] <= t11 * weights[0];
                prod_s1[1] <= t12 * weights[1];
                prod_s1[2] <= t13 * weights[2];
                prod_s1[3] <= t21 * weights[3];
                prod_s1[4] <= t22 * weights[4];
                prod_s1[5] <= t23 * weights[5];
                prod_s1[6] <= t31 * weights[6];
                prod_s1[7] <= t32 * weights[7];
                prod_s1[8] <= t33 * weights[8];
            end

            // Stage 2: Partial sums
            valid_s2   <= valid_s1;
            out_cnt_s2 <= out_cnt_s1;
            if (valid_s1) begin
                psum0_s2 <= prod_s1[0] + prod_s1[1] + prod_s1[2];
                psum1_s2 <= prod_s1[3] + prod_s1[4] + prod_s1[5];
                psum2_s2 <= prod_s1[6] + prod_s1[7] + prod_s1[8] + bias;
            end

            // Stage 3: Final sum + ReLU
            m_axis_tvalid <= valid_s2;
            if (valid_s2) begin
                m_axis_tdata <= (sum_s2 > 0) ? sum_s2 : 32'sd0;
                m_axis_tlast <= (out_cnt_s2 == TOTAL_PIXELS - 1);
            end else begin
                m_axis_tlast <= 1'b0;
            end

            // Default: no new window unless shift_en fires
            win_valid_s0 <= 1'b0;

            case (state)
                S_LOAD_HEADER: begin
                    if (accept_in) begin
                        if (header_cnt < 4'd9) begin
                            weights[header_cnt] <= $signed(s_axis_tdata[15:0]);
                            header_cnt <= header_cnt + 1'b1;
                        end else begin
                            bias       <= $signed(s_axis_tdata);
                            header_cnt <= 0;
                            in_col     <= 0;
                            in_row     <= 0;
                            in_cnt     <= 0;
                            flush_cnt  <= 0;
                            out_cnt_s0 <= 0;
                            state      <= S_STREAM;
                        end
                    end
                end

                S_STREAM, S_FLUSH: begin
                    if (shift_en) begin
                        // Shift 3x3 window left and load rightmost column
                        p11 <= p12; p12 <= p13; p13 <= line_buf_2[in_col];
                        p21 <= p22; p22 <= p23; p23 <= line_buf_1[in_col];
                        p31 <= p32; p32 <= p33; p33 <= pixel_in_s;

                        line_buf_1[in_col] <= pixel_in_s;
                        line_buf_2[in_col] <= line_buf_1[in_col];

                        if (in_col == IMG_WIDTH - 1) begin
                            in_col <= 0;
                            in_row <= in_row + 1'b1;
                        end else begin
                            in_col <= in_col + 1'b1;
                        end

                        // Once 1 row + 1 col have passed, p22 holds valid center pixel
                        if ((state == S_STREAM && in_cnt >= FLUSH_CYCLES) || (state == S_FLUSH)) begin
                            win_valid_s0 <= 1'b1;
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
                                state <= S_LOAD_HEADER;
                            end else begin
                                flush_cnt <= flush_cnt + 1'b1;
                            end
                        end
                    end
                end

                default: state <= S_LOAD_HEADER;
            endcase
        end
    end

endmodule
