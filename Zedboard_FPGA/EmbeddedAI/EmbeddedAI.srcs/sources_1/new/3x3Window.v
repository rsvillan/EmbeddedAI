`timescale 1ns / 1ps

module conv3x3_int16 (
    input  wire        clk,
    input  wire        rst_n,
    
    // AXI-Stream Input Interface
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    
    // Configurable 16-bit Weights (9 weights for a 3x3 kernel)
    input  wire [15:0] w0, input wire [15:0] w1, input wire [15:0] w2,
    input  wire [15:0] w3, input wire [15:0] w4, input wire [15:0] w5,
    input  wire [15:0] w6, input wire [15:0] w7, input wire [15:0] w8,
    
    // Output Stream
    output reg  [15:0] m_axis_tdata,
    output reg         m_axis_tvalid,
    input  wire        m_axis_tready
);

    assign s_axis_tready = m_axis_tready;

    // --- Line Buffers for 32x32 Spatial Image ---
    reg [15:0] line_buf_0 [0:31];
    reg [15:0] line_buf_1 [0:31];
    reg [4:0]  wr_ptr;

    // --- 3x3 Sliding Window Tap Registers ---
    reg [15:0] p00, p01, p02;
    reg [15:0] p10, p11, p12;
    reg [15:0] p20, p21, p22;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            wr_ptr <= 5'd0;
            p00 <= 0; p01 <= 0; p02 <= 0;
            p10 <= 0; p11 <= 0; p12 <= 0;
            p20 <= 0; p21 <= 0; p22 <= 0;
        end else if (s_axis_tvalid && s_axis_tready) begin
            wr_ptr <= wr_ptr + 1'b1;

            line_buf_0[wr_ptr] <= s_axis_tdata;
            line_buf_1[wr_ptr] <= line_buf_0[wr_ptr];

            p00 <= p01; p01 <= p02; p02 <= s_axis_tdata;
            p10 <= p11; p11 <= p12; p12 <= line_buf_0[wr_ptr];
            p20 <= p21; p21 <= p22; p22 <= line_buf_1[wr_ptr];
        end
    end

    // --- Multiply-Accumulate (MAC) Tree ---
    reg signed [35:0] mac_sum;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mac_sum <= 36'sd0;
            m_axis_tdata <= 16'sd0;
            m_axis_tvalid <= 1'b0;
        end else if (m_axis_tready) begin
            if (s_axis_tvalid) begin
                mac_sum <= ($signed(p00) * $signed(w0)) + ($signed(p01) * $signed(w1)) + ($signed(p02) * $signed(w2)) +
                           ($signed(p10) * $signed(w3)) + ($signed(p11) * $signed(w4)) + ($signed(p12) * $signed(w5)) +
                           ($signed(p20) * $signed(w6)) + ($signed(p21) * $signed(w7)) + ($signed(p22) * $signed(w8));

                m_axis_tdata <= mac_sum[23:8]; 
                m_axis_tvalid <= 1'b1;
            end else begin
                m_axis_tvalid <= 1'b0; // Corrected: Drops valid when stream pauses
            end
        end
    end

endmodule