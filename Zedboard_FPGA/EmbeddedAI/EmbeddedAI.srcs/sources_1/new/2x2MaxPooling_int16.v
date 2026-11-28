`timescale 1ns / 1ps

module maxpool2x2_int16 (
    input  wire        clk,
    input  wire        rst_n,

    // AXI-Stream Input (From ReLU)
    input  wire [15:0] s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,

    // AXI-Stream Output (To DMA S2MM)
    output reg  [15:0] m_axis_tdata,
    output reg         m_axis_tvalid,
    input  wire        m_axis_tready
);

    // Buffer for one full row of the 32x32 incoming feature map
    reg [15:0] row_buffer [0:31];
    reg [4:0]  col_cnt;
    reg [4:0]  row_cnt;

    reg [15:0] prev_col_max;
    reg [15:0] current_col_max;

    assign s_axis_tready = m_axis_tready;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            col_cnt <= 5'd0;
            row_cnt <= 5'd0;
            m_axis_tvalid <= 1'b0;
            m_axis_tdata <= 16'd0;
            prev_col_max <= 16'd0;
        end else if (s_axis_tvalid && s_axis_tready) begin
            
            // IF EVEN ROW (Top half of the 2x2 grid)
            if (row_cnt[0] == 1'b0) begin
                row_buffer[col_cnt] <= s_axis_tdata; // Store pixel for later comparison
                m_axis_tvalid <= 1'b0;               // Never output on an even row
            end 
            // IF ODD ROW (Bottom half of the 2x2 grid)
            else begin
                current_col_max = (s_axis_tdata > row_buffer[col_cnt]) ? s_axis_tdata : row_buffer[col_cnt];
                
                // IF EVEN COLUMN (Left side of the 2x2 grid)
                if (col_cnt[0] == 1'b0) begin
                    prev_col_max <= current_col_max;
                    m_axis_tvalid <= 1'b0;
                end 
                // IF ODD COLUMN (Right side of the 2x2 grid) -> Output the final max!
                else begin
                    m_axis_tdata <= (current_col_max > prev_col_max) ? current_col_max : prev_col_max;
                    m_axis_tvalid <= 1'b1; 
                end
            end

            // Grid Counters
            if (col_cnt == 5'd31) begin
                col_cnt <= 5'd0;
                if (row_cnt == 5'd31)
                    row_cnt <= 5'd0;
                else
                    row_cnt <= row_cnt + 1'b1;
            end else begin
                col_cnt <= col_cnt + 1'b1;
            end

        end else begin
            m_axis_tvalid <= 1'b0; // Drop valid if input stream pauses
        end
    end
endmodule