`timescale 1ns / 1ps

module window_3x3 (
    input  wire        clk,
    input  wire        rst_n,
    input  wire        s_axis_valid, // High when DMA sends a valid pixel
    input  wire [7:0]  pixel_in,     // Incoming 8-bit pixel

    // The 9 pixels of the 3x3 sliding window
    output reg  [7:0]  p11, p12, p13, // Top row
    output reg  [7:0]  p21, p22, p23, // Middle row
    output reg  [7:0]  p31, p32, p33, // Bottom row
    
    output reg         window_valid   // High when a full 3x3 window is ready
);

    // Two line buffers, each 28 pixels deep (matching image width)
    reg [7:0] line_buf_1 [0:27];
    reg [7:0] line_buf_2 [0:27];

    // Pointer to track our horizontal position (0 to 27)
    reg [4:0] col_ptr;
    
    // Counter to track when the buffers are fully primed
    reg [11:0] pixel_count;

    always @(posedge clk) begin
        if (!rst_n) begin
            col_ptr <= 0;
            pixel_count <= 0;
            window_valid <= 0;
        end else if (s_axis_valid) begin
            
            // 1. Shift the existing 3x3 window to the left
            p11 <= p12; p12 <= p13;
            p21 <= p22; p22 <= p23;
            p31 <= p32; p32 <= p33;

            // 2. Load the right-most column of the window
            p33 <= pixel_in;               // Newest pixel from DMA
            p23 <= line_buf_1[col_ptr];    // Pixel from exactly 1 row ago
            p13 <= line_buf_2[col_ptr];    // Pixel from exactly 2 rows ago

            // 3. Update the Line Buffers
            line_buf_1[col_ptr] <= pixel_in;
            line_buf_2[col_ptr] <= line_buf_1[col_ptr];

            // 4. Update the Column Pointer
            if (col_ptr == 27) 
                col_ptr <= 0;
            else 
                col_ptr <= col_ptr + 1;

            // 5. Valid Logic (Wait until we have received at least 2 full rows + 3 pixels)
            if (pixel_count >= (28 * 2 + 3)) begin
                window_valid <= 1;
            end else begin
                pixel_count <= pixel_count + 1;
            end
        end else begin
            window_valid <= 0; // If DMA pauses, we pause
        end
    end
endmodule