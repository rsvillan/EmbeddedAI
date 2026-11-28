module AI_CoProcessor (
    input wire clk,
    input wire rst_n,

    // AXI-Stream Slave (Receiving pixels from MM2S DMA)
    input wire [7:0]    s_axis_tdata,
    input wire          s_axis_tvalid,
    output reg          s_axis_tready,
    input wire          s_axis_tlast,

    // AXI-Stream Master (Sending scores to S2MM DMA)
    output reg [31:0]   m_axis_tdata,
    output reg          m_axis_tvalid,
    input wire          m_axis_tready,
    output reg          m_axis_tlast,

    // BRAM Port B Interface (Reading weights)
    output wire         clkb,
    output wire         enb,
    output reg [10:0]   bram_addr,
    input wire [127:0]  bram_rddata
);
    
    // State Machine States
    localparam IDLE         = 3'd0;
    localparam PROCESS      = 3'd1;
    localparam SEND_RESULTS = 3'd2;

    reg [2:0] state;
    reg [9:0] pixel_count;    // Counts up to 786 (784 + 2 for flush)
    reg [3:0] class_count;    // Counts up to 10 classes
    
    // Drive the BRAM Port B clock and keep it permanently enabled for reads
    assign clkb = clk;
    assign enb  = 1'b1;

    // Pipeline registers for 2-cycle BRAM read latency
    reg [7:0] pixel_pipe_1, pixel_pipe_2;

    // 10 Accumulator registers for class scores (0-9)
    reg [31:0] accumulators [9:0];
    integer i;

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= IDLE;
            s_axis_tready <= 1'b0;
            m_axis_tvalid <= 1'b0;
            m_axis_tlast  <= 1'b0;
            pixel_count   <= 10'd0;
            class_count   <= 4'd0;
            bram_addr     <= 11'd0;
            m_axis_tdata  <= 32'd0;
            pixel_pipe_1  <= 8'd0;
            pixel_pipe_2  <= 8'd0;
            for (i = 0; i < 10; i = i + 1) begin
                accumulators[i] <= 32'd0;
            end
        end else begin
            case (state)
                
                // --- PHASE 1: IDLE ---
                IDLE: begin
                    s_axis_tready <= 1'b1;
                    m_axis_tvalid <= 1'b0;
                    pixel_count   <= 10'd0;
                    
                    for (i = 0; i < 10; i = i + 1) begin
                        accumulators[i] <= 32'd0;
                    end

                    if (s_axis_tvalid && s_axis_tready) begin
                        pixel_pipe_1 <= s_axis_tdata; // FIX: Capture the very first pixel!
                        bram_addr    <= 11'd1;        // Advance BRAM to next address
                        pixel_count  <= 10'd1;
                        state        <= PROCESS;
                    end
                end

                // --- PHASE 2: PROCESS & 16-WAY PARALLEL INT8 MACs ---
                PROCESS: begin
                    // Stop accepting new data after 784 pixels
                    if (pixel_count < 10'd784) begin
                        s_axis_tready <= 1'b1; 
                    end else begin
                        s_axis_tready <= 1'b0; // Start the 2-cycle pipeline flush
                    end

                    // Run if data is valid OR if we are forcing the pipeline flush
                    if ((s_axis_tvalid && s_axis_tready) || (pixel_count >= 10'd784)) begin
                        
                        // Shift data in, but push 0s during the flush phase
                        if (pixel_count < 10'd784) begin
                            pixel_pipe_1 <= s_axis_tdata;
                            bram_addr    <= bram_addr + 1'b1;
                        end else begin
                            pixel_pipe_1 <= 8'd0; 
                        end
                        
                        pixel_pipe_2 <= pixel_pipe_1;
                        pixel_count  <= pixel_count + 1'b1;

                        // Multiply after 2-cycle latency
                        if (pixel_count >= 10'd2) begin
                            accumulators[0]  <= accumulators[0]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[7:0]));
                            accumulators[1]  <= accumulators[1]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[15:8]));
                            accumulators[2]  <= accumulators[2]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[23:16]));
                            accumulators[3]  <= accumulators[3]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[31:24]));
                            accumulators[4]  <= accumulators[4]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[39:32]));
                            accumulators[5]  <= accumulators[5]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[47:40]));
                            accumulators[6]  <= accumulators[6]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[55:48]));
                            accumulators[7]  <= accumulators[7]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[63:56]));
                            accumulators[8]  <= accumulators[8]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[71:64]));
                            accumulators[9]  <= accumulators[9]  + ($signed(pixel_pipe_2) * $signed(bram_rddata[79:72]));
                        end

                        // Allow 2 extra cycles (784 + 2 = 786) to flush the final pixel into accumulators
                        if (pixel_count == 10'd785) begin
                            s_axis_tready <= 1'b0;
                            pixel_count   <= 10'd0;
                            state         <= SEND_RESULTS;
                        end
                    end
                end

                // --- PHASE 3: SEND_RESULTS ---
                SEND_RESULTS: begin
                    m_axis_tvalid <= 1'b1;
                    m_axis_tdata  <= accumulators[class_count];
                    m_axis_tlast  <= (class_count == 4'd9);

                    if (m_axis_tvalid && m_axis_tready) begin
                        if (class_count < 4'd9) begin
                            class_count <= class_count + 1'b1;
                        end else begin
                            m_axis_tvalid <= 1'b0;
                            m_axis_tlast  <= 1'b0;
                            class_count   <= 4'd0;
                            state         <= IDLE;
                        end
                    end
                end

            endcase
        end
    end

endmodule