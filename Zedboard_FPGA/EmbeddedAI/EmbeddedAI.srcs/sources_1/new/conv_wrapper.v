`timescale 1ns / 1ps

module axis_conv_wrapper (
    input  wire        aclk,
    input  wire        aresetn,

    // AXI-Stream Slave (From DMA MM2S)
    input  wire [31:0] s_axis_tdata,
    input  wire [3:0]  s_axis_tkeep,
    input  wire        s_axis_tvalid,
    input  wire        s_axis_tlast,
    output wire        s_axis_tready,

    // AXI-Stream Master (To DMA S2MM)
    output wire [31:0] m_axis_tdata,
    output wire [3:0]  m_axis_tkeep,
    output wire        m_axis_tvalid,
    output wire        m_axis_tlast,
    input  wire        m_axis_tready,

    // AXI-Lite Slave (From Zynq PS for Dynamic Weights)
    input  wire [5:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    
    // AXI-Lite Read Channels (Tied off; write-only interface)
    input  wire [5:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready
);

    // --- AXI-Lite Write State Machine ---
    reg [15:0] w0, w1, w2, w3, w4, w5, w6, w7, w8;
    
    reg awready, wready, bvalid;
    assign s_axi_awready = awready;
    assign s_axi_wready  = wready;
    assign s_axi_bvalid  = bvalid;
    assign s_axi_bresp   = 2'b00;

    assign s_axi_arready = 1'b1;
    assign s_axi_rdata   = 32'd0;
    assign s_axi_rresp   = 2'b00;
    assign s_axi_rvalid  = 1'b0;

    always @(posedge aclk) begin
        if (!aresetn) begin
            awready <= 1'b0;
            wready  <= 1'b0;
            bvalid  <= 1'b0;
            // Initialize with zeros
            w0 <= 0; w1 <= 0; w2 <= 0;
            w3 <= 0; w4 <= 0; w5 <= 0;
            w6 <= 0; w7 <= 0; w8 <= 0;
        end else begin
            // Handshake logic
            if (s_axi_awvalid && s_axi_wvalid && !awready && !wready) begin
                awready <= 1'b1;
                wready  <= 1'b1;
                bvalid  <= 1'b1;
                
                // Map the 32-bit AXI data into our 16-bit registers based on address offset
                case (s_axi_awaddr[5:2]) 
                    4'd0: w0 <= s_axi_wdata[15:0]; // Offset 0x00
                    4'd1: w1 <= s_axi_wdata[15:0]; // Offset 0x04
                    4'd2: w2 <= s_axi_wdata[15:0]; // Offset 0x08
                    4'd3: w3 <= s_axi_wdata[15:0]; // Offset 0x0C
                    4'd4: w4 <= s_axi_wdata[15:0]; // Offset 0x10
                    4'd5: w5 <= s_axi_wdata[15:0]; // Offset 0x14
                    4'd6: w6 <= s_axi_wdata[15:0]; // Offset 0x18
                    4'd7: w7 <= s_axi_wdata[15:0]; // Offset 0x1C
                    4'd8: w8 <= s_axi_wdata[15:0]; // Offset 0x20
                endcase
            end else begin
                awready <= 1'b0;
                wready  <= 1'b0;
                if (s_axi_bready && bvalid) begin
                    bvalid <= 1'b0;
                end
            end
        end
    end

    wire [15:0] core_m_tdata;
    wire        core_m_tvalid;

    // --- Instantiate the Core ---
    conv3x3_int16 conv_core (
        .clk(aclk),
        .rst_n(aresetn),
        .s_axis_tdata(s_axis_tdata[15:0]),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .w0(w0), .w1(w1), .w2(w2),
        .w3(w3), .w4(w4), .w5(w5),
        .w6(w6), .w7(w7), .w8(w8),
        .m_axis_tdata(core_m_tdata),
        .m_axis_tvalid(core_m_tvalid),
        .m_axis_tready(m_axis_tready)
    );

    // --- 2-Cycle Delay Pipeline ---
    reg [3:0] tkeep_d1, tkeep_d2;
    reg       tlast_d1, tlast_d2;
    reg       tvalid_d1, tvalid_d2;

    always @(posedge aclk) begin
        if (!aresetn) begin
            tkeep_d1 <= 4'b0; tkeep_d2 <= 4'b0;
            tlast_d1 <= 1'b0; tlast_d2 <= 1'b0;
            tvalid_d1 <= 1'b0; tvalid_d2 <= 1'b0;
        end else if (m_axis_tready) begin
            tkeep_d1 <= s_axis_tkeep;
            tkeep_d2 <= tkeep_d1;
            tlast_d1 <= s_axis_tlast;
            tlast_d2 <= tlast_d1;
            tvalid_d1 <= s_axis_tvalid;
            tvalid_d2 <= tvalid_d1;
        end
    end

    // --- Hardware ReLU Activation ---
    wire [15:0] relu_tdata = (core_m_tdata[15] == 1'b1) ? 16'd0 : core_m_tdata;

    // --- Instantiate the Max Pooling Core ---
    wire [15:0] pool_tdata;
    wire        pool_tvalid;

    maxpool2x2_int16 maxpool_core (
        .clk(aclk),
        .rst_n(aresetn),
        .s_axis_tdata(relu_tdata),
        .s_axis_tvalid(tvalid_d2),
        .s_axis_tready(), // Ignored in this feed-forward flow
        .m_axis_tdata(pool_tdata),
        .m_axis_tvalid(pool_tvalid),
        .m_axis_tready(m_axis_tready)
    );

    // Pad the 16-bit Pooled result back to 32-bit for the DMA S2MM channel
    assign m_axis_tdata  = {16'd0, pool_tdata};
    assign m_axis_tkeep  = tkeep_d2;
    assign m_axis_tlast  = 1'b0; // Rely on DMA S2MM_LENGTH to terminate the transfer
    assign m_axis_tvalid = pool_tvalid;

endmodule