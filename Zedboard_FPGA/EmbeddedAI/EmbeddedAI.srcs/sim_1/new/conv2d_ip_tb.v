`timescale 1ns / 1ps

module conv2d_ip_tb;

    localparam DATA_WIDTH = 32;
    localparam IMG_WIDTH  = 28;
    localparam IMG_HEIGHT = 28;
    localparam TOTAL_PIX  = IMG_WIDTH * IMG_HEIGHT;

    reg                   aclk = 0;
    reg                   aresetn = 0;
    reg  [DATA_WIDTH-1:0] s_axis_tdata = 0;
    reg  [3:0]            s_axis_tkeep = 4'hF;
    reg                   s_axis_tvalid = 0;
    wire                  s_axis_tready;
    reg                   s_axis_tlast = 0;

    wire [DATA_WIDTH-1:0] m_axis_tdata;
    wire [3:0]            m_axis_tkeep;
    wire                  m_axis_tvalid;
    reg                   m_axis_tready = 1;
    wire                  m_axis_tlast;

    always #5 aclk = ~aclk;

    conv2d_ip #(
        .DATA_WIDTH(DATA_WIDTH),
        .IMG_WIDTH(IMG_WIDTH),
        .IMG_HEIGHT(IMG_HEIGHT)
    ) dut (
        .aclk(aclk),
        .aresetn(aresetn),
        .s_axis_tdata(s_axis_tdata),
        .s_axis_tkeep(s_axis_tkeep),
        .s_axis_tvalid(s_axis_tvalid),
        .s_axis_tready(s_axis_tready),
        .s_axis_tlast(s_axis_tlast),
        .m_axis_tdata(m_axis_tdata),
        .m_axis_tkeep(m_axis_tkeep),
        .m_axis_tvalid(m_axis_tvalid),
        .m_axis_tready(m_axis_tready),
        .m_axis_tlast(m_axis_tlast)
    );

    integer img [0:TOTAL_PIX-1];
    integer kernel [0:8];
    integer bias_val;
    integer expected [0:TOTAL_PIX-1];

    integer r, c, dy, dx, ny, nx, sum, out_idx, errors;

    task send_word(input signed [31:0] word, input last);
        begin
            s_axis_tdata  <= word;
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= last;
            @(posedge aclk);
            while (!s_axis_tready) @(posedge aclk);
            s_axis_tvalid <= 1'b0;
            s_axis_tlast  <= 1'b0;
        end
    endtask

    initial begin
        // Edge detection kernel + bias
        kernel[0] = -1; kernel[1] = 0; kernel[2] = 1;
        kernel[3] = -2; kernel[4] = 0; kernel[5] = 2;
        kernel[6] = -1; kernel[7] = 0; kernel[8] = 1;
        bias_val  = 5;

        // Test pattern: left half = 50, right half = 200
        for (r = 0; r < IMG_HEIGHT; r = r + 1) begin
            for (c = 0; c < IMG_WIDTH; c = c + 1) begin
                img[r * IMG_WIDTH + c] = (c < IMG_WIDTH/2) ? 50 : 200;
            end
        end

        // Compute software golden reference (same as cpu_inference.c)
        for (r = 0; r < IMG_HEIGHT; r = r + 1) begin
            for (c = 0; c < IMG_WIDTH; c = c + 1) begin
                sum = bias_val;
                for (dy = -1; dy <= 1; dy = dy + 1) begin
                    for (dx = -1; dx <= 1; dx = dx + 1) begin
                        ny = r + dy;
                        nx = c + dx;
                        if (ny >= 0 && ny < IMG_HEIGHT && nx >= 0 && nx < IMG_WIDTH) begin
                            sum = sum + img[ny * IMG_WIDTH + nx] * kernel[(dy+1)*3 + (dx+1)];
                        end
                    end
                end
                expected[r * IMG_WIDTH + c] = (sum > 0) ? sum : 0;
            end
        end

        aresetn = 0;
        repeat (5) @(posedge aclk);
        aresetn = 1;
        repeat (2) @(posedge aclk);

        out_idx = 0;
        errors  = 0;

        // Fork output checker in parallel
        fork
            begin
                // Send 10-word header
                for (r = 0; r < 9; r = r + 1) send_word(kernel[r], 1'b0);
                send_word(bias_val, 1'b0);

                // Send 784 pixels
                for (r = 0; r < TOTAL_PIX; r = r + 1) begin
                    send_word(img[r], (r == TOTAL_PIX - 1));
                end
            end
            begin
                while (out_idx < TOTAL_PIX) begin
                    @(posedge aclk);
                    if (m_axis_tvalid && m_axis_tready) begin
                        if ($signed(m_axis_tdata) !== expected[out_idx]) begin
                            $display("MISMATCH at idx %0d: got %0d, expected %0d",
                                     out_idx, $signed(m_axis_tdata), expected[out_idx]);
                            errors = errors + 1;
                        end
                        if ((out_idx == TOTAL_PIX - 1) !== m_axis_tlast) begin
                            $display("TLAST ERROR at idx %0d: m_axis_tlast=%b", out_idx, m_axis_tlast);
                            errors = errors + 1;
                        end
                        out_idx = out_idx + 1;
                    end
                end
            end
        join

        if (errors == 0)
            $display("PASS: All %0d pixels matched golden C reference with exact TLAST!", TOTAL_PIX);
        else
            $display("FAIL: %0d errors detected.", errors);

        $finish;
    end

endmodule
