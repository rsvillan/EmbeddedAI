`timescale 1ns / 1ps

module conv2_ip_tb;

    localparam DATA_WIDTH  = 32;
    localparam IMG_WIDTH   = 14;
    localparam IMG_HEIGHT  = 14;
    localparam TOTAL_PIX   = IMG_WIDTH * IMG_HEIGHT;
    localparam IN_CHANNELS = 32;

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
    always @(posedge aclk) m_axis_tready <= ~m_axis_tready;

    conv2_ip #(
        .DATA_WIDTH(DATA_WIDTH),
        .IMG_WIDTH(IMG_WIDTH),
        .IMG_HEIGHT(IMG_HEIGHT),
        .IN_CHANNELS(IN_CHANNELS)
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

    integer img [0:IN_CHANNELS-1][0:TOTAL_PIX-1];
    integer kernel [0:IN_CHANNELS-1][0:8];
    integer bias_val;
    reg signed [63:0] expected [0:TOTAL_PIX-1];
    reg signed [63:0] sum64;
    reg [31:0] lo_word;
    reg [63:0] got64;

    integer ch, r, c, dy, dx, ny, nx, out_idx, word_idx, errors;

    task send_word(input signed [31:0] word, input last);
        begin
            s_axis_tdata  <= word;
            s_axis_tvalid <= 1'b1;
            s_axis_tlast  <= last;
            @(posedge aclk);
            while (!s_axis_tready) @(posedge aclk);
        end
    endtask

    initial begin
        bias_val = -17;

        for (ch = 0; ch < IN_CHANNELS; ch = ch + 1) begin
            for (r = 0; r < 9; r = r + 1)
                kernel[ch][r] = ((ch * 7 + r * 13) % 255) - 127;
            for (r = 0; r < TOTAL_PIX; r = r + 1)
                img[ch][r] = ((ch * 101 + r * 37) % 50000);
        end

        // Golden C reference (64-bit)
        for (r = 0; r < IMG_HEIGHT; r = r + 1) begin
            for (c = 0; c < IMG_WIDTH; c = c + 1) begin
                sum64 = bias_val;
                for (ch = 0; ch < IN_CHANNELS; ch = ch + 1) begin
                    for (dy = -1; dy <= 1; dy = dy + 1) begin
                        for (dx = -1; dx <= 1; dx = dx + 1) begin
                            ny = r + dy;
                            nx = c + dx;
                            if (ny >= 0 && ny < IMG_HEIGHT && nx >= 0 && nx < IMG_WIDTH) begin
                                sum64 = sum64 + $signed(img[ch][ny * IMG_WIDTH + nx]) * $signed(kernel[ch][(dy+1)*3 + (dx+1)]);
                            end
                        end
                    end
                end
                expected[r * IMG_WIDTH + c] = (sum64 > 0) ? sum64 : 64'sd0;
            end
        end

        aresetn = 0;
        repeat (5) @(posedge aclk);
        aresetn = 1;
        repeat (2) @(posedge aclk);

        out_idx  = 0;
        word_idx = 0;
        errors   = 0;

        fork
            begin
                send_word(bias_val, 1'b0);
                for (ch = 0; ch < IN_CHANNELS; ch = ch + 1) begin
                    for (r = 0; r < 9; r = r + 1)
                        send_word(kernel[ch][r], 1'b0);
                    for (r = 0; r < TOTAL_PIX; r = r + 1)
                        send_word(img[ch][r], (ch == IN_CHANNELS - 1) && (r == TOTAL_PIX - 1));
                end
                s_axis_tvalid <= 1'b0;
                s_axis_tlast  <= 1'b0;
            end
            begin
                while (out_idx < TOTAL_PIX) begin
                    @(posedge aclk);
                    if (m_axis_tvalid && m_axis_tready) begin
                        if ((word_idx % 2) == 0) begin
                            lo_word = m_axis_tdata;
                            if (m_axis_tlast !== 1'b0) begin
                                $display("TLAST ERROR on low word at pix %0d", out_idx);
                                errors = errors + 1;
                            end
                        end else begin
                            got64 = {m_axis_tdata, lo_word};
                            if ($signed(got64) !== expected[out_idx]) begin
                                $display("MISMATCH at pix %0d: got %0d, expected %0d",
                                         out_idx, $signed(got64), expected[out_idx]);
                                errors = errors + 1;
                            end
                            if ((out_idx == TOTAL_PIX - 1) !== m_axis_tlast) begin
                                $display("TLAST ERROR on high word at pix %0d: m_axis_tlast=%b", out_idx, m_axis_tlast);
                                errors = errors + 1;
                            end
                            out_idx = out_idx + 1;
                        end
                        word_idx = word_idx + 1;
                    end
                end
            end
        join

        if (errors == 0)
            $display("PASS_CONV2: All %0d 64-bit outputs (32 channels) matched golden reference with exact TLAST!", TOTAL_PIX);
        else
            $display("FAIL_CONV2: %0d errors.", errors);

        $finish;
    end

endmodule
