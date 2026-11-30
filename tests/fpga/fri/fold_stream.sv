// AXI4-Stream, two full input beats per pair. Reset starts a new frame.
// Beat 0: left then right, one little-endian 32-bit word per coordinate.
// Beat 1: alpha then one inverse twiddle. TLAST on beat 1 marks batch end.
module fold_stream #(parameter W = 8)(
    input logic aclk, aresetn,
    input logic [511:0] s_axis_tdata,
    input logic s_axis_tvalid, s_axis_tlast,
    output logic s_axis_tready,
    output logic [255:0] m_axis_tdata,
    output logic m_axis_tvalid, m_axis_tlast,
    input logic m_axis_tready
);
    logic [30:0] left[W], right[W], alpha[W], result[W];
    logic second, pending_last;
    wire advance = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = aresetn && (!second || advance);
    wire accept = s_axis_tvalid && s_axis_tready;
    for (genvar i = 0; i < W; i++) begin
        assign alpha[i] = s_axis_tdata[32*i +: 31];
        assign m_axis_tdata[32*i +: 32] = {1'b0,result[i]};
    end
    if (W == 4) assign m_axis_tdata[255:128] = 0;
    fold_pair #(W) pair(.clk(aclk), .reset(!aresetn), .advance(advance),
        .valid(second && accept), .left, .right, .alpha,
        .twiddle(s_axis_tdata[32*W +: 31]), .result_valid(m_axis_tvalid), .result);
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            second <= 0;
            pending_last <= 0;
            m_axis_tlast <= 0;
        end else begin
            if (accept) begin
                second <= !second;
                if (!second) for (int i=0; i<W; i++) begin
                    left[i] <= s_axis_tdata[32*i +: 31];
                    right[i] <= s_axis_tdata[32*(W+i) +: 31];
                end
            end
            if (advance) begin
                pending_last <= second && accept && s_axis_tlast;
                m_axis_tlast <= pending_last;
            end
        end
    end
endmodule
