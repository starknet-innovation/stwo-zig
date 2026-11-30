// Bounded FRI tile. An initial header gives the row-pair count, level count
// and challenge. Each level consumes packed inverse twiddles. Only level zero
// consumes external row pairs; all intermediate results stay in tile storage.
module fold_stream #(parameter W = 8)(
    input logic aclk, aresetn,
    input logic [64*W-1:0] s_axis_tdata,
    input logic s_axis_tvalid, s_axis_tlast,
    output logic s_axis_tready,
    output logic [32*W-1:0] m_axis_tdata,
    output logic m_axis_tvalid, m_axis_tlast,
    input logic m_axis_tready,
    output logic fault, pair_issued
);
    localparam WORDS = 2*W;
    typedef enum logic [2:0] {HEADER, TWIDDLES, ROWS, DRAIN, FAILED} state_t;
    state_t state;
    logic first_level;
    logic [7:0] count, sent, retired, loaded;
    logic [2:0] levels;
    logic [30:0] alpha[W], left[W], right[W], result[W];
    localparam SLOT_BITS = $clog2(WORDS);
    logic [31*WORDS-1:0] inverse_mem[128/WORDS];
    wire [31*WORDS-1:0] inverse_beat = inverse_mem[sent[6:SLOT_BITS]];
    wire [30:0] inverse = inverse_beat[31*sent[SLOT_BITS-1:0] +: 31];
    wire [31*WORDS-1:0] packed_twiddles;
    for (genvar j=0; j<WORDS; j++)
        assign packed_twiddles[31*j +: 31] = s_axis_tdata[32*j +: 31];
    // Opposite banks supply adjacent children concurrently. Writes trail
    // consumed addresses and finish before the next level header is accepted.
    logic [31*W-1:0] even_bank[64], odd_bank[64];
    logic [31*W-1:0] packed_result;
    logic valid_result;
    wire final_level = levels == 1;
    wire advance = !final_level || !valid_result || m_axis_tready;
    assign s_axis_tready = aresetn && (state == HEADER || state == TWIDDLES ||
                                       (state == ROWS && first_level && advance));
    wire accept = s_axis_tvalid && s_axis_tready;
    wire issue = state == ROWS && (!first_level || s_axis_tvalid);
    assign pair_issued = issue && advance && aresetn;
    wire complete = retired + 1 == count;
    wire last_twiddle = {1'b0,loaded} + 9'(WORDS) >= {1'b0,count};
    wire expected_last = final_level && ((state == ROWS && sent + 1 == count) ||
                                           (state == TWIDDLES && !first_level && last_twiddle));
    assign fault = state == FAILED;
    assign m_axis_tvalid = aresetn && !fault && valid_result && final_level;
    assign m_axis_tlast = m_axis_tvalid && complete;
    for (genvar i=0; i<W; i++) begin
        assign left[i] = first_level ? s_axis_tdata[32*i +: 31] : even_bank[sent[5:0]][31*i +: 31];
        assign right[i] = first_level ? s_axis_tdata[32*(W+i) +: 31] : odd_bank[sent[5:0]][31*i +: 31];
        assign packed_result[31*i +: 31] = result[i];
        assign m_axis_tdata[32*i +: 32] = {1'b0,result[i]};
    end
    fold_pair #(W) pair(.clk(aclk), .reset(!aresetn), .advance, .valid(issue),
        .left, .right, .alpha, .twiddle(inverse), .result_valid(valid_result), .result);

    wire [31:0] geometry = s_axis_tdata[32*W +: 32];
    wire [7:0] header_count = geometry[7:0];
    wire [2:0] header_levels = geometry[10:8];
    wire bad_geometry = geometry[31:11] != 0 || header_count == 0 || header_count > 128 ||
        (header_count & (header_count-1)) != 0 || header_levels == 0 || header_levels > 4 ||
        ((9'd2 * 9'(header_count)) >> header_levels) == 0;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            state <= HEADER;
            first_level <= 1;
            levels <= 0;
        end else begin
            if (accept && state == HEADER) begin
                for (int i=0; i<W; i++) alpha[i] <= s_axis_tdata[32*i +: 31];
                loaded <= 0;
                sent <= 0;
                retired <= 0;
                if (first_level) begin
                    count <= header_count;
                    levels <= header_levels;
                end
                state <= TWIDDLES;
            end
            if (accept && state == TWIDDLES) begin
                inverse_mem[loaded[6:SLOT_BITS]] <= packed_twiddles;
                loaded <= loaded + 8'(WORDS);
                if (last_twiddle) state <= ROWS;
            end
            if (pair_issued) begin
                sent <= sent + 1;
                if (sent + 1 == count) state <= DRAIN;
            end
            if (advance && valid_result && !fault) begin
                if (!final_level) begin
                    if (retired[0]) odd_bank[retired[6:1]] <= packed_result;
                    else even_bank[retired[6:1]] <= packed_result;
                end
                retired <= retired + 1;
                if (complete) begin
                    state <= HEADER;
                    first_level <= final_level;
                    levels <= levels - 1;
                    count <= count >> 1;
                end
            end
            if (accept && (s_axis_tlast != expected_last ||
                (state == HEADER && (first_level ? bad_geometry : geometry != 0)))) state <= FAILED;
        end
    end
endmodule
