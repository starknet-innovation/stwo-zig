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
    // Command sidebands sampled on first header. Address unit is one pair.
    input logic replay_enable,
    input logic [31:0] replay_base,
    output logic read_valid,
    input logic read_ready,
    output logic [31:0] read_base,
    output logic [7:0] read_count,
    input logic [64*W-1:0] read_data,
    input logic read_data_valid, read_last,
    output logic read_data_ready,
    output logic fault,
    output logic [1:0] pair_issued
);
    localparam WORDS = 2*W;
    typedef enum logic [1:0] {HEADER, TWIDDLES, ROWS, FAILED} state_t;
    state_t state;
    logic [7:0] first_count, loaded, sent, primary_index, retired;
    logic [2:0] levels;
    logic [1:0] setup_level;
    logic second_pass;
    logic [31*W-1:0] challenges[4], even_bank[32], odd_bank[32], held_left;
    wire [7:0] count = second_pass ? first_count >> 2 : first_count;
    wire paired = second_pass ? levels == 4 : levels >= 2;
    wire final_pass = second_pass || levels <= 2;
    wire [7:0] outputs = paired ? count >> 1 : count;
    wire done = retired + 1 == outputs;
    logic first_valid, second_valid;
    wire selected_valid = paired ? second_valid : first_valid;
    assign fault = state == FAILED;
    assign m_axis_tvalid = aresetn && state == ROWS && final_pass && selected_valid;
    assign m_axis_tlast = m_axis_tvalid && done;
    logic replay, request_pending;
    assign read_valid = aresetn && state != FAILED && request_pending;
    assign read_count = first_count;
    wire local_rows = state == ROWS && !second_pass && replay;
    wire row_valid = local_rows ? read_data_valid && !request_pending : s_axis_tvalid;
    wire [64*W-1:0] ingress = local_rows ? read_data : s_axis_tdata;
    wire advance = !m_axis_tvalid || m_axis_tready;
    assign s_axis_tready = aresetn && (state == HEADER || state == TWIDDLES ||
        (state == ROWS && !second_pass && !replay && sent < count && advance));
    assign read_data_ready = aresetn && local_rows && !request_pending && sent < count && advance;
    wire accept = s_axis_tvalid && s_axis_tready;
    wire issue_first = state == ROWS && sent < count && (second_pass || row_valid);
    wire issue_second = state == ROWS && paired && first_valid && primary_index[0];
    assign pair_issued = (aresetn && advance) ? 2'(issue_first) + 2'(issue_second) : 0;

    wire [31*WORDS-1:0] packed_input;
    for (genvar j=0; j<WORDS; j++)
        assign packed_input[31*j +: 31] = ingress[32*j +: 31];
    wire [30:0] inverse[4];
    for (genvar k=0; k<4; k++) begin : twiddles
        localparam DEPTH = ((128 >> k) + WORDS-1) / WORDS;
        logic [31*WORDS-1:0] mem[DEPTH];
        wire [7:0] address = k%2 == 0 ? sent : primary_index >> 1;
        wire [31*WORDS-1:0] beat = mem[(int'(address)/WORDS)%DEPTH];
        assign inverse[k] = beat[31*address[$clog2(WORDS)-1:0] +: 31];
        always_ff @(posedge aclk)
            if (accept && state == TWIDDLES && setup_level == k)
                mem[(int'(loaded)/WORDS)%DEPTH] <= packed_input;
    end

    logic [30:0] left[W], right[W], a0[W], a1[W], first[W], second[W], sibling[W];
    wire [31*W-1:0] primary_result, selected;
    for (genvar j=0; j<W; j++) begin
        assign left[j] = second_pass ? even_bank[sent[4:0]][31*j +: 31] : packed_input[31*j +: 31];
        assign right[j] = second_pass ? odd_bank[sent[4:0]][31*j +: 31] : packed_input[31*(W+j) +: 31];
        assign a0[j] = challenges[second_pass ? 2 : 0][31*j +: 31];
        assign a1[j] = challenges[second_pass ? 3 : 1][31*j +: 31];
        assign sibling[j] = held_left[31*j +: 31];
        assign primary_result[31*j +: 31] = first[j];
        assign selected[31*j +: 31] = paired ? second[j] : first[j];
        assign m_axis_tdata[32*j +: 32] = {1'b0,selected[31*j +: 31]};
    end
    fold_pair #(W) lane0(.clk(aclk), .reset(!aresetn), .advance, .valid(issue_first),
        .left, .right, .alpha(a0), .twiddle(second_pass ? inverse[2] : inverse[0]),
        .result_valid(first_valid), .result(first));
    fold_pair #(W) lane1(.clk(aclk), .reset(!aresetn), .advance, .valid(issue_second),
        .left(sibling), .right(first), .alpha(a1), .twiddle(second_pass ? inverse[3] : inverse[1]),
        .result_valid(second_valid), .result(second));

    wire [31:0] geometry = s_axis_tdata[32*W +: 32];
    wire [7:0] header_count = geometry[7:0];
    wire [2:0] header_levels = geometry[10:8];
    wire bad_geometry = geometry[31:11] != 0 || header_count == 0 || header_count > 128 ||
        (header_count & (header_count-1)) != 0 || header_levels == 0 || header_levels > 4 ||
        ((9'd2 * 9'(header_count)) >> header_levels) == 0;
    wire expected_last = state == ROWS && sent + 1 == first_count;
    always_ff @(posedge aclk) begin
        if (!aresetn) begin
            state <= HEADER; request_pending <= 0; replay <= 0;
            setup_level <= 0;
        end else begin
            if (read_valid && read_ready) request_pending <= 0;
            if (accept && state == HEADER) begin
                challenges[setup_level] <= packed_input[0 +: 31*W];
                if (setup_level == 0) begin
                    replay <= replay_enable;
                    request_pending <= replay_enable;
                    read_base <= replay_base;
                    first_count <= header_count;
                    levels <= header_levels;
                end
                loaded <= 0;
                state <= TWIDDLES;
            end
            if (accept && state == TWIDDLES) begin
                loaded <= loaded + 8'(WORDS);
                if (9'(loaded) + 9'(WORDS) >= 9'(first_count >> setup_level)) begin
                    if (3'(setup_level)+1 == levels) begin
                        state <= ROWS;
                        second_pass <= 0;
                        sent <= 0; primary_index <= 0; retired <= 0;
                    end else begin
                        setup_level <= setup_level + 1;
                        state <= HEADER;
                    end
                end
            end
            if (state == ROWS && advance) begin
                if (issue_first) sent <= sent + 1;
                if (first_valid) begin
                    primary_index <= primary_index + 1;
                    if (!primary_index[0]) held_left <= primary_result;
                end
                if (selected_valid) begin
                    if (!final_pass) begin
                        if (retired[0]) odd_bank[retired[5:1]] <= selected;
                        else even_bank[retired[5:1]] <= selected;
                    end
                    retired <= retired + 1;
                    if (done) begin
                        if (final_pass) begin
                            state <= HEADER; setup_level <= 0;
                        end else begin
                            second_pass <= 1;
                            sent <= 0; primary_index <= 0; retired <= 0;
                        end
                    end
                end
            end
            if (read_data_valid && read_data_ready && read_last != expected_last) state <= FAILED;
            if (accept && (s_axis_tlast != expected_last ||
                (state == HEADER && (setup_level == 0 ? bad_geometry : geometry != 0)))) state <= FAILED;
        end
    end
endmodule
