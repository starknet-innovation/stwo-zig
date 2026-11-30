// Ordered leaf-to-root traversal. Every retired digest is exported for opening
// paths and also written locally; subsequent levels reuse the two child banks.
module merkle_tile(
    input logic clk, reset, start,
    input logic [2:0] log_rows,
    input logic [5:0] words,
    input logic prefixed,
    input logic [255:0] leaf_seed, parent_seed,
    output logic idle, fault,
    input logic [511:0] data,
    input logic in_valid, out_ready,
    output logic in_ready, out_valid, out_last,
    output logic [255:0] digest
);
    logic active, leaves, second, tagged_domain;
    logic [5:0] width_words;
    logic [7:0] count, issued, retired;
    logic [255:0] current_seed, next_seed, even_bank[64], odd_bank[64];
    logic [3:0] pending, lane_ready, lane_valid;
    logic [255:0] result[4];
    wire [1:0] writer = issued[1:0], reader = retired[1:0];
    assign idle = !active && !fault && !reset;
    assign out_valid = active && lane_valid[reader] && !reset;
    assign out_last = out_valid && count == 1;
    assign digest = result[reader];
    wire take = out_valid && out_ready;
    wire space = !pending[writer] || lane_ready[writer];
    wire room = active && !reset && issued < count && space;
    assign in_ready = room && leaves;
    wire enqueue = room && (!leaves || in_valid);
    wire final_block = !leaves || width_words <= 16 || second;
    wire [7:0] bytes_used = leaves && final_block ? {width_words,2'b00} : 8'd64;
    wire [8:0] byte_count = {1'b0,bytes_used} + (tagged_domain ? 9'd64 : 0);
    wire [511:0] payload = leaves ? data : {odd_bank[issued[5:0]],even_bank[issued[5:0]]};

    for (genvar i=0; i<4; i++) begin : lanes
        logic [511:0] block_data;
        logic first_block, last_block;
        logic [8:0] length;
        // A one-block queue lets the next lane start while this lane chains
        // its second block. Round-robin retirement preserves leaf order.
        always_ff @(posedge clk) begin
            if (reset) pending[i] <= 0;
            else if (enqueue && writer == 2'(i)) begin
                pending[i] <= 1;
                block_data <= payload;
                first_block <= !second;
                last_block <= final_block;
                length <= byte_count;
            end else if (lane_ready[i]) pending[i] <= 0;
        end
        blake_stream lane(.clk, .reset, .in_valid(pending[i]), .in_ready(lane_ready[i]),
            .first_block, .final_block(last_block), .byte_count({55'b0,length}),
            .data(block_data), .seed(current_seed), .out_valid(lane_valid[i]),
            .out_ready(take && reader == 2'(i)), .digest(result[i]));
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 0; fault <= 0;
        end else if (idle && start) begin
            if (words == 0 || words > 32) fault <= 1;
            else begin
                active <= 1; leaves <= 1; second <= 0;
                count <= 8'd1 << log_rows; issued <= 0; retired <= 0;
                current_seed <= leaf_seed; next_seed <= parent_seed;
                width_words <= words; tagged_domain <= prefixed;
            end
        end else if (active) begin
            if (enqueue) begin
                second <= !final_block;
                if (final_block) issued <= issued + 1;
            end
            if (take) begin
                if (retired[0]) odd_bank[retired[6:1]] <= digest;
                else even_bank[retired[6:1]] <= digest;
                retired <= retired + 1;
                if (retired + 1 == count) begin
                    current_seed <= next_seed;
                    count <= count >> 1; issued <= 0; retired <= 0;
                    leaves <= 0;
                    if (count == 1) active <= 0;
                end
            end
        end
    end
endmodule
