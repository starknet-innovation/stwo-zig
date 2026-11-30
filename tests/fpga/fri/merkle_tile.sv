// Ordered leaf-to-root traversal. Every retired digest is exported for opening
// paths and also written locally; subsequent levels reuse the two child banks.
module merkle_tile(
    input logic clk, reset, start,
    input logic [3:0] log_rows,
    input logic [5:0] words,
    input logic prefixed,
    input logic [255:0] leaf_seed, parent_seed,
    output logic idle, fault,
    input logic [511:0] data,
    input logic in_valid, out_ready,
    output logic in_ready, out_valid, out_last,
    output logic [255:0] digest
);
    logic active, leaves, first_pass, tagged_domain;
    logic [5:0] width_words;
    logic [10:0] count, issued, retired;
    logic [255:0] current_seed, next_seed, even_bank[512], odd_bank[512];
    logic [255:0] even_child, odd_child;
    logic [511:0] external_block;
    logic pre_valid, odd_row;
    wire [8:0] read_addr = leaves ? issued[9:1] : issued[8:0];
    wire continuation = leaves && width_words > 16 && !first_pass;
    wire [255:0] chain = continuation ? (odd_row ? odd_child : even_child) : current_seed;
    wire [7:0] bytes_used = leaves && !first_pass ? {width_words,2'b00} : 8'd64;
    wire [8:0] byte_count = {1'b0,bytes_used} + (tagged_domain ? 9'd64 : 0);
    wire [511:0] payload = leaves ? external_block : {odd_child,even_child};
    wire pipe_ready, pipe_valid;
    wire issue_valid = active && issued < count && (!leaves || in_valid);
    wire pre_ready = !pre_valid || pipe_ready;
    wire issue = issue_valid && pre_ready;
    // Clocked child reads infer block RAM. The register and ingress word
    // advance together and hold while the compression pipeline is stalled.
    always_ff @(posedge clk) begin
        if (reset) pre_valid <= 0;
        else if (pre_ready) pre_valid <= issue_valid;
        if (issue) begin
            even_child <= even_bank[read_addr];
            odd_child <= odd_bank[read_addr];
            external_block <= data;
            odd_row <= issued[0];
        end
    end
    wire retire = pipe_valid && (first_pass || out_ready);
    assign idle = !active && !fault && !reset;
    assign in_ready = !reset && active && leaves && issued < count && pre_ready;
    assign out_valid = pipe_valid && !first_pass;
    assign out_last = out_valid && count == 1;
    blake_stream pipe(.clk, .reset, .in_valid(pre_valid), .in_ready(pipe_ready),
        .final_block(!first_pass), .byte_count({55'b0,byte_count}), .data(payload),
        .seed(chain), .out_valid(pipe_valid), .out_ready(first_pass || out_ready), .digest);

    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 0; fault <= 0;
        end else if (idle && start) begin
            if (words == 0 || words > 32 || log_rows > 10) fault <= 1;
            else begin
                active <= 1; leaves <= 1; first_pass <= words > 16;
                count <= 11'd1 << log_rows; issued <= 0; retired <= 0;
                current_seed <= leaf_seed; next_seed <= parent_seed;
                width_words <= words; tagged_domain <= prefixed;
            end
        end else if (active) begin
            if (issue) issued <= issued + 1;
            if (retire) begin
                if (retired[0]) odd_bank[retired[9:1]] <= digest;
                else even_bank[retired[9:1]] <= digest;
                retired <= retired + 1;
                if (retired + 1 == count) begin
                    issued <= 0; retired <= 0; first_pass <= 0;
                    if (!first_pass) begin
                        current_seed <= next_seed;
                        count <= count >> 1;
                        leaves <= 0;
                        if (count == 1) active <= 0;
                    end
                end
            end
        end
    end
endmodule
