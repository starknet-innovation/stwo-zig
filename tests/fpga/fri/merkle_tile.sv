// Commit writes sibling pairs to device memory; only the tile root crosses
// the host result port. Indices are relative to the owning tree allocation.
module merkle_tile(
    input logic clk, reset, start,
    input logic [3:0] log_rows,
    input logic [5:0] words,
    input logic prefixed,
    input logic [31:0] heap_base,
    input logic capture_enable, capture_ready,
    output logic capture_valid,
    output logic [511:0] capture_data,
    output logic [10:0] capture_addr, // tile-relative 512-bit word
    input logic store_ready,
    output logic store_valid,
    output logic [30:0] store_addr,
    output logic [1:0] store_mask,
    output logic [511:0] store_data,
    input logic [255:0] leaf_seed, parent_seed,
    output logic idle, fault,
    input logic [511:0] data,
    input logic in_valid, out_ready,
    output logic in_ready, out_valid, out_last,
    output logic [255:0] digest
);
    logic active, leaves, first_pass, tagged_domain, finishing;
    logic [31:0] layer_base;
    logic capture;
    logic [255:0] pending_even, pipe_digest;
    logic [5:0] width_words;
    logic [10:0] count, issued, retired;
    wire [31:0] node = layer_base + 32'(retired);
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
    wire capture_leaf = leaves && capture;
    logic capture_held;
    logic [511:0] held_data;
    logic [10:0] held_addr;
    wire ingress_ready = !capture_leaf || !capture_held || capture_ready;
    wire issue_valid = active && issued < count && (!leaves || (in_valid && ingress_ready));
    wire pre_ready = !pre_valid || pipe_ready;
    wire issue = issue_valid && pre_ready;
    // Fall through when memory accepts the current word. One skid slot
    // absorbs an isolated stall without adding a clock to every transfer.
    wire candidate = active && capture_leaf && issued < count && pre_ready && in_valid;
    wire [10:0] candidate_addr = width_words == 32 ? {issued[9:0], !first_pass} : issued;
    assign capture_valid = !reset && (capture_held || candidate);
    assign capture_data = capture_held ? held_data : data;
    assign capture_addr = capture_held ? held_addr : candidate_addr;
    always_ff @(posedge clk) begin
        if (reset) capture_held <= 0;
        else if (ingress_ready) begin
            if (capture_ready) capture_held <= 0;
            if (issue && capture_leaf && (capture_held || !capture_ready)) begin
                capture_held <= 1;
                held_data <= data;
                held_addr <= candidate_addr;
            end
        end
    end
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
    wire root_node = count == 1;
    wire write_beat = root_node || retired[0];
    wire can_retire = first_pass || !write_beat || !store_valid || store_ready;
    wire retire = pipe_valid && can_retire;
    assign idle = !active && !finishing && !out_valid && !fault && !reset;
    assign in_ready = !reset && active && leaves && issued < count && pre_ready && ingress_ready;
    assign out_last = out_valid;
    blake_stream pipe(.clk, .reset, .in_valid(pre_valid), .in_ready(pipe_ready),
        .final_block(!first_pass), .byte_count({55'b0,byte_count}), .data(payload),
        .seed(chain), .out_valid(pipe_valid), .out_ready(can_retire), .digest(pipe_digest));

    // One elastic store beat. A singleton subtree root may occupy either half
    // of a word shared with its neighbouring tile; only its lane is enabled.
    always_ff @(posedge clk) begin
        if (reset) begin
            store_valid <= 0; out_valid <= 0; finishing <= 0;
        end else begin
            if (out_valid && out_ready) out_valid <= 0;
            if (store_ready && store_valid) store_valid <= 0;
            if (finishing && (!store_valid || store_ready) && (!capture_valid || capture_ready)) begin
                finishing <= 0;
                out_valid <= 1;
            end
            if (retire && !first_pass) begin
                if (!write_beat) pending_even <= pipe_digest;
                else begin
                    store_addr <= node[31:1];
                    store_valid <= 1;
                    store_mask <= root_node ? (node[0] ? 2'b10 : 2'b01) : 2'b11;
                    store_data <= root_node ? {pipe_digest,pipe_digest} : {pipe_digest,pending_even};
                    if (root_node) begin
                        finishing <= 1;
                        digest <= pipe_digest;
                    end
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 0; fault <= 0;
        end else if (idle && start) begin
            if ((capture_enable && words != 16 && words != 32) || words == 0 || words > 32 || log_rows > 10 || heap_base < (32'd1 << log_rows) ||
                (heap_base & ((32'd1 << log_rows)-1)) != 0) fault <= 1;
            else begin
                capture <= capture_enable; active <= 1; leaves <= 1; first_pass <= words > 16;
                count <= 11'd1 << log_rows; issued <= 0; retired <= 0;
                current_seed <= leaf_seed; next_seed <= parent_seed;
                layer_base <= heap_base; width_words <= words; tagged_domain <= prefixed;
            end
        end else if (active) begin
            if (issue) issued <= issued + 1;
            if (retire) begin
                if (retired[0]) odd_bank[retired[9:1]] <= pipe_digest;
                else even_bank[retired[9:1]] <= pipe_digest;
                retired <= retired + 1;
                if (retired + 1 == count) begin
                    issued <= 0; retired <= 0; first_pass <= 0;
                    if (!first_pass) begin
                        layer_base <= layer_base >> 1;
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
