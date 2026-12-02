// Ordered split-phase reads of a 512-bit external memory, relative to the tree
// allocation. Adjacent requests for the same word share the first response.
// The shell must quiesce outstanding memory requests before resetting the unit.
module merkle_gather(
    input logic clk, reset, start,
    input logic [4:0] tree_log, level_log,
    input logic [31:0] nindices, index_value,
    input logic index_valid, mem_ready, response_valid, out_ready,
    input logic [511:0] response_data,
    output logic idle, fault, index_ready, mem_valid, response_ready, out_valid, out_last,
    output logic [30:0] mem_addr,
    output logic [255:0] digest
);
    logic active, have_previous;
    logic [31:0] width, remaining_in, remaining_out;
    logic [30:0] previous_addr;
    logic [511:0] cached;
    logic [1:0] tags[16]; // needs a new word, upper/lower digest
    logic [3:0] head, tail;
    logic [4:0] used;
    wire [31:0] node = width + index_value;
    assign mem_addr = node[31:1];
    wire fresh = !have_previous || mem_addr != previous_addr;
    wire [1:0] tag = tags[head];
    wire [511:0] word_data = tag[1] ? response_data : cached;
    assign digest = tag[0] ? word_data[511:256] : word_data[255:0];
    assign out_valid = !reset && active && !fault && used!=0 && (!tag[1] || response_valid);
    assign out_last = out_valid && remaining_out==1;
    assign response_ready = !reset && active && !fault && used!=0 && tag[1] && out_ready;
    wire pop = out_valid && out_ready;
    wire room = !reset && active && !fault && remaining_in!=0 && (used<16 || pop);
    wire legal = index_value < width;
    assign mem_valid = room && index_valid && legal && fresh;
    assign index_ready = room && (!legal || !fresh || mem_ready);
    wire push = index_ready && index_valid;
    assign idle = !reset && !active && !fault;
    always_ff @(posedge clk) begin
        if (reset) begin
            active <= 0; fault <= 0;
        end else if (idle && start) begin
            if (tree_log>30 || level_log>tree_log || nindices==0) fault <= 1;
            else begin
                active <= 1; have_previous <= 0; used <= 0; head <= 0; tail <= 0;
                width <= 32'd1 << level_log;
                remaining_in <= nindices; remaining_out <= nindices;
            end
        end else if (active && !fault) begin
            if (push && !legal) fault <= 1;
            if (push && legal) begin
                tags[tail] <= {fresh,node[0]};
                tail <= tail+1; remaining_in <= remaining_in-1;
                previous_addr <= mem_addr; have_previous <= 1;
            end
            if (pop) begin
                if (tag[1]) cached <= response_data;
                head <= head+1; remaining_out <= remaining_out-1;
                if (remaining_out==1) active <= 0;
            end
            case ({push,pop})
                2'b10: used <= used+1;
                2'b01: used <= used-1;
                default: ;
            endcase
        end
    end
endmodule
