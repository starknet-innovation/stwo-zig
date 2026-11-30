// Twenty globally stalled half-round stages. A block carries its own chaining
// value and length; message permutations become static wiring in each stage.
module blake_stream(
    input logic clk, reset, in_valid, final_block, out_ready,
    input logic [511:0] data,
    input logic [255:0] seed,
    input logic [63:0] byte_count,
    output logic in_ready, out_valid,
    output logic [255:0] digest
);
    localparam logic [31:0] IV[8] = '{32'h6a09e667,32'hbb67ae85,32'h3c6ef372,32'ha54ff53a,
                                      32'h510e527f,32'h9b05688c,32'h1f83d9ab,32'h5be0cd19};
    localparam logic [3:0] SIGMA[10][16] = '{
        '{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        '{14,10,4,8,9,15,13,6,1,12,0,2,11,7,5,3},
        '{11,8,12,0,5,2,15,13,10,14,3,6,7,1,9,4},
        '{7,9,3,1,13,12,11,14,2,6,5,10,4,0,15,8},
        '{9,0,5,7,2,4,10,15,14,1,11,12,6,8,3,13},
        '{2,12,6,10,0,11,8,3,4,13,7,5,15,14,1,9},
        '{12,5,1,15,14,13,4,10,0,7,6,3,9,2,8,11},
        '{13,11,7,14,12,1,3,9,5,0,15,4,8,6,2,10},
        '{6,15,14,9,11,3,0,8,12,2,13,7,1,4,10,5},
        '{10,2,8,4,7,6,1,5,15,11,9,14,3,12,13,0}};
    function automatic logic [31:0] rotr(input logic [31:0] x, input int n);
        return (x >> n) | (x << (32-n));
    endfunction
    function automatic logic [127:0] mix(input logic [31:0] a,b,c,d,x,y);
        a = a+b+x; d = rotr(d^a,16); c = c+d; b = rotr(b^c,12);
        a = a+b+y; d = rotr(d^a,8);  c = c+d; b = rotr(b^c,7);
        return {a,b,c,d};
    endfunction
    localparam DEPTH = 20;
    logic [DEPTH-1:0] valid;
    wire advance = !valid[DEPTH-1] || out_ready;
    assign in_ready = !reset && advance;
    assign out_valid = !reset && valid[DEPTH-1];
    always_ff @(posedge clk) begin
        if (reset) valid <= '0;
        else if (advance) valid <= {valid[DEPTH-2:0], in_valid};
    end

    logic [15:0][31:0] state_at[DEPTH+1], message_at[DEPTH+1];
    logic [255:0] seed_at[DEPTH+1];
    assign state_at[0][7:0] = seed;
    for (genvar i=0; i<8; i++) begin
        assign state_at[0][8+i] = IV[i] ^ (i==4 ? byte_count[31:0] :
            i==5 ? byte_count[63:32] : i==6 ? {32{final_block}} : 32'd0);
    end
    assign message_at[0] = data;
    assign seed_at[0] = seed;
    for (genvar s=0; s<DEPTH; s++) begin : stage
        wire [15:0][31:0] mixed;
        for (genvar i=0; i<4; i++) begin
            localparam D = s%2, B = 4+(i+D)%4, C = 8+(i+2*D)%4, E = 12+(i+3*D)%4;
            assign {mixed[i],mixed[B],mixed[C],mixed[E]} =
                mix(state_at[s][i],state_at[s][B],state_at[s][C],state_at[s][E],
                    message_at[s][SIGMA[s/2][8*D+2*i]],message_at[s][SIGMA[s/2][8*D+2*i+1]]);
        end
        always_ff @(posedge clk) if (advance) begin
            state_at[s+1] <= mixed;
            message_at[s+1] <= message_at[s];
            seed_at[s+1] <= seed_at[s];
        end
    end
    assign digest = seed_at[DEPTH] ^ state_at[DEPTH][7:0] ^ state_at[DEPTH][15:8];
endmodule
