// BLAKE2s-256 compression. A request streams little-endian 64-byte blocks
// plus the cumulative byte count. The first block uses the supplied domain
// seed. Subsequent blocks use local chaining state; only final digests retire.
module blake_stream(
    input logic clk, reset, in_valid, first_block, final_block, out_ready,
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
    logic [3:0] round_id;
    logic busy, last;
    logic [15:0][31:0] message, v, mid, next_v;
    logic [7:0][31:0] chain;
    assign digest = chain;
    assign in_ready = !reset && !busy && (!out_valid || out_ready);
    for (genvar i=0; i<4; i++) begin
        assign {mid[i], mid[i+4], mid[i+8], mid[i+12]} =
            mix(v[i],v[i+4],v[i+8],v[i+12],message[SIGMA[round_id][2*i]],message[SIGMA[round_id][2*i+1]]);
        localparam B=4+(i+1)%4, C=8+(i+2)%4, D=12+(i+3)%4;
        assign {next_v[i],next_v[B],next_v[C],next_v[D]} =
            mix(mid[i],mid[B],mid[C],mid[D],message[SIGMA[round_id][8+2*i]],message[SIGMA[round_id][9+2*i]]);
    end
    always_ff @(posedge clk) begin
        if (reset) begin
            busy <= 0; out_valid <= 0; round_id <= 0;
        end else begin
            if (out_ready) out_valid <= 0;
            if (in_ready && in_valid) begin
                v[7:0] <= first_block ? seed : chain;
                if (first_block) chain <= seed;
                for (int i=0; i<8; i++) begin
                    case (i)
                        4: v[8+i] <= IV[i] ^ byte_count[31:0];
                        5: v[8+i] <= IV[i] ^ byte_count[63:32];
                        6: v[8+i] <= IV[i] ^ {32{final_block}};
                        default: v[8+i] <= IV[i];
                    endcase
                end
                message <= data; busy <= 1; last <= final_block; round_id <= 0;
            end else if (busy) begin
                v <= next_v;
                if (round_id == 9) begin
                    for (int i=0; i<8; i++) chain[i] <= chain[i] ^ next_v[i] ^ next_v[8+i];
                    busy <= 0; out_valid <= last;
                end else round_id <= round_id + 1;
            end
        end
    end
endmodule
