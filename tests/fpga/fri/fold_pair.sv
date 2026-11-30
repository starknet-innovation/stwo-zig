// One FRI line butterfly with an externally selected inverse twiddle.
// All words are canonical M31. A common clock-enable stalls both stages.
package fri_arithmetic;
    typedef logic [30:0] m31;
    typedef logic [1:0][30:0] cm31;
    typedef logic [1:0][1:0][30:0] qm31;
    typedef logic [1:0][1:0][1:0][30:0] om31;
    localparam m31 P = 31'h7fffffff;

    function automatic m31 reduce(input logic [31:0] x);
        return x >= {1'b0,P} ? 31'(x - P) : x[30:0];
    endfunction
    function automatic m31 add(input m31 a, b);
        return reduce({1'b0,a} + {1'b0,b});
    endfunction
    function automatic m31 sub(input m31 a, b);
        return add(a, P - b);
    endfunction
    function automatic m31 mul(input m31 a, b);
        logic [61:0] product;
        logic [31:0] folded;
        product = a * b;
        folded = {1'b0,product[61:31]} + {1'b0,product[30:0]};
`ifdef FRI_COMPARE_REDUCER
        return reduce(folded);
`else
        // A nonzero canonical product is never divisible by P. End-around
        // carry cannot produce P; zero has both product halves zero.
        return folded[30:0] + 31'(folded[31]);
`endif
    endfunction
    function automatic cm31 cadd(input cm31 a, b);
        return {add(a[1],b[1]), add(a[0],b[0])};
    endfunction
    function automatic cm31 csub(input cm31 a, b);
        return {sub(a[1],b[1]), sub(a[0],b[0])};
    endfunction
    function automatic cm31 cmul(input cm31 a, b);
        m31 ac, bd, cross_term;
        ac = mul(a[0],b[0]);
        bd = mul(a[1],b[1]);
        cross_term = mul(add(a[0],a[1]), add(b[0],b[1]));
        return {sub(sub(cross_term, ac), bd), sub(ac, bd)};
    endfunction
    // Multiply by 2+i using only additions and subtractions.
    function automatic cm31 times_r(input cm31 a);
        return {add(a[0],add(a[1],a[1])), sub(add(a[0],a[0]),a[1])};
    endfunction
    function automatic qm31 qadd(input qm31 a, b);
        return {cadd(a[1],b[1]), cadd(a[0],b[0])};
    endfunction
    function automatic qm31 qsub(input qm31 a, b);
        return {csub(a[1],b[1]), csub(a[0],b[0])};
    endfunction
    function automatic qm31 qmul(input qm31 a, b);
        cm31 ac, bd, cross_term;
        ac = cmul(a[0],b[0]);
        bd = cmul(a[1],b[1]);
        cross_term = cmul(cadd(a[0],a[1]), cadd(b[0],b[1]));
        return {csub(csub(cross_term,ac),bd), cadd(ac,times_r(bd))};
    endfunction
    function automatic om31 omul(input om31 a, b);
        qm31 ac, bd, cross_term;
        ac = qmul(a[0],b[0]);
        bd = qmul(a[1],b[1]);
        cross_term = qmul(qadd(a[0],a[1]), qadd(b[0],b[1]));
        return {qsub(qsub(cross_term,ac),bd), qadd(ac,{bd[0],times_r(bd[1])})};
    endfunction
endpackage

module fold_pair #(parameter W = 8)(
    input logic clk, reset, advance, valid,
    input logic [30:0] left[W], right[W], alpha[W], twiddle,
    output logic result_valid,
    output logic [30:0] result[W]
);
    import fri_arithmetic::*;
    logic pending;
    logic [W-1:0][30:0] sums, scaled, challenge, product;
    if (W == 4) assign product = qmul(challenge, scaled);
    else if (W == 8) assign product = omul(challenge, scaled);
    else initial $fatal(1, "unsupported field width");
    always_ff @(posedge clk) begin
        if (reset) begin
            pending <= 0;
            result_valid <= 0;
        end else if (advance) begin
            pending <= valid;
            result_valid <= pending;
            for (int i = 0; i < W; i++) begin
                sums[i] <= add(left[i],right[i]);
                scaled[i] <= mul(sub(left[i],right[i]),twiddle);
                challenge[i] <= alpha[i];
                result[i] <= add(sums[i],product[i]);
            end
        end
    end
endmodule
