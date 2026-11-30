module replay #(parameter W = 8);
    bit clk, reset, advance, valid;
    logic [30:0] left[W], right[W], alpha[W], twiddle, result[W];
    logic result_valid;
    fold_pair #(W) dut(.*);
    logic [30:0] expected[W], pending[W], answer[W];
    bit expected_valid, pending_valid;
    int fd, cycles, accepted, checked;
    string path;

    task automatic word(output logic [30:0] value);
        if ($fscanf(fd, "%h", value) != 1) $fatal(1, "incomplete vector");
    endtask

    initial begin
        if (!$value$plusargs("vectors=%s", path)) $fatal;
        fd = $fopen(path, "r");
        if (fd == 0) $fatal;
        while (checked < 4096) begin
            reset = cycles == 0;
            advance = cycles % 7 != 2;
            valid = accepted < 4096 && cycles % 5 != 1;
            if (advance && valid && !reset) begin
                word(twiddle);
                foreach (left[k]) word(left[k]);
                foreach (right[k]) word(right[k]);
                foreach (alpha[k]) word(alpha[k]);
                foreach (answer[k]) word(answer[k]);
                accepted++;
            end
            if (reset) begin
                pending_valid = 0;
                expected_valid = 0;
            end else if (advance) begin
                expected_valid = pending_valid;
                expected = pending;
                pending_valid = valid;
                pending = answer;
            end
            #1; clk = 1; #1;
            if (result_valid !== expected_valid) $fatal(1, "valid cycle %d", cycles);
            if (result_valid) foreach (result[k])
                if (result[k] !== expected[k]) $fatal(1, "cycle %d limb %d", cycles, k);
            if (advance && expected_valid) checked++;
            clk = 0;
            cycles++;
        end
        $display("PASS %d independent width-%d fold pairs", checked, W);
        $finish;
    end
endmodule
