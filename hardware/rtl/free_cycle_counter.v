`timescale 1ns / 1ps
/*
 * Free-running 32-bit PL clock cycle counter for accurate FPGA DPU
 * hardware execution-time measurement via AXI-Lite cycle_count register.
 */
module free_cycle_counter (
    input  wire        clk,
    input  wire        rst_n,
    output reg  [31:0] count_out
);
    always @(posedge clk) begin
        if (!rst_n) begin
            count_out <= 32'd0;
        end else begin
            count_out <= count_out + 32'd1;
        end
    end
endmodule
