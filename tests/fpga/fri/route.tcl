# Vivado batch, out-of-context. Each output directory belongs to one run.
proc route_tile {args} {
    if {[llength $args] != 5} {error "expected TOP WIDTH PART PERIOD_NS OUTPUT_DIR"}
    lassign $args top width part period out
    if {![regexp {^[0-9]+(\.[0-9]+)?$} $period] || $period <= 0} {
        error "clock period must be a positive decimal number of ns"
    }
    set generic {}
    switch -- $top {
        fold_stream {
            if {$width ni {4 8}} {error "fold width must be 4 or 8"}
            set sources {fold_pair.sv fold_stream.sv}
            set port aclk
            set generic [list -generic W=$width]
        }
        merkle_tile {
            if {$width ne "-"} {error "use - for the fixed Merkle width"}
            set sources {blake_stream.sv merkle_tile.sv}
            set port clk
        }
        merkle_gather {
            if {$width ne "-"} {error "use - for the fixed gather width"}
            set sources {merkle_gather.sv}
            set port clk
        }
        default {error "top must be fold_stream, merkle_tile or merkle_gather"}
    }
    if {[file exists $out]} {error "output directory already exists: $out"}
    file mkdir $out
    set src [file dirname [file normalize [info script]]]
    foreach f $sources {read_verilog -sv [file join $src $f]}
    set xdc [file join $out tile.xdc]
    set fd [open $xdc w]
    puts $fd [format {create_clock -name tile_clk -period %s [get_ports %s]} $period $port]
    close $fd
    read_xdc $xdc
    synth_design -top $top -part $part -mode out_of_context {*}$generic
    opt_design
    place_design
    phys_opt_design
    route_design
    report_route_status -file [file join $out route.rpt]
    report_timing_summary -report_unconstrained -file [file join $out timing.rpt]
    report_utilization -file [file join $out utilization.rpt]
    write_checkpoint [file join $out routed.dcp]
    if {![report_route_status -boolean_check ROUTED_FULLY] ||
        [report_route_status -boolean_check ERRORS_IN_ROUTES]} {error "incomplete or erroneous routing"}
    set clock [get_clocks tile_clk]
    foreach delay {max min} {
        set path [get_timing_paths -from $clock -to $clock -delay_type $delay -max_paths 1]
        if {[llength $path] != 1} {error "missing internal $delay timing path"}
        set slack($delay) [get_property SLACK $path]
        if {![regexp {^-?[0-9]+(\.[0-9]+)?$} $slack($delay)] || $slack($delay) < 0} {
            error "internal $delay slack did not close: $slack($delay) ns"
        }
    }
    puts "OOC PASS tool=[version -short] top=$top width=$width part=$part period_ns=$period setup_ns=$slack(max) hold_ns=$slack(min)"
}
if {[catch {route_tile {*}$argv} message]} {
    puts stderr $message
    exit 1
}
