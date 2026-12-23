# Source in Vivado Tcl console, after closing other projects.
set here [file dirname [file normalize [info script]]]
open_project [file join $here PS4.xpr]
set bd [get_files -quiet */ps4_system.bd]
if {[llength $bd] != 1} {error "Original block design not found"}
generate_target all $bd
update_compile_order -fileset sources_1
reset_run synth_1
launch_runs synth_1 -jobs 4
wait_on_run synth_1
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1
open_run impl_1
set out [file join $here local_results]
file mkdir $out
report_utilization -file [file join $out utilization.rpt]
report_timing_summary -file [file join $out timing.rpt]
report_drc -file [file join $out drc.rpt]
report_power -file [file join $out power_estimate.rpt]
write_hw_platform -fixed -include_bit -force -file [file join $out ps4_system.xsa]
