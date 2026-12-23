# Run in Vivado Tcl Console after saving and closing the currently open project.
set root [file dirname [file normalize [info script]]]
if {[llength [get_projects -quiet]]} {
    error "Save and close the current project first (close_project)."
}
set project_dir [file join $root "module_sim_[clock seconds]"]
create_project ps4_check $project_dir -part xc7z020clg484-1
foreach f {bram_serializer.v pe_array.v precision_controller.v activation_argmax.v demo_interface.v} {
    add_files -norecurse [file normalize [file join $root .. .. rtl $f]]
}
add_files -fileset sim_1 -norecurse [file join $root tb tb_module_compare.sv]
set_property top tb_module_compare [get_filesets sim_1]
update_compile_order -fileset sim_1
launch_simulation -simset sim_1 -mode behavioral
run all
close_sim -force
set trace [file join $project_dir ps4_check.sim sim_1 behav xsim module_trace.txt]
if {![file exists $trace]} {
    error "Trace not found at $trace. Check the XSim log and working directory."
}
file copy -force $trace [file join $root module_trace.txt]
puts "Trace saved to [file join $root module_trace.txt]"
close_project
