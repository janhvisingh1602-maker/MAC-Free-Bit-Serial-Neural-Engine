create_clock -name clk100 -period 10.000 [get_ports clk]
set_false_path -from [get_ports sw0]
