"""Live PS4 ZedBoard dashboard, using the existing UART command interface."""
import csv
import re
import time
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime

RESULT = re.compile(r"Sample=(\d+)\s+label=(\d+)\s+mode=(4|8)\s+pred=(-?\d+)\s+cycles=(\d+)")
EXPECTED = re.compile(r"Expected pred=(-?\d+)\s+skip cycles=(\d+);\s*mismatches=(\d+)")
COUNTER = re.compile(r"PL correct=(\d+)\s+total=(\d+)")
COMPARE = re.compile(r"Comparison:\s*(PASS|FAIL)")
CLOCK_MHZ = 100
FIELDS = ["timestamp", "sample", "label", "mode", "prediction", "cycles",
          "latency_us", "skip_setting", "expected_prediction", "reference_skip_cycles",
          "mismatches", "comparison", "correct", "total"]

def parse_line(line):
    for key, pattern in (("result", RESULT), ("expected", EXPECTED),
                         ("counter", COUNTER), ("comparison", COMPARE)):
        match = pattern.search(line)
        if match:
            return key, match.groups()
    return None, ()

class Dashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PS4 | ZedBoard neural accelerator")
        self.geometry("1120x760")
        self.minsize(850, 640)
        self.configure(bg="#edf2f7")
        self.ser = None
        self.buffer = ""
        self.pending = None
        self.deadline = 0
        self.ready_at = 0
        self.fault = False
        self.skip = "Unknown"
        self.sample = "Unknown"
        self.partial = None
        self.rows = []
        self.buttons = []
        self.port = tk.StringVar(value="COM9")
        self.status = tk.StringVar(value="Disconnected")
        self.selection = tk.StringVar(value="Sample: unknown  |  Zero skipping: unknown")
        self.metrics = {k: tk.StringVar(value="—") for k in
                        ("Prediction", "True label", "Cycles", "Latency (µs)", "Comparison")}
        self.build()
        self.protocol("WM_DELETE_WINDOW", self.shutdown)
        self.after(50, self.poll)

    def build(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background="#edf2f7")
        style.configure("TLabel", background="#edf2f7", foreground="#183049", font=("Segoe UI", 10))
        style.configure("TButton", padding=8, font=("Segoe UI", 10))
        style.configure("Treeview", rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))
        top = tk.Frame(self, bg="#112b45", padx=22, pady=16)
        top.pack(fill="x")
        tk.Label(top, text="MAC-Free Neural Computation Engine", fg="white", bg="#112b45",
                 font=("Segoe UI", 20, "bold")).pack(anchor="w")
        tk.Label(top, text="ZedBoard • Live UART hardware verification • 100 MHz",
                 fg="#c1d8ec", bg="#112b45", font=("Segoe UI", 10)).pack(anchor="w")
        body = ttk.Frame(self, padding=15)
        body.pack(fill="both", expand=True)
        bar = ttk.Frame(body)
        bar.pack(fill="x")
        ttk.Label(bar, text="Serial port").pack(side="left")
        ttk.Entry(bar, width=9, textvariable=self.port).pack(side="left", padx=8)
        ttk.Button(bar, text="Connect", command=self.connect).pack(side="left")
        ttk.Button(bar, text="Disconnect", command=self.disconnect).pack(side="left", padx=5)
        ttk.Label(bar, textvariable=self.status, wraplength=440).pack(side="left", padx=12)
        row = ttk.Frame(body)
        row.pack(fill="x", pady=12)
        for label, command in (("Run INT4", "4"), ("Run INT8", "8"),
                               ("Next sample", "n"), ("Toggle zero skipping", "z")):
            b = ttk.Button(row, text=label, command=lambda c=command: self.send(c))
            b.pack(side="left", padx=(0, 6))
            self.buttons.append(b)
        ttk.Label(body, textvariable=self.selection).pack(anchor="w", pady=(0, 9))
        cards = ttk.Frame(body)
        cards.pack(fill="x")
        for k, var in self.metrics.items():
            card = tk.Frame(cards, bg="white", padx=12, pady=10, highlightbackground="#d3dce6",
                            highlightthickness=1)
            card.pack(side="left", fill="x", expand=True, padx=(0, 6))
            tk.Label(card, text=k, fg="#526b80", bg="white", font=("Segoe UI", 10)).pack(anchor="w")
            tk.Label(card, textvariable=var, fg="#15334e", bg="white",
                     font=("Segoe UI", 22, "bold")).pack(anchor="w")
        history = ttk.Frame(body)
        history.pack(fill="both", expand=True, pady=(12, 6))
        ttk.Label(history, text="Hardware result history", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        cols = ("sample", "label", "mode", "prediction", "cycles", "latency_us", "skip_setting", "mismatches", "comparison")
        self.table = ttk.Treeview(history, columns=cols, show="headings", height=6)
        for c, label in zip(cols, ("Sample", "Label", "Mode", "Prediction", "Cycles", "Latency µs", "Skipping", "Mismatches", "Reference")):
            self.table.heading(c, text=label)
            self.table.column(c, width=88, anchor="center")
        self.table.pack(fill="both", expand=True)
        ttk.Button(body, text="Export result history (CSV)", command=self.export).pack(anchor="e")
        ttk.Label(body, text="Live UART output", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.log = tk.Text(body, height=9, bg="#102337", fg="#e2edf7", insertbackground="white",
                           font=("Consolas", 10), wrap="word", state="disabled")
        self.log.pack(fill="both", expand=True, pady=(4, 0))
        self.update_buttons()

    def append(self, line):
        self.log.configure(state="normal")
        self.log.insert("end", line + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def update_buttons(self):
        enabled = self.ser is not None and not self.pending and not self.fault and time.monotonic() >= self.ready_at
        for b in self.buttons:
            b.configure(state="normal" if enabled else "disabled")

    def connect(self):
        if self.ser is not None:
            return
        try:
            import serial
            self.ser = serial.Serial(self.port.get().strip(), 115200, timeout=0, write_timeout=2)
        except Exception as exc:
            self.status.set("Connection failed")
            messagebox.showerror("COM connection", str(exc) + "\nClose Vitis Serial Monitor and Miniterm first.")
            return
        self.buffer = ""
        self.partial = None
        self.pending = None
        self.fault = False
        self.sample = self.skip = "Unknown"
        self.refresh_selection()
        self.ready_at = time.monotonic() + 2
        self.status.set("Connected • settling for 2 s")
        self.append("Connected to " + self.port.get() + " at 115200 baud.")
        self.update_buttons()

    def disconnect(self):
        if self.ser is not None:
            self.ser.close()
            self.ser = None
        self.pending = None
        self.partial = None
        self.status.set("Disconnected")
        self.update_buttons()

    def refresh_selection(self):
        self.selection.set(f"Sample: {self.sample}  |  Zero skipping: {self.skip}")

    def send(self, command):
        if self.ser is None or self.pending or self.fault or time.monotonic() < self.ready_at:
            return
        if command in ("4", "8"):
            sw = "0" if command == "4" else "1"
            if not messagebox.askokcancel("Confirm physical switch", f"Set physical SW0 to {sw} for INT{command}.\nClick OK after setting the switch."):
                return
            self.partial = None
            for v in self.metrics.values():
                v.set("—")
        self.pending = command
        self.deadline = time.monotonic() + 12
        self.status.set("Waiting for FPGA response…")
        self.update_buttons()
        try:
            self.ser.write((command + "\r\n").encode("ascii"))
            self.append("> " + command)
        except Exception as exc:
            self.append("Write error: " + str(exc))
            self.disconnect()

    def poll(self):
        try:
            if self.ser:
                data = self.ser.read(min(self.ser.in_waiting, 65536))
                if data:
                    self.buffer += data.decode("ascii", errors="replace")
                    while "\n" in self.buffer:
                        line, self.buffer = self.buffer.split("\n", 1)
                        line = line.strip("\r").strip()
                        if line:
                            self.append(line)
                            self.handle(line)
                if self.pending and time.monotonic() > self.deadline:
                    self.append("Response timeout. Reconnect only after checking the ARM application.")
                    self.pending = None
                    self.partial = None
                    self.fault = True
                    self.status.set("Timeout — check board/application")
                elif not self.pending and not self.fault and self.status.get().startswith("Connected •"):
                    if time.monotonic() >= self.ready_at:
                        self.status.set("Connected — ready")
                self.update_buttons()
        except Exception as exc:
            self.append("Serial error: " + str(exc))
            self.disconnect()
        self.after(50, self.poll)

    def handle(self, line):
        if "Packet error" in line:
            self.fault = True
            self.pending = None
            self.partial = None
            self.status.set("Packet error — restart Vitis application")
            for v in self.metrics.values():
                v.set("—")
            messagebox.showwarning("Hardware packet error", line + "\nCheck SW0. Reset/reprogram PL and restart the application before reconnecting.")
            return
        selected = re.search(r"Selected sample (\d+)", line)
        if selected:
            self.sample = selected.group(1)
            self.refresh_selection()
            if self.pending == "n":
                self.finish("Sample selected")
        skip = re.search(r"Zero skipping=(0|1)", line)
        if skip:
            self.skip = "On" if skip.group(1) == "1" else "Off"
            self.refresh_selection()
            if self.pending == "z":
                self.finish("Zero skipping " + self.skip)
        key, g = parse_line(line)
        if key == "result" and self.pending in ("4", "8"):
            sample, label, mode, pred, cycles = map(int, g)
            if str(mode) != self.pending:
                self.fault = True
                self.pending = None
                self.partial = None
                self.status.set("Mode mismatch — restart application")
                return
            self.sample = str(sample)
            self.refresh_selection()
            self.partial = dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                                sample=sample, label=label, mode=mode, prediction=pred,
                                cycles=cycles, latency_us=round(cycles/CLOCK_MHZ, 2),
                                skip_setting=self.skip, expected_prediction="", reference_skip_cycles="",
                                mismatches="", comparison="", correct="", total="")
        elif self.partial is not None:
            if key == "expected":
                self.partial.update(zip(("expected_prediction", "reference_skip_cycles", "mismatches"), map(int, g)))
            elif key == "counter":
                self.partial.update(zip(("correct", "total"), map(int, g)))
            elif key == "comparison":
                self.partial["comparison"] = g[0]
                r = self.partial
                self.rows.append(r)
                self.table.insert("", "end", values=(r["sample"], r["label"], "INT"+str(r["mode"]), r["prediction"], r["cycles"],
                                  r["latency_us"], r["skip_setting"], r["mismatches"], r["comparison"]))
                self.metrics["Prediction"].set(r["prediction"])
                self.metrics["True label"].set(r["label"])
                self.metrics["Cycles"].set(f'{r["cycles"]:,}')
                self.metrics["Latency (µs)"].set(f'{r["latency_us"]:.2f}')
                self.metrics["Comparison"].set(r["comparison"])
                self.partial = None
                self.finish("Response received — " + r["comparison"])

    def finish(self, status):
        self.pending = None
        self.ready_at = time.monotonic() + 0.3
        self.status.set(status)
        self.update_buttons()

    def export(self):
        if not self.rows:
            messagebox.showinfo("Export", "Run at least one hardware inference first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="ps4_hardware_results.csv",
                                            filetypes=[("CSV file", "*.csv")])
        if path:
            try:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(self.rows)
            except OSError as exc:
                messagebox.showerror("Export failed", str(exc))

    def shutdown(self):
        self.disconnect()
        self.destroy()

if __name__ == "__main__":
    Dashboard().mainloop()
