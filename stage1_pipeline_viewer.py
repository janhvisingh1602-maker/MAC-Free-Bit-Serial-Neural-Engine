"""Stage 1 full-pipeline viewer. Put beside run_stage1.py in MAC_FREE_STAGE1.
Uses existing verified model and data; does NOT retrain or modify golden exports.
Open in IDLE and press F5. CLI: python stage1_pipeline_viewer.py --console --sample 0
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
try:
    from stage1.data import load_idx
    from stage1.fixed import QParams, quantize, infer, signed_serial_product, limits
    from stage1.model import forward
except ModuleNotFoundError as exc:
    raise SystemExit("Place this file inside MAC_FREE_STAGE1, beside run_stage1.py and the stage1 folder. "+str(exc))

class Pipeline:
    def __init__(self):
        self.images = load_idx(ROOT/"dataset"/"t10k-images-idx3-ubyte.gz",True)
        self.labels = load_idx(ROOT/"dataset"/"t10k-labels-idx1-ubyte.gz",False)
        self.model = {}
        with np.load(ROOT/"models"/"mnist_float32.npz",allow_pickle=False) as d:
            self.float_model = {k:d[k].copy() for k in ("w1","b1","w2","b2")}
        for b in (4,8):
            folder=ROOT/"outputs"/"mnist"/f"int{b}"
            m=json.loads((folder/"quant_params.json").read_text())
            with np.load(folder/"quantized_model.npz",allow_pickle=False) as d:
                self.model[b]=QParams(b,m["x_scale_exp"],m["w1_scale_exp"],
                    m["hidden_scale_exp"],m["w2_scale_exp"],
                    d["w1"].copy(),d["b1"].copy(),d["w2"].copy(),d["b2"].copy())
        self.report=json.loads((ROOT/"outputs"/"mnist"/"verification_report.json").read_text())
        self.golden={}
        for b in (4,8):
            d=ROOT/"outputs"/"mnist"/f"int{b}"
            self.golden[b]={
                "xq":np.fromfile(d/"inputs_dma.bin",dtype="i1").reshape(-1,784),
                "z1":np.fromfile(d/"golden_z1.bin",dtype="<i4").reshape(-1,16),
                "hidden":np.fromfile(d/"golden_hidden.bin",dtype="i1").reshape(-1,16),
                "logits":np.fromfile(d/"golden_logits.bin",dtype="<i4").reshape(-1,10),
                "prediction":np.fromfile(d/"golden_predictions.bin",dtype="u1")}
    def calculate(self,pixels,sample=None):
        raw=np.asarray(pixels,dtype=np.uint8).reshape(784)
        xf=raw.astype(np.float32).reshape(1,784)/255
        fz,fh,fl=forward(xf,self.float_model)
        result={"raw":raw,"sample":sample,"label":int(self.labels[sample]) if sample is not None else None,
                "float_logits":fl[0],"float_z1":fz[0],"float_hidden":fh[0],
                "float_prediction":int(fl[0].argmax()),"modes":{}}
        for b,p in self.model.items():
            xq=quantize(xf,p.x_exp,b)
            mac={k:v[0] for k,v in infer(xq,p).items()}
            serial={k:v[0] for k,v in infer(xq,p,serial=True).items()}
            match=all(np.array_equal(mac[k],serial[k]) for k in mac)
            rounded=(mac["relu"]+(1<<(p.shift-1)))>>p.shift if p.shift else mac["relu"]
            checkpoint={k:bool(np.array_equal(mac[k],serial[k])) for k in mac}
            stored=None if sample is None else all(np.array_equal(v[sample],xq[0] if k=="xq" else mac[k]) for k,v in self.golden[b].items())
            result["modes"][b]={"p":p,"xq":xq[0],"mac":mac,"serial":serial,"rounded":rounded,
                "match":match,"checkpoint":checkpoint,"stored":stored}
        return result

def sequence(r,b,layer,n,i):
    """Exact per-feature PE clock trace, starting from bias + previous products."""
    q=r["modes"][b];p=q["p"]
    a,w,bs=(q["xq"],p.w1,p.b1) if layer==1 else (q["mac"]["hidden"],p.w2,p.b2)
    x,weight=int(a[i]),int(w[n,i])
    start=int(bs[n])+sum(int(ac)*int(we) for ac,we in zip(a[:i],w[n,:i]))
    acc=start;shifted=x;enc=weight&((1<<b)-1)
    rows=[]
    for k in range(b):
        bit=(enc>>k)&1
        addend=shifted if bit else 0
        if k==b-1: addend=-addend
        before=acc;acc+=addend
        rows.append((k+1,k,bit,shifted,addend,before,acc))
        shifted <<=1
    expected=signed_serial_product(x,weight,b)
    assert acc-start==expected==x*weight
    return x,weight,start,expected,rows

def report_text(r,full=False):
    out=[]
    def line(s=""):out.append(str(s))
    line("MAC-FREE BIT-SERIAL MLP | 784 -> 16 -> 10")
    line("MNIST test sample "+str(r["sample"]) if r["sample"] is not None else "Custom drawn input (no true label)")
    line(f"True label: {r['label']} | Float32 prediction: {r['float_prediction']}")
    if full:
        line("Raw image pixels (28x28):")
        line(np.array2string(r["raw"].reshape(28,28),max_line_width=170,threshold=10000))
        line("Float32 layer 1 dot+bias: "+str(r["float_z1"].tolist()))
        line("Float32 ReLU: "+str(r["float_hidden"].tolist()))
        line("Float32 logits: "+str(r["float_logits"].tolist()))
    for b,q in r["modes"].items():
        p=q["p"];m=q["mac"]
        line("\n"+"="*60)
        line(f"INT{b} | signed weight range {limits(b)} | input range 0..{limits(b)[1]}")
        line(f"Scale exponents x={p.x_exp}, w1={p.w1_exp}, hidden={p.h_exp}, w2={p.w2_exp}; shift={p.shift}")
        if full:
            line("Quantized input pixels (28x28):")
            line(np.array2string(q["xq"].reshape(28,28),max_line_width=170,threshold=10000))
        line("L1 dot product: "+str((m["z1"]-p.b1).tolist()))
        line("L1 bias: "+str(p.b1.tolist()))
        line("L1 accumulated z1: "+str(m["z1"].tolist()))
        line("ReLU: "+str(m["relu"].tolist()))
        line("Rounded right shift: "+str(q["rounded"].tolist()))
        line("Saturated hidden: "+str(m["hidden"].tolist()))
        line("L2 dot product: "+str((m["logits"]-p.b2).tolist()))
        line("L2 bias: "+str(p.b2.tolist()))
        line("L2 golden logits: "+str(m["logits"].tolist()))
        line("L2 serial logits: "+str(q["serial"]["logits"].tolist()))
        line(f"Maximum signed logit: {int(m['logits'].max())}")
        line(f"ArgMax (class index): {int(m['prediction'])}")
        line("Checkpoints "+", ".join(f"{k}={'PASS' if v else 'FAIL'}" for k,v in q["checkpoint"].items()))
        line("Stored golden sample: "+("not applicable" if q["stored"] is None else "PASS" if q["stored"] else "FAIL"))
    return "\n".join(out)+"\n"

def self_test(engine):
    for sample in (0,1,213,9999):
        r=engine.calculate(engine.images[sample],sample)
        for b,q in r["modes"].items():
            assert q["match"] and q["stored"], (b,sample)
            for layer,n,i in ((1,0,0),(1,15,783),(2,9,15)):
                seq=sequence(r,b,layer,n,i)
                assert len(seq[-1])==b
    for raw in (np.zeros(784,dtype=np.uint8),np.full(784,255,dtype=np.uint8)):
        r=engine.calculate(raw)
        assert all(q["match"] and q["stored"] is None for q in r["modes"].values())
    print("Viewer self-test: 4 real MNIST inputs + 2 artificial boundary inputs, INT4/INT8 and PE traces PASS")

def gui(engine):
    import tkinter as tk
    from tkinter import ttk, messagebox, filedialog
    root=tk.Tk();root.title("MAC-Free Neural Engine | Stage 1")
    root.geometry("1190x790");root.minsize(860,620)
    BG="#f4f6fa";NAVY="#11263b";TEAL="#087970";WHITE="#ffffff";MUTED="#526579"
    root.configure(bg=BG)
    style=ttk.Style(root)
    try:style.theme_use("clam")
    except tk.TclError:pass
    style.configure("TFrame",background=BG)
    style.configure("TLabel",background=BG,foreground=NAVY,font=("Segoe UI",10))
    style.configure("TButton",padding=(10,6),font=("Segoe UI",10))
    style.configure("Accent.TButton",background=TEAL,foreground=WHITE)
    style.map("Accent.TButton",background=[("active","#08665f")])
    style.configure("Treeview",rowheight=26,font=("Consolas",10),background=WHITE,fieldbackground=WHITE)
    style.configure("Treeview.Heading",font=("Segoe UI",10,"bold"))
    style.configure("TNotebook",background=BG)
    style.configure("TNotebook.Tab",font=("Segoe UI",10),padding=(12,7))
    header=tk.Frame(root,bg=NAVY,padx=18,pady=13);header.pack(fill="x")
    tk.Label(header,text="MAC-FREE NEURAL COMPUTATION ENGINE",bg=NAVY,fg=WHITE,
             font=("Segoe UI",17,"bold")).pack(anchor="w")
    tk.Label(header,text="Stage 1  |  784 → 16 → 10  |  Live Python inference, not FPGA measurements",
             bg=NAVY,fg="#afe3dd",font=("Segoe UI",10)).pack(anchor="w")
    toolbar=ttk.Frame(root,padding=(12,10));toolbar.pack(fill="x")
    idx=tk.StringVar(value="0")
    ttk.Label(toolbar,text="MNIST test image (0–9999):").pack(side="left")
    entry=ttk.Entry(toolbar,textvariable=idx,width=7);entry.pack(side="left",padx=6)
    current={"sample":0,"draw":False,"raw":engine.images[0].copy().reshape(28,28),"result":None}
    bits=tk.IntVar(value=4);layer=tk.IntVar(value=1);neuron=tk.StringVar(value="0");feature=tk.StringVar(value="0")
    body=ttk.Frame(root,padding=(12,0,12,12));body.pack(fill="both",expand=True)
    left=ttk.Frame(body,width=274,padding=(3,0,10,0));left.pack(side="left",fill="y")
    ttk.Label(left,text="INPUT IMAGE",font=("Segoe UI",11,"bold")).pack(anchor="w",pady=(4,4))
    canvas=tk.Canvas(left,width=252,height=252,background="black",highlightthickness=1,highlightbackground="#b8c5d1")
    canvas.pack(anchor="w")
    image_info=ttk.Label(left,text="",wraplength=252);image_info.pack(anchor="w",pady=8)
    draw_buttons=ttk.Frame(left);draw_buttons.pack(fill="x")
    ttk.Label(left,text="Draw with the mouse after selecting Draw digit. A custom input has no verified true label.",
              wraplength=252).pack(anchor="w",pady=10)
    ttk.Label(left,text="DETAIL PRECISION",font=("Segoe UI",10,"bold")).pack(anchor="w",pady=(10,4))
    modes=ttk.Frame(left);modes.pack(anchor="w")
    right=ttk.Frame(body);right.pack(side="left",fill="both",expand=True)
    book=ttk.Notebook(right);book.pack(fill="both",expand=True)
    tabs={}
    for name in ("Overview","Input values","Layer 1","Layer 2 / ArgMax","PE bit cycles","Weights & bias"):
        f=ttk.Frame(book,padding=9);book.add(f,text=name);tabs[name]=f
    def textbox(parent,wrap="none"):
        f=ttk.Frame(parent);f.pack(fill="both",expand=True)
        t=tk.Text(f,wrap=wrap,font=("Consolas",10),background="white",foreground=NAVY,
                  relief="flat",padx=8,pady=8)
        sy=ttk.Scrollbar(f,orient="vertical",command=t.yview);sy.pack(side="right",fill="y")
        sx=ttk.Scrollbar(f,orient="horizontal",command=t.xview);sx.pack(side="bottom",fill="x")
        t.configure(yscrollcommand=sy.set,xscrollcommand=sx.set);t.pack(fill="both",expand=True)
        return t
    def settext(t,s):
        t.config(state="normal");t.delete("1.0","end");t.insert("1.0",s);t.config(state="disabled")
    def table(parent,cols,widths=None):
        f=ttk.Frame(parent);f.pack(fill="both",expand=True)
        t=ttk.Treeview(f,columns=cols,show="headings",selectmode="browse")
        for i,col in enumerate(cols):
            t.heading(col,text=col)
            t.column(col,width=widths[i] if widths else 110,anchor="center",stretch=True)
        sy=ttk.Scrollbar(f,orient="vertical",command=t.yview);sy.pack(side="right",fill="y")
        sx=ttk.Scrollbar(f,orient="horizontal",command=t.xview);sx.pack(side="bottom",fill="x")
        t.configure(yscrollcommand=sy.set,xscrollcommand=sx.set);t.pack(fill="both",expand=True)
        t.tag_configure("winner",background="#d4f3e9",foreground="#075c50")
        return t
    def fill(t,rows,winner=None):
        t.delete(*t.get_children())
        for i,row in enumerate(rows):t.insert("","end",values=list(row),tags=("winner",) if i==winner else ())
    # Overview: real per-mode scores on one screen
    ov=tabs["Overview"]
    summary=ttk.Label(ov,text="",font=("Segoe UI",12,"bold"),wraplength=780);summary.pack(anchor="w",pady=(0,8))
    scores=table(ov,("Digit","INT4 score","INT8 score","Float32 score"),[72,120,120,125])
    status=ttk.Label(ov,text="",wraplength=780);status.pack(anchor="w",pady=8)
    # Complete stage arrays
    inp=textbox(tabs["Input values"])
    l1=tabs["Layer 1"]
    l1note=ttk.Label(l1,text="",wraplength=780);l1note.pack(anchor="w",pady=(0,7))
    t1=table(l1,("Neuron","Dot sum","Bias","Z1 (INT32)","ReLU","Rounded","Hidden"),[65,95,85,105,95,95,85])
    l2=tabs["Layer 2 / ArgMax"]
    l2note=ttk.Label(l2,text="",wraplength=780);l2note.pack(anchor="w",pady=(0,7))
    t2=table(l2,("Digit","Dot sum","Bias","Golden logit","Serial logit","Real score"),[60,95,85,115,115,100])
    trace=tabs["PE bit cycles"]
    trace_controls=ttk.Frame(trace);trace_controls.pack(fill="x",pady=5)
    for label,variable,vals in (("Layer",layer,("1","2")),):
        ttk.Label(trace_controls,text=label).pack(side="left")
        cb=ttk.Combobox(trace_controls,textvariable=variable,values=vals,width=4,state="readonly");cb.pack(side="left",padx=(4,12))
    ttk.Label(trace_controls,text="Neuron").pack(side="left")
    ne=ttk.Spinbox(trace_controls,from_=0,to=15,textvariable=neuron,width=5);ne.pack(side="left",padx=(4,12))
    ttk.Label(trace_controls,text="Feature").pack(side="left")
    fe=ttk.Spinbox(trace_controls,from_=0,to=783,textvariable=feature,width=6);fe.pack(side="left",padx=4)
    trnote=ttk.Label(trace,text="",wraplength=780);trnote.pack(anchor="w",pady=7)
    tt=table(trace,("Cycle","Bit index","Weight bit","Shifted X","Signed addend","ACC before","ACC after"),[60,70,80,100,115,110,110])
    wh=tabs["Weights & bias"]
    wnote=ttk.Label(wh,text="",wraplength=780);wnote.pack(anchor="w",pady=(0,6))
    wtable=table(wh,("Feature","Activation","Weight (signed)","Weight hex","Product"),[90,110,140,110,120])
    def repaint():
        canvas.delete("all")
        for y in range(28):
            for x in range(28):
                v=int(current["raw"][y,x])
                shade=f"#{v:02x}{v:02x}{v:02x}"
                canvas.create_rectangle(x*9,y*9,x*9+9,y*9+9,fill=shade,outline="")
    def update_detail():
        r=current["result"]
        if r is None:return
        b=bits.get();q=r["modes"][b];p=q["p"];m=q["mac"];s=q["serial"]
        lo,hi=limits(b)
        raw=r["raw"].reshape(28,28);xq=q["xq"].reshape(28,28)
        settext(inp,f"INT{b} input: 784 pixels | valid signed range {lo}..{hi}\n"
            f"Normalized input x=raw/255. Quantization scale=2^({p.x_exp}).\n\n"
            "RAW PIXELS (28 x 28)   range 0..255\n"+np.array2string(raw,max_line_width=180,threshold=10000)
            +"\n\nQUANTIZED PIXELS (28 x 28)\n"+np.array2string(xq,max_line_width=180,threshold=10000))
        l1note.config(text=f"INT{b} | 784 inputs × 16 neurons. Z1 = dot sum + bias. Hidden = ReLU → round → right shift {p.shift} → saturate 0..{hi}. Golden / serial checkpoint: {'PASS' if q['match'] else 'FAIL'}.")
        fill(t1,[(i,int(m["z1"][i]-p.b1[i]),int(p.b1[i]),int(m["z1"][i]),int(m["relu"][i]),int(q["rounded"][i]),int(m["hidden"][i])) for i in range(16)])
        pred=int(m["prediction"]);maxv=int(m["logits"][pred])
        l2note.config(text=f"INT{b} | 16 hidden inputs → 10 logits. No ReLU on output layer. Maximum signed logit = {maxv}; ArgMax class = {pred}.")
        fill(t2,[(i,int(m["logits"][i]-p.b2[i]),int(p.b2[i]),int(m["logits"][i]),int(s["logits"][i]),f"{float(m['logits'][i])*2.0**(p.h_exp+p.w2_exp):.6f}") for i in range(10)],pred)
        update_trace()
    def update_trace():
        r=current["result"]
        if r is None:return
        b=bits.get();l=layer.get();q=r["modes"][b];p=q["p"]
        a,w,bs=(q["xq"],p.w1,p.b1) if l==1 else (q["mac"]["hidden"],p.w2,p.b2)
        ne.configure(to=len(w)-1);fe.configure(to=len(a)-1)
        try:n=max(0,min(int(neuron.get()),len(w)-1));i=max(0,min(int(feature.get()),len(a)-1))
        except ValueError:return
        x,weight,start,expected,rows=sequence(r,b,l,n,i)
        trnote.config(text=f"INT{b} | layer {l}, neuron {n}, feature {i} | X={x}, W={weight} ({weight&((1<<b)-1):0{b}b}), initial ACC={start}, signed product={expected}. Final sign bit subtracts; zero weight bit adds zero. Arithmetic cycles only.")
        fill(tt,rows)
        wnote.config(text=f"INT{b} | layer {l}, neuron {n} | bias={int(bs[n])}. Choose layer and neuron in PE bit cycles tab. These are all feature weights used by this neuron.")
        fill(wtable,[(j,int(a[j]),int(w[n,j]),f"{int(w[n,j])&((1<<b)-1):0{b//4}X}",int(a[j])*int(w[n,j])) for j in range(len(a))])
    def infer_current():
        r=engine.calculate(current["raw"],None if current["draw"] else current["sample"])
        current["result"]=r
        p4=int(r["modes"][4]["mac"]["prediction"]);p8=int(r["modes"][8]["mac"]["prediction"])
        lab="unknown (custom)" if r["label"] is None else str(r["label"])
        image_info.config(text=f"True label: {lab}\nFloat32 prediction: {r['float_prediction']}\nINT4 prediction: {p4}    INT8 prediction: {p8}")
        summary.config(text=f"True label: {lab}  |  INT4 ArgMax = {p4}  |  INT8 ArgMax = {p8}")
        scores.delete(*scores.get_children())
        for i in range(10):
            scores.insert("","end",values=(i,int(r["modes"][4]["mac"]["logits"][i]),int(r["modes"][8]["mac"]["logits"][i]),f"{r['float_logits'][i]:.5f}"),tags=("winner",) if i in (p4,p8) else ())
        ss=[]
        for b,q in r["modes"].items():
            stored="n/a (custom input)" if q["stored"] is None else ("PASS" if q["stored"] else "FAIL")
            ss.append(f"INT{b}: max={int(q['mac']['logits'].max())}, MAC vs serial={'PASS' if q['match'] else 'FAIL'}, stored golden={stored}")
        status.config(text="\n".join(ss)+"\nInteger scores across different precisions have different scales. ArgMax compares scores within one mode only.")
        update_detail()
        print(report_text(r),flush=True)
    def load_sample(delta=0):
        try:n=int(idx.get())+delta
        except ValueError:messagebox.showerror("Sample","Enter an integer from 0 to 9999.");return
        if not 0<=n<len(engine.images):
            messagebox.showerror("Sample","Choose a sample between 0 and 9999.");return
        idx.set(str(n));current.update(sample=n,draw=False,raw=engine.images[n].copy().reshape(28,28))
        repaint();infer_current()
    def start_draw():
        current.update(draw=True,raw=np.zeros((28,28),dtype=np.uint8),result=None)
        repaint();image_info.config(text="Draw a digit, then press Run inference.")
        summary.config(text="Custom input awaiting inference.");status.config(text="")
        for t in (scores,t1,t2,tt,wtable):t.delete(*t.get_children())
        settext(inp,"Draw a digit and run inference.")
        for note in (l1note,l2note,trnote,wnote):note.config(text="")
    def paint(event):
        if not current["draw"]:return
        y,x=event.y//9,event.x//9
        if not (0<=x<28 and 0<=y<28):return
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                j,i=y+dy,x+dx
                if 0<=i<28 and 0<=j<28:
                    value=255 if dy==dx==0 else 150 if abs(dx)+abs(dy)==1 else 75
                    current["raw"][j,i]=max(int(current["raw"][j,i]),value)
                    v=int(current["raw"][j,i]);shade=f"#{v:02x}{v:02x}{v:02x}"
                    canvas.create_rectangle(i*9,j*9,i*9+9,j*9+9,fill=shade,outline="")
        if current["result"] is not None:
            current["result"]=None
            summary.config(text="Input changed. Run inference to refresh all results.");status.config(text="")
            for t in (scores,t1,t2,tt,wtable):t.delete(*t.get_children())
            settext(inp,"Run inference to refresh.");image_info.config(text="Input changed. Run inference.")
            for note in (l1note,l2note,trnote,wnote):note.config(text="")
    def save_report():
        if current["result"] is None:messagebox.showinfo("Report","Run inference first.");return
        path=filedialog.asksaveasfilename(defaultextension=".txt",filetypes=[("Text","*.txt")],initialfile="pipeline_output.txt")
        if path:Path(path).write_text(report_text(current["result"],full=True),encoding="utf-8");messagebox.showinfo("Saved","Full pipeline report saved.")
    ttk.Button(toolbar,text="Load image",command=load_sample,style="Accent.TButton").pack(side="left",padx=4)
    ttk.Button(toolbar,text="Previous",command=lambda:load_sample(-1)).pack(side="left")
    ttk.Button(toolbar,text="Next",command=lambda:load_sample(1)).pack(side="left",padx=4)
    ttk.Button(toolbar,text="Save output report",command=save_report).pack(side="right")
    ttk.Button(draw_buttons,text="Draw digit",command=start_draw).pack(side="left")
    ttk.Button(draw_buttons,text="Run inference",command=infer_current,style="Accent.TButton").pack(side="left",padx=3)
    for mode in (4,8):ttk.Radiobutton(modes,text=f"INT{mode}",variable=bits,value=mode,command=update_detail).pack(side="left",padx=3)
    ttk.Button(trace_controls,text="Show cycles",command=update_trace).pack(side="left",padx=5)
    cb.bind("<<ComboboxSelected>>",lambda e:update_trace())
    canvas.bind("<Button-1>",paint);canvas.bind("<B1-Motion>",paint)
    entry.bind("<Return>",lambda e:load_sample())
    root.after(80,load_sample)
    root.mainloop()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--console",action="store_true")
    ap.add_argument("--sample",type=int,default=0)
    ap.add_argument("--full",action="store_true",help="Console: print all raw and quantized pixels")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    e=Pipeline()
    if args.self_test:self_test(e);return
    if args.console:
        if not 0<=args.sample<len(e.images):ap.error("sample out of range")
        print(report_text(e.calculate(e.images[args.sample],args.sample),args.full))
    else:gui(e)

if __name__=="__main__":main()
