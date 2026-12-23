"""Custom handwritten images, real hardware inference via CUSTOM_UART_V1."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from PIL import Image,ImageDraw,ImageTk,ImageOps
import numpy as np
import serial,threading,queue,time,re
from reference import DATA,pack,infer,frame

def preprocess(img,invert=False):
    img=img.convert('L')
    if invert: img=ImageOps.invert(img)
    # Crop foreground and fit into a 20x20 region, as in MNIST-style centering.
    box=img.point(lambda v:255 if v>15 else 0).getbbox()
    if not box: raise ValueError('Image is blank; draw or upload a digit.')
    img=img.crop(box)
    img.thumbnail((20,20),Image.Resampling.LANCZOS)
    # thumbnail does not upscale tiny images; explicitly fit longest side.
    if max(img.size)<20:
        scale=20/max(img.size)
        img=img.resize(tuple(max(1,round(n*scale)) for n in img.size),Image.Resampling.LANCZOS)
    out=Image.new('L',(28,28))
    out.paste(img,((28-img.width)//2,(28-img.height)//2))
    a=np.asarray(out,dtype=float)
    if a.sum():
        yy,xx=np.indices(a.shape)
        dx=round(13.5-(xx*a).sum()/a.sum()); dy=round(13.5-(yy*a).sum()/a.sum())
        moved=Image.new('L',(28,28)); moved.paste(out,(dx,dy)); out=moved
    return out

def receive(port,deadline,log,until):
    while time.monotonic()<deadline:
        line=port.readline().decode('ascii',errors='replace').strip()
        if not line: continue
        log(line)
        if 'CUSTOM ERROR' in line or 'Packet error' in line or 'Stopped.' in line:
            raise RuntimeError(line)
        if until(line): return line
    raise TimeoutError('No expected UART response. Check updated Vitis application; restart before retrying.')

def hardware(portname,p,bits,label,skip,log):
    result={}
    with serial.Serial(portname,115200,timeout=.5,write_timeout=5) as port:
        time.sleep(2)
        port.reset_input_buffer()
        port.write(b'u'); port.flush()
        receive(port,time.monotonic()+8,log,lambda s:s=='CUSTOM READY')
        port.write(frame(p,bits,label,skip)); port.flush()
        def parse(s):
            m=re.search(r'CUSTOM RESULT label=(\d+) mode=(\d+) skip=(\d+) pred=(\d+) cycles=(\d+)',s)
            if m: result.update(zip(('label','mode','skip','pred','cycles'),map(int,m.groups())))
            for tag,key in [('CUSTOM LOGITS','logits'),('CUSTOM HIDDEN','hidden')]:
                if s.startswith(tag+' '):
                    vals=[int(v,16) for v in s[len(tag):].split()]
                    result[key]=[v-2**32 if v>=2**31 else v for v in vals]
            return s=='CUSTOM END'
        receive(port,time.monotonic()+15,log,parse)
    if result.get('label')!=label or result.get('mode')!=bits or result.get('skip')!=int(skip):
        raise RuntimeError('Invalid custom result metadata. Do not interpret as a valid prediction.')
    if len(result.get('logits',[]))!=10 or len(result.get('hidden',[]))!=16 or 'pred' not in result or 'cycles' not in result:
        raise RuntimeError('Incomplete custom result')
    return result

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('PS4 | Custom digit hardware inference')
        self.geometry('1100x810'); self.minsize(850,700)
        self.configure(bg='#edf2f7')
        style=ttk.Style(self); style.theme_use('clam')
        style.configure('TFrame',background='#edf2f7')
        style.configure('TLabel',background='#edf2f7',font=('Segoe UI',10))
        style.configure('TButton',padding=6)
        self.port=tk.StringVar(value='COM9')
        self.bits=tk.IntVar(value=4); self.skip=tk.BooleanVar(value=True)
        self.label=tk.StringVar(value='7'); self.idx=tk.IntVar(value=0)
        self.invert=tk.BooleanVar(value=False)
        self.status=tk.StringVar(value='Load an original sample or draw a digit.')
        self.img=Image.new('L',(280,280)); self.raw=None; self.source=None
        self.last=None; self.q=queue.Queue(); self.busy=False
        self.metrics={k:tk.StringVar(value='—') for k in ['FPGA digit','Python digit','Cycles','Latency (µs)','Reference']}
        head=tk.Frame(self,bg='#112b45',padx=20,pady=14); head.pack(fill='x')
        tk.Label(head,text='MAC-Free Neural Computation Engine',font=('Segoe UI',20,'bold'),bg='#112b45',fg='white').pack(anchor='w')
        tk.Label(head,text='Custom image inference • ZedBoard UART • 100 MHz',bg='#112b45',fg='#c1d8ec').pack(anchor='w')
        body=ttk.Frame(self,padding=12); body.pack(fill='both',expand=True)
        controls=ttk.Frame(body); controls.pack(fill='x')
        ttk.Label(controls,text='UART port').pack(side='left')
        ttk.Entry(controls,width=7,textvariable=self.port).pack(side='left',padx=6)
        for b in (4,8): ttk.Radiobutton(controls,text=f'INT{b}',variable=self.bits,value=b).pack(side='left')
        ttk.Checkbutton(controls,text='Zero skipping',variable=self.skip).pack(side='left',padx=10)
        ttk.Label(controls,text='True digit (0–9)').pack(side='left',padx=(10,4))
        ttk.Spinbox(controls,from_=0,to=9,width=3,textvariable=self.label).pack(side='left')
        area=ttk.Frame(body); area.pack(fill='x',pady=12)
        left=ttk.Frame(area); left.pack(side='left',padx=(0,18))
        ttk.Label(left,text='Draw white strokes on black',font=('Segoe UI',11,'bold')).pack(anchor='w')
        self.canvas=tk.Canvas(left,width=280,height=280,bg='black',highlightthickness=1,highlightbackground='#b6c6d5')
        self.canvas.pack()
        self.canvas.bind('<Button-1>',self.start); self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<ButtonRelease-1>',lambda e:self.refresh())
        buttons=ttk.Frame(left); buttons.pack(fill='x',pady=5)
        ttk.Button(buttons,text='Clear drawing',command=self.clear).pack(side='left')
        ttk.Button(buttons,text='Upload image',command=self.upload).pack(side='left')
        ttk.Checkbutton(left,text='Invert uploaded image (dark ink on white)',variable=self.invert,command=self.refresh).pack(anchor='w')
        center=ttk.Frame(area); center.pack(side='left',anchor='n')
        ttk.Label(center,text='28 × 28 FPGA input',font=('Segoe UI',11,'bold')).pack(anchor='w')
        self.preview=ttk.Label(center); self.preview.pack(pady=8)
        src=ttk.Frame(center); src.pack(fill='x')
        ttk.Spinbox(src,from_=0,to=9,width=3,textvariable=self.idx).pack(side='left')
        ttk.Button(src,text='Load exact test sample',command=self.load_sample).pack(side='left',padx=5)
        self.run=ttk.Button(center,text='Run on physical ZedBoard',command=self.run_hw); self.run.pack(fill='x',pady=12)
        ttk.Label(center,textvariable=self.status,wraplength=330).pack(anchor='w')
        m=ttk.Frame(body); m.pack(fill='x')
        for name,var in self.metrics.items():
            box=tk.Frame(m,bg='white',padx=12,pady=8,highlightbackground='#d3dce6',highlightthickness=1)
            box.pack(side='left',fill='x',expand=True,padx=3)
            tk.Label(box,text=name,bg='white',fg='#536981').pack(anchor='w')
            tk.Label(box,textvariable=var,bg='white',fg='#12344d',font=('Segoe UI',21,'bold')).pack(anchor='w')
        ttk.Label(body,text='Live UART and independent integer reference',font=('Segoe UI',11,'bold')).pack(anchor='w',pady=(12,4))
        self.log=tk.Text(body,bg='#112337',fg='#e1edf6',font=('Consolas',10),height=11,state='disabled',wrap='word')
        self.log.pack(fill='both',expand=True)
        self.load_sample()
        self.after(100,self.poll)
    def show(self,img):
        self.photo=ImageTk.PhotoImage(img.resize((224,224),Image.Resampling.NEAREST))
        self.preview.config(image=self.photo)
    def redraw_canvas(self,img):
        self.canvas.delete('all')
        self.canvas_photo=ImageTk.PhotoImage(img.resize((280,280),Image.Resampling.NEAREST))
        self.canvas.create_image(0,0,image=self.canvas_photo,anchor='nw')
    def load_sample(self):
        if self.busy:return
        try: i=int(self.idx.get()); assert 0<=i<10
        except Exception: messagebox.showerror('Sample','Select index 0–9'); return
        self.source='exact'; self.raw=Image.fromarray(DATA['raw_images'][i]); self.label.set(str(DATA['labels'][i]))
        self.img=self.raw.resize((280,280),Image.Resampling.NEAREST); self.redraw_canvas(self.img); self.show(self.raw)
        self.status.set(f'Original sample {i}: exact MNIST pixels (no preprocessing).')
    def clear(self):
        if self.busy:return
        self.source='draw'; self.img=Image.new('L',(280,280)); self.raw=None
        self.redraw_canvas(self.img); self.show(Image.new('L',(28,28)))
        self.status.set('Draw a digit, then enter its true label.')
    def start(self,e):
        if self.busy:return
        if self.source!='draw': self.clear()
        self.last=(e.x,e.y)
        r=10; ImageDraw.Draw(self.img).ellipse((e.x-r,e.y-r,e.x+r,e.y+r),fill=255)
        self.canvas.create_oval(e.x-r,e.y-r,e.x+r,e.y+r,fill='white',outline='')
    def move(self,e):
        if self.busy or not self.last or self.source!='draw':return
        ImageDraw.Draw(self.img).line([self.last,(e.x,e.y)],fill=255,width=20)
        self.canvas.create_line(*self.last,e.x,e.y,fill='white',width=20,capstyle='round',joinstyle='round')
        self.last=(e.x,e.y)
    def refresh(self):
        if self.busy or self.source=='exact': return
        try:
            self.raw=preprocess(self.img,self.invert.get() if self.source=='upload' else False)
            self.show(self.raw)
        except ValueError: self.raw=None; self.show(Image.new('L',(28,28)))
    def upload(self):
        if self.busy:return
        p=filedialog.askopenfilename(filetypes=[('Image','*.png *.jpg *.jpeg *.bmp *.webp'),('All files','*.*')])
        if not p:return
        try:
            self.img=Image.open(p).convert('L'); self.source='upload'
            self.redraw_canvas(self.img); self.refresh()
            self.status.set('Upload ready. Check polarity, preview and label.')
        except Exception as e:messagebox.showerror('Image',str(e))
    def append(self,s):
        self.log.config(state='normal'); self.log.insert('end',s+'\n'); self.log.see('end'); self.log.config(state='disabled')
    def run_hw(self):
        if self.busy:return
        self.refresh()
        try:
            if self.raw is None: raise ValueError('No digit available.')
            label=int(self.label.get())
            if not 0<=label<=9: raise ValueError('Enter true digit 0–9.')
            bits=self.bits.get(); skip=self.skip.get(); p=pack(self.raw); ref=infer(p,bits,skip)
        except Exception as e:messagebox.showerror('Input',str(e)); return
        if not messagebox.askokcancel('Physical switch',f'Set SW0 to {0 if bits==4 else 1} and close other serial terminals.\nRun INT{bits}?'):return
        self.busy=True; self.run.state(['disabled']); self.status.set('Sending image; waiting for FPGA...')
        for var in self.metrics.values(): var.set('—')
        port=self.port.get().strip()
        def worker():
            try: self.q.put(('result',(hardware(port,p,bits,label,skip,lambda s:self.q.put(('log',s))),ref)))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def poll(self):
        while not self.q.empty():
            k,v=self.q.get()
            if k=='log':self.append(v)
            else:
                self.busy=False; self.run.state(['!disabled'])
                if k=='error':
                    self.status.set('Hardware response unavailable'); self.append('ERROR: '+v)
                    messagebox.showerror('UART',v)
                else:
                    r,ref=v
                    mismatch=sum(a!=b for key in ('hidden','logits') for a,b in zip(r[key],ref[key]))
                    mismatch+=int(r['pred']!=ref['pred'])+int(r['cycles']!=ref['cycles'])
                    for name,value in zip(self.metrics,(r['pred'],ref['pred'],r['cycles'],f"{r['cycles']/100:.2f}",'PASS' if not mismatch else 'FAIL')):self.metrics[name].set(value)
                    self.append('PYTHON logits: '+str(ref['logits']))
                    self.append('PYTHON hidden: '+str(ref['hidden']))
                    self.append('PYTHON cycles: '+str(ref['cycles'])+' | mismatches: '+str(mismatch))
                    self.status.set(('Correct class' if r['pred']==r['label'] else 'Misclassified')+' | reference '+('PASS' if mismatch==0 else 'FAIL'))
        self.after(100,self.poll)
if __name__=='__main__': App().mainloop()
