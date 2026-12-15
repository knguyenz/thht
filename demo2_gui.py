"""Interactive English text input/output for the existing NR LDPC simulation.

Tkinter is part of the standard Windows Python installer. The worker runs the
same demo2 function as the CLI; Tk widgets are updated only on the UI thread.
"""
from datetime import datetime
from pathlib import Path
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from tkinter.scrolledtext import ScrolledText

from text_payload import load_sample_text, text_to_payload


class Demo2App:
    def __init__(self, root, output_root=None, ebn0=2., seed=20261126):
        self.root = root
        self.output_root = Path(output_root or Path(__file__).parent/'results'/'text_demo')
        self.events = queue.Queue()
        self.seed = seed
        self.running = False
        self.last_output = None
        self.last_trace = None
        root.title('Demo 2 — 5G NR LDPC Text Transmission')
        width = min(1280, root.winfo_screenwidth()-80)
        height = min(900, root.winfo_screenheight()-100)
        root.geometry(f'{width}x{height}')
        root.minsize(900, 600)
        style = ttk.Style(root)
        style.configure('Title.TLabel', font=('Segoe UI', 17, 'bold'))
        style.configure('Summary.TLabel', font=('Segoe UI', 10))
        frame = ttk.Frame(root, padding=14)
        frame.pack(fill='both', expand=True)
        frame.columnconfigure(0,weight=1)
        frame.rowconfigure(4,weight=1)
        ttk.Label(frame, text='5G NR LDPC — Text Input / Output', style='Title.TLabel').grid(row=0,column=0,sticky='w')
        ttk.Label(frame, text='Enter any UTF-8 message. The NR configuration follows the actual payload length.').grid(row=1,column=0,sticky='w',pady=(2,10))
        toolbar = ttk.Frame(frame)
        toolbar.grid(row=2,column=0,sticky='ew')
        self.run_button = ttk.Button(toolbar, text='Run transmission', command=self.run)
        self.run_button.pack(side='left')
        self.sample_button = ttk.Button(toolbar, text='Load sample (10,000 bits)', command=self.load_sample)
        self.sample_button.pack(side='left', padx=8)
        self.file_button = ttk.Button(toolbar, text='Open UTF-8 file', command=self.load_file)
        self.file_button.pack(side='left')
        self.clear_button = ttk.Button(toolbar, text='Clear input', command=lambda:self.set_input(''))
        self.clear_button.pack(side='left', padx=8)
        ttk.Label(toolbar, text='Eb/N0 (dB):').pack(side='left', padx=(14,4))
        self.snr = tk.StringVar(value=f'{ebn0:g}')
        self.snr_entry = ttk.Combobox(toolbar, textvariable=self.snr, values=('2','-3','6','12'), width=7)
        self.snr_entry.pack(side='left')
        self.counts = tk.StringVar()
        ttk.Label(frame, textvariable=self.counts, style='Summary.TLabel').grid(row=3,column=0,sticky='w',pady=8)
        panes = ttk.Panedwindow(frame, orient='horizontal')
        panes.grid(row=4,column=0,sticky='nsew')
        left = ttk.Labelframe(panes, text='INPUT — Original UTF-8 text', padding=6)
        right = ttk.Labelframe(panes, text='OUTPUT — Actual decoded UTF-8 text', padding=6)
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        self.input_text = ScrolledText(left, wrap='word', font=('Segoe UI',11), undo=True)
        self.input_text.pack(fill='both', expand=True)
        self.input_text.bind('<<Modified>>', self.update_counts)
        output_tabs = ttk.Notebook(right)
        output_tabs.pack(fill='both', expand=True)
        self.outputs = {}
        for key,title in [('noisy','After AWGN + decoding'),('noiseless','Noiseless verification')]:
            tab = ttk.Frame(output_tabs)
            output_tabs.add(tab,text=title)
            box = ScrolledText(tab, wrap='word', font=('Segoe UI',11), state='disabled')
            box.pack(fill='both', expand=True)
            self.outputs[key] = box
        self.summary = tk.StringVar(value='No transmission has been run.')
        self.summary_label = ttk.Label(frame,textvariable=self.summary,style='Summary.TLabel',wraplength=1100)
        self.summary_label.grid(row=5,column=0,sticky='w',pady=8)
        self.log = ScrolledText(frame, height=5, wrap='word', font=('Consolas',9), state='disabled')
        self.log.grid(row=6,column=0,sticky='ew')
        bottom = ttk.Frame(frame)
        bottom.grid(row=7,column=0,sticky='ew',pady=(8,0))
        self.status = tk.StringVar(value='Ready. Short text is accepted; padding is disclosed above.')
        ttk.Label(bottom,textvariable=self.status).pack(side='left')
        self.open_button = ttk.Button(bottom,text='Open saved results',command=self.open_results,state='disabled')
        self.open_button.pack(side='right')
        self.footer = ttk.Label(frame,text='A failed CRC means the displayed text is unverified. Invalid UTF-8 is shown with replacement characters.',
                                foreground='#8A4A12',wraplength=1100)
        self.footer.grid(row=8,column=0,sticky='w',pady=(6,0))
        frame.bind('<Configure>',lambda event: (
            self.summary_label.configure(wraplength=max(300,event.width-12)),
            self.footer.configure(wraplength=max(300,event.width-12))))
        self.load_sample()
        self.root.after(100,self.poll)

    @staticmethod
    def replace(widget, text):
        widget.configure(state='normal')
        widget.delete('1.0','end')
        widget.insert('1.0',text)
        widget.configure(state='disabled')

    def set_input(self,text):
        if self.running:
            return
        self.input_text.delete('1.0','end')
        self.input_text.insert('1.0',text)
        self.update_counts()

    def load_sample(self):
        self.set_input(load_sample_text())

    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[('UTF-8 text','*.txt'),('All files','*.*')])
        if path:
            try:
                self.set_input(Path(path).read_text(encoding='utf-8-sig'))
            except (OSError, UnicodeError) as exc:
                messagebox.showerror('Cannot open message',str(exc))

    def update_counts(self,event=None):
        try:
            _,meta = text_to_payload(self.input_text.get('1.0','end-1c'))
            self.counts.set(f"Text: {meta['text_bytes']:,} UTF-8 bytes / {meta['text_bits']:,} bits    |    "
                            f"Application padding: {meta['padding_bits']:,} bits    |    NR payload: {meta['payload_bits']:,} bits")
        except ValueError as exc:
            self.counts.set(str(exc))
        if self.last_trace is not None and not self.running:
            if self.input_text.get('1.0','end-1c') != self.last_trace['text']['original']:
                self.status.set('Input changed. Run again; the displayed output belongs to the previous input.')
        self.input_text.edit_modified(False)

    def run(self):
        if self.running:
            return
        text = self.input_text.get('1.0','end-1c')
        try:
            text_to_payload(text)
            snr = float(self.snr.get())
            # Avoid numerically extreme noise or accidental GUI input typos.
            if not -20 <= snr <= 30:
                raise ValueError('Choose Eb/N0 between -20 and 30 dB.')
        except ValueError as exc:
            messagebox.showerror('Invalid input',str(exc))
            return
        self.running = True
        self.last_trace = None
        self.last_output = None
        for w in [self.run_button,self.sample_button,self.file_button,self.clear_button,self.snr_entry]:
            w.configure(state='disabled')
        self.input_text.configure(state='disabled')
        self.open_button.configure(state='disabled')
        for box in self.outputs.values(): self.replace(box,'Running the actual NR link...')
        self.replace(self.log,'Encoding, transmitting, decoding, and verifying. First-run Numba compilation may take longer.')
        self.status.set('Running. The interface will update when the simulation finishes.')
        self.summary.set('Waiting for measured CRC, syndrome, iteration, and error results...')
        output = self.output_root/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        threading.Thread(target=self.worker,args=(text,snr,output),daemon=True).start()

    def worker(self,text,snr,output):
        try:
            from experiments import demo2
            trace = demo2(output,ebn0=snr,seed=self.seed,text=text,trace_check=0)
            self.events.put(('done',trace,output))
        except Exception as exc:
            self.events.put(('error',str(exc),output))

    def poll(self):
        try:
            kind,value,output = self.events.get_nowait()
        except queue.Empty:
            self.root.after(100,self.poll)
            return
        self.running = False
        for w in [self.run_button,self.sample_button,self.file_button,self.clear_button,self.snr_entry]:
            w.configure(state='normal')
        self.input_text.configure(state='normal')
        if kind == 'error':
            self.status.set('Simulation failed: '+value)
            self.summary.set('No successful result is claimed.')
            for box in self.outputs.values(): self.replace(box,'No completed output.')
            self.replace(self.log,value)
            messagebox.showerror('Simulation error',value)
        else:
            self.last_trace = value
            self.last_output = output
            self.open_button.configure(state='normal')
            for name,box in self.outputs.items(): self.replace(box,value['text'][name]['text'])
            m,r,t = value['parameters'],value['noisy'],value['text']['noisy']
            self.summary.set(f"BG{m['BG']} | {m['C']} code block(s) | Zc={m['Zc']} | K={m['K']} | "
                             f"G={m['G']} | Iterations: {r['iterations']}\n"
                             f"TB CRC: {'PASS' if r['tb_crc_ok'] else 'FAIL'} | "
                             f"Payload errors: {r['payload_bit_errors']} / {m['A']} | "
                             f"Text match: {'YES' if t['text_match'] else 'NO'} | UTF-8: {'valid' if t['valid_utf8'] else 'INVALID'}")
            self.replace(self.log,(output/'demo2_walkthrough.txt').read_text(encoding='utf-8'))
            self.status.set('Completed. '+('Verified payload recovery.' if r['tb_crc_ok'] and r['payload_match']
                                          else 'Decoding failed; displayed text is unverified.'))
        self.root.after(100,self.poll)

    def open_results(self):
        if self.last_output is not None:
            os.startfile(self.last_output)


def launch(output_root=None, ebn0=2., seed=20261126):
    root = tk.Tk()
    Demo2App(root,output_root=output_root,ebn0=ebn0,seed=seed)
    root.mainloop()


if __name__ == '__main__':
    launch()
