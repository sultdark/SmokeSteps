"""Offline native Windows prototype. Run with Python 3.11 or 3.12 (64 bit)."""
import os
import sys

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['MPLBACKEND'] = 'Agg'


def offline_guard(event, args):
    # Defense in depth for Python socket APIs. The application opens no server.
    if event in ('socket.connect', 'socket.bind', 'socket.getaddrinfo'):
        raise PermissionError('Network access is disabled in Smoking Monitor.')


sys.addaudithook(offline_guard)

import argparse
import queue
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from engine import SessionEngine
from storage import (Store, data_home, load_settings, save_settings, bounds,
                     metrics, insights, export_csv, export_report)


BG, PANEL, FIELD, TEXT, MUTED, TEAL = '#101b26', '#192936', '#233846', '#edf5f5', '#a8bdc7', '#4bdbbd'


class Worker(threading.Thread):
    def __init__(self, root, settings, events, commands, stop):
        super().__init__(daemon=True)
        self.root, self.settings = root, settings.copy()
        self.events, self.commands, self.stop = events, commands, stop
        self.frames = queue.Queue(maxsize=1)

    def emit(self, kind, value):
        self.events.put((kind,value))

    def run(self):
        capture = joint_capture = vision = recorder = store = engine = None
        coverage_id = None
        last_visible = last_heartbeat = 0
        cal = None
        try:
            self.emit('status', 'Loading local vision models…')
            import cv2
            from vision import Vision, PersonalModel, Recorder
            vision = Vision()
            model = PersonalModel(self.root)
            self.emit('model', (model.model is not None,model.summary(),model.validation))
            store = Store(self.root)
            from joints import JointBook, SlotTracker
            joint_tracker = SlotTracker(JointBook(store.db))
            def save_session(session,status):
                store.save_session(session,status)
                joint_tracker.save_session(session,status)
            engine = SessionEngine(save_session)
            recorder = Recorder(self.root)
            # DirectShow avoids network URLs and limits input to a device index.
            backend = cv2.CAP_DSHOW if sys.platform=='win32' else cv2.CAP_ANY
            capture = cv2.VideoCapture(int(self.settings['camera']), backend)
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
            if not capture.isOpened():
                raise RuntimeError('Camera could not open. Close other camera apps, enable Windows camera access for desktop apps, or try camera 1.')
            joint_index=int(self.settings.get('joint_camera',-1))
            if joint_index>=0 and joint_index!=int(self.settings['camera']):
                joint_capture=cv2.VideoCapture(joint_index,backend)
                if not joint_capture.isOpened():
                    raise RuntimeError('Resting-area camera could not open. Set its index to -1 to use the main camera.')
            self.emit('status', 'Monitoring · waiting for a visible face')
            count = failures = 0
            while not self.stop.is_set():
                begin = time.monotonic()
                while True:
                    try:
                        cmd, value = self.commands.get_nowait()
                    except queue.Empty:
                        break
                    if cmd == 'joint_reset':
                        engine.finish('resting area changed')
                        joint_tracker = SlotTracker(JointBook(store.db))
                    elif cmd == 'settings':
                        self.settings = value.copy()
                        if not self.settings['record_video']:
                            recorder.close()
                        recorder.cleanup(self.settings['retention_hours'],self.settings['storage_mb'])
                    elif cmd == 'delete_video':
                        recorder.delete_all()
                        self.emit('notice', 'All managed video clips were deleted.')
                    elif cmd == 'calibrate':
                        if cal:
                            self.emit('notice','A calibration block is already running.')
                            continue
                        engine.finish('calibration')
                        if coverage_id:
                            store.heartbeat(coverage_id,last_visible)
                        coverage_id = None
                        cal = {'label':value,'end':time.monotonic()+20,'x':[], 'last':0}
                    elif cmd == 'train':
                        if cal:
                            self.emit('notice','Wait for the current calibration block to finish.')
                            continue
                        engine.finish('model training')
                        if coverage_id:
                            store.heartbeat(coverage_id,last_visible)
                        coverage_id = None
                        try:
                            score = model.train()
                            self.emit('notice',f'Local model trained. Block holdout balanced accuracy: {score:.0%}. This is a small calibration check, not real-world accuracy.')
                        except ValueError as exc:
                            self.emit('notice',str(exc))
                        self.emit('model',(model.model is not None,model.summary(),model.validation))
                ok, frame = capture.read()
                if not ok:
                    failures += 1
                    if failures >= 3:
                        raise RuntimeError('Camera stopped returning frames. Monitoring has stopped; reconnect the camera and start again.')
                    self.stop.wait(.1)
                    continue
                failures = 0
                now = time.time()
                mono = time.monotonic()
                joint_image=frame
                if joint_capture:
                    joint_ok,joint_image=joint_capture.read()
                    if not joint_ok:
                        raise RuntimeError('Resting-area camera disconnected. Monitoring stopped to avoid incorrect attribution.')
                self.joint_frame=cv2.resize(joint_image,(640,360))
                previous_candidate=joint_tracker.candidate
                joint_tracker.observe(self.joint_frame,now)
                if previous_candidate != joint_tracker.candidate:
                    engine.finish('joint attribution changed')
                features, near, overlay = vision.extract(frame)
                score = 0.0
                mode = 'calibrated' if model.model is not None else 'possible'
                if cal:
                    if features is not None and mono-cal['last'] >= .3:
                        cal['x'].append(features)
                        cal['last'] = mono
                    remain = max(0, cal['end']-mono)
                    status = f"Calibration: {'smoking pose' if cal['label'] else 'other activity'} · {remain:.0f}s · {len(cal['x'])} samples"
                    if mono >= cal['end']:
                        amount = model.add_block(cal['x'],cal['label'])
                        cal = None
                        self.emit('notice',f'Saved {amount} local feature samples. Each usable block needs at least 20 samples.')
                        self.emit('model',(model.model is not None,model.summary(),model.validation))
                else:
                    if features is not None:
                        score = model.score(features) if model.model is not None else float(near)
                        # The visual classifier and physical gesture must agree.
                        detected = bool(near and (mode=='possible' or score>=self.settings['threshold']))
                        if coverage_id is None:
                            coverage_id = store.begin_coverage(now)
                            last_heartbeat = now
                        last_visible = now
                        if now-last_heartbeat >= 3:
                            store.heartbeat(coverage_id,now)
                            last_heartbeat = now
                        engine.update(now,detected,score,mode)
                        status = ('Calibrated gesture' if mode=='calibrated' else 'Possible hand-to-mouth gesture') if detected else 'Monitoring · face visible'
                    else:
                        if coverage_id:
                            store.heartbeat(coverage_id,last_visible)
                            coverage_id = None
                        engine.update(now,None,0,mode)
                        status = 'Face outside view · observation paused'
                # Optional raw video is written before the preview annotation.
                try:
                    recorder.write(frame,self.settings['record_video'],
                                   self.settings['retention_hours'],self.settings['storage_mb'])
                    if count % 240 == 0:
                        recorder.cleanup(self.settings['retention_hours'],self.settings['storage_mb'])
                except OSError as exc:
                    recorder.close()
                    self.settings['record_video'] = False
                    self.emit('recording_failed',str(exc))
                if overlay:
                    x,y,r,physical_near = overlay
                    color = (170,220,70) if physical_near else (140,140,140)
                    cv2.circle(frame,(x,y),r,color,1)
                rgb = cv2.cvtColor(cv2.flip(frame,1),cv2.COLOR_BGR2RGB)
                if self.frames.full():
                    try:
                        self.frames.get_nowait()
                    except queue.Empty:
                        pass
                self.frames.put_nowait(rgb)
                active = engine.active
                if count % 3 == 0:
                    self.emit('live',(status, active.puffs if active else len(engine.pending),
                                      active is not None, score, mode))
                count += 1
                self.stop.wait(max(0,.1-(time.monotonic()-begin)))
        except Exception as exc:
            self.emit('error',str(exc))
            (self.root/'last_error.txt').write_text(traceback.format_exc(),encoding='utf-8')
        finally:
            try:
                if cal and cal['x']:
                    self.emit('notice','Unfinished calibration block discarded. Earlier completed blocks are saved.')
                if engine:
                    engine.finish('monitoring stopped')
                if coverage_id:
                    store.heartbeat(coverage_id,last_visible)
                if recorder:
                    recorder.close()
                if capture:
                    capture.release()
                if joint_capture:
                    joint_capture.release()
                if vision:
                    vision.close()
                if store:
                    store.close()
            finally:
                self.emit('stopped',None)


class Application:
    def __init__(self, root, home, demo=False):
        self.root, self.home, self.demo = root, home, demo
        self.settings = load_settings(home)
        self.store = Store(home)
        self.store.recover()
        self.worker = None
        self.stop_event = threading.Event()
        self.events, self.commands = queue.Queue(), queue.Queue()
        self.closing = False
        self.period = tk.StringVar(value='Today')
        self.days = {'Today':1, '7 days':7, '30 days':30, '365 days':365}
        self.status = tk.StringVar(value='Ready · camera off')
        self.model_text = tk.StringVar(value='Possible-gesture mode · calibration recommended')
        self.block_text = tk.StringVar(value='Completed blocks: smoking pose 0 · other activity 0')
        self.live_text = tk.StringVar(value='No active session')
        self.notice = tk.StringVar(value='Start the camera, sit in view, then complete personal calibration.')
        self.root.title('Smoking Monitor · Offline prototype'+(' · DEMO DATA' if demo else ''))
        width = min(1180, max(960,self.root.winfo_screenwidth()-80))
        height = min(860, max(680,self.root.winfo_screenheight()-90))
        self.window_height = height
        self.wrap = min(1050,width-100)
        self.root.geometry(f'{width}x{height}')
        self.root.minsize(min(1000,width),min(760,height))
        self.root.configure(bg=BG)
        self.root.protocol('WM_DELETE_WINDOW',self.close)
        self._style()
        self._build()
        self.refresh()
        self._poll()
        self.root.after(1000,self.maintenance)

    def _style(self):
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('.',background=PANEL,foreground=TEXT,font=('Segoe UI',10))
        style.configure('TFrame',background=BG)
        style.configure('Panel.TFrame',background=PANEL)
        style.configure('TLabel',background=BG,foreground=TEXT)
        style.configure('Muted.TLabel',foreground=MUTED)
        style.configure('TButton',background=FIELD,foreground=TEXT,padding=(12,8),borderwidth=0)
        style.map('TButton',background=[('active','#365160'),('disabled',PANEL)],foreground=[('disabled','#69818d')])
        style.configure('Accent.TButton',background='#147d6c',foreground='white')
        style.map('Accent.TButton',background=[('active','#219a85')])
        style.configure('TNotebook',background=BG,borderwidth=0)
        style.configure('TNotebook.Tab',background=PANEL,padding=(18,10),foreground=MUTED)
        style.map('TNotebook.Tab',background=[('selected',FIELD)],foreground=[('selected',TEAL)])
        style.configure('Treeview',background=PANEL,fieldbackground=PANEL,foreground=TEXT,rowheight=29,borderwidth=0)
        style.configure('Treeview.Heading',background=FIELD,foreground=TEXT,padding=6)
        style.map('Treeview',background=[('selected','#147d6c')])
        style.configure('TCombobox',fieldbackground=FIELD,background=FIELD,foreground=TEXT,arrowcolor=TEAL)
        style.map('TCombobox',fieldbackground=[('readonly',FIELD)],foreground=[('readonly',TEXT)])
        style.configure('TCheckbutton',background=BG,foreground=TEXT)
        self.root.option_add('*TCombobox*Listbox.background',FIELD)
        self.root.option_add('*TCombobox*Listbox.foreground',TEXT)

    def _build(self):
        shell = ttk.Frame(self.root,padding=22)
        shell.pack(fill='both',expand=True)
        top = ttk.Frame(shell)
        top.pack(fill='x')
        ttk.Label(top,text='SMOKING MONITOR',font=('Segoe UI',22,'bold')).pack(side='left')
        ttk.Label(top,text='LOCAL PROCESSING  /  EXPERIMENTAL'+('  /  DEMO DATA' if self.demo else ''),foreground=TEAL).pack(side='right')
        ttk.Label(shell,text='Understand your patterns. Keep your data on your computer.',style='Muted.TLabel').pack(anchor='w',pady=(3,15))
        body = ttk.Frame(shell)
        body.pack(fill='x')
        body.columnconfigure(0,weight=3)
        body.columnconfigure(1,weight=2)
        preview_height = max(170,min(290,self.window_height-570))
        self.preview = tk.Canvas(body,width=610,height=preview_height,bg='#09131d',highlightthickness=0)
        self.preview.grid(row=0,column=0,sticky='nsew')
        self.preview.create_text(305,preview_height/2,text='Camera is off\nVideo recording is off by default',fill=MUTED,font=('Segoe UI',14),justify='center')
        controls = ttk.Frame(body,padding=(20,6,0,0))
        controls.grid(row=0,column=1,sticky='nsew')
        ttk.Label(controls,textvariable=self.status,foreground=TEAL,wraplength=390,font=('Segoe UI',13,'bold')).pack(anchor='w')
        ttk.Label(controls,textvariable=self.model_text,wraplength=390,style='Muted.TLabel').pack(anchor='w',pady=(12,0))
        ttk.Label(controls,textvariable=self.live_text,wraplength=390).pack(anchor='w',pady=12)
        buttons = ttk.Frame(controls)
        buttons.pack(fill='x',pady=6)
        self.start_button = ttk.Button(buttons,text='Start camera',style='Accent.TButton',command=self.start)
        self.start_button.pack(side='left')
        self.stop_button = ttk.Button(buttons,text='Stop',command=self.stop,state='disabled')
        self.stop_button.pack(side='left',padx=8)
        ttk.Label(controls,text='Counts are session estimates. Open Joint tracking under Session history to associate resumed sessions with persistent joint IDs.',wraplength=390,style='Muted.TLabel').pack(anchor='w',pady=12)
        ttk.Label(shell,textvariable=self.notice,wraplength=1100,foreground=MUTED).pack(fill='x',pady=12)
        tabs = ttk.Notebook(shell)
        tabs.pack(fill='both',expand=True)
        overview, calibration, history, privacy = [ttk.Frame(tabs,padding=14) for _ in range(4)]
        for tab,title in zip((overview,calibration,history,privacy),('Overview','Personal calibration','Session history','Privacy & storage')):
            tabs.add(tab,text=title)
        row = ttk.Frame(overview)
        row.pack(fill='x')
        ttk.Label(row,text='Period').pack(side='left')
        choice = ttk.Combobox(row,textvariable=self.period,values=list(self.days),state='readonly',width=12)
        choice.pack(side='left',padx=10)
        choice.bind('<<ComboboxSelected>>',lambda _:self.refresh())
        ttk.Button(row,text='Export report',command=self.report).pack(side='right')
        metrics_row = ttk.Frame(overview)
        metrics_row.pack(fill='x',pady=12)
        self.metric_labels = []
        for title in ('Possible sessions','Calibrated sessions','Logged sessions','Observed hours'):
            card = tk.Frame(metrics_row,bg=PANEL,padx=15,pady=10)
            card.pack(side='left',fill='x',expand=True,padx=(0,8))
            tk.Label(card,text=title,bg=PANEL,fg=MUTED,font=('Segoe UI',10)).pack(anchor='w')
            val = tk.Label(card,text='0',bg=PANEL,fg=TEAL,font=('Segoe UI',23,'bold'))
            val.pack(anchor='w')
            self.metric_labels.append(val)
        ttk.Label(overview,text='LAST 7 CALENDAR DAYS · possible + calibrated sessions',style='Muted.TLabel').pack(anchor='w')
        self.chart = tk.Canvas(overview,height=110,bg=BG,highlightthickness=0)
        self.chart.pack(fill='x')
        self.chart.bind('<Configure>',lambda _:self.draw_chart())
        self.insight_text = tk.Text(overview,height=4,bg=BG,fg=MUTED,wrap='word',font=('Segoe UI',10),relief='flat')
        self.insight_text.pack(fill='both',expand=True,pady=(5,0))
        ttk.Label(calibration,text='Teach the system your camera angle and gestures',font=('Segoe UI',15,'bold')).pack(anchor='w')
        instructions = ('1. Start the camera. Keep your face and hands visible, with stable lighting.\n'
                        '2. Record two 20-second smoking-pose blocks. Use an unlit cigarette and repeat your usual hand-to-mouth motions; no extra smoking is needed.\n'
                        '3. Record two other-activity blocks: drink, eat, use your phone, touch your face and rest. Vary poses between blocks.\n'
                        '4. Train locally. A held-out block from each class checks separation before activation. Test during normal activity afterward.\n\n'
                        'Session logging pauses during calibration. Samples are reduced local visual features and remain personal data. Changing samples requires retraining.')
        ttk.Label(calibration,text=instructions,wraplength=self.wrap,justify='left').pack(anchor='w',pady=12)
        ttk.Label(calibration,textvariable=self.block_text,foreground=TEAL).pack(anchor='w',pady=5)
        cbtn = ttk.Frame(calibration)
        cbtn.pack(fill='x',pady=12)
        for title,command in [('Record smoking pose · 20s',lambda:self.calibrate(1)),('Record other activity · 20s',lambda:self.calibrate(0)),('Train local model',self.train)]:
            ttk.Button(cbtn,text=title,command=command).pack(side='left',padx=(0,8))
        ttk.Button(calibration,text='Delete calibration & model',command=self.clear_calibration).pack(anchor='w')
        header = ttk.Frame(history)
        header.pack(fill='x',pady=(0,10))
        ttk.Label(header,text='All sessions · newest first',style='Muted.TLabel').pack(side='left')
        ttk.Button(header,text='Joint tracking',command=self.open_joints).pack(side='left',padx=12)
        ttk.Button(header,text='Export CSV',command=self.csv).pack(side='right')
        tableframe = ttk.Frame(history)
        tableframe.pack(fill='both',expand=True)
        cols = ('id','start','duration','puffs','mode','status')
        self.table = ttk.Treeview(tableframe,columns=cols,show='headings',height=9)
        for col,title,width in zip(cols,('ID','Local start time','Minutes*','Gestures','Detection mode','End reason'),(50,190,75,80,120,190)):
            self.table.heading(col,text=title)
            self.table.column(col,width=width,anchor='w')
        scrollbar = ttk.Scrollbar(tableframe,orient='vertical',command=self.table.yview)
        self.table.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right',fill='y')
        self.table.pack(fill='both',expand=True)
        ttk.Label(history,text='*Time from first to last detected gesture; start and end are approximate.',style='Muted.TLabel').pack(anchor='w',pady=8)
        self.record_var = tk.BooleanVar(value=self.settings['record_video'])
        self.camera_var = tk.StringVar(value=str(self.settings['camera']))
        self.hours_var = tk.StringVar(value=str(self.settings['retention_hours']))
        self.budget_var = tk.StringVar(value=str(self.settings['storage_mb']))
        self.threshold_var = tk.StringVar(value=str(self.settings['threshold']))
        ttk.Label(privacy,text='Local files only · no accounts or subscriptions',font=('Segoe UI',15,'bold')).pack(anchor='w')
        ttk.Label(privacy,text=f'Data folder: {self.home}',wraplength=1050,style='Muted.TLabel').pack(anchor='w',pady=8)
        settings_row = ttk.Frame(privacy)
        settings_row.pack(fill='x',pady=5)
        for label,var,values,width in [('Camera',self.camera_var,('0','1','2','3'),5),('Retention hours',self.hours_var,('1','24','48','168','720'),6),('Video budget MB',self.budget_var,('128','512','1024','4096'),7),('Model threshold',self.threshold_var,('0.60','0.70','0.75','0.80','0.90'),6)]:
            ttk.Label(settings_row,text=label).pack(side='left',padx=(0,5))
            ttk.Combobox(settings_row,textvariable=var,values=values,state='readonly',width=width).pack(side='left',padx=(0,15))
        ttk.Checkbutton(privacy,text='Save local video clips (no audio; off by default)',variable=self.record_var).pack(anchor='w',pady=8)
        ttk.Label(privacy,text='Retention removes expired managed video while this app is open. If the app is closed, cleanup runs on the next launch. Oldest clips are also removed to enforce the video budget. History and calibration stay until you delete them. Exported copies are outside automatic cleanup.',wraplength=1050,style='Muted.TLabel').pack(anchor='w',pady=5)
        pbtn = ttk.Frame(privacy)
        pbtn.pack(fill='x',pady=12)
        for title,command in [('Apply settings',self.apply_settings),('Open data folder',self.open_folder),('Delete all video',self.delete_video),('Delete history',self.clear_history)]:
            ttk.Button(pbtn,text=title,command=command).pack(side='left',padx=(0,8))
        ttk.Label(privacy,text='Camera changes take effect after Stop → Start. No monitoring occurs while the laptop is asleep or the app is closed.',wraplength=1050,style='Muted.TLabel').pack(anchor='w')

    def open_joints(self):
        from joint_ui import JointWindow
        JointWindow(self)

    def start(self):
        if self.demo:
            self.notice.set('DEMO: simulated history only. Close and launch normally to use the real camera.')
            return
        if self.worker and self.worker.is_alive():
            return
        self.apply_settings()
        self.stop_event = threading.Event()
        self.commands = queue.Queue()
        self.worker = Worker(self.home,self.settings,self.events,self.commands,self.stop_event)
        self.worker.start()
        self.start_button.configure(state='disabled')
        self.stop_button.configure(state='normal')

    def stop(self):
        if self.worker:
            self.stop_event.set()
            self.status.set('Stopping camera…')
            self.stop_button.configure(state='disabled')

    def active(self):
        return bool(self.worker and self.worker.is_alive())

    def calibrate(self,label):
        if not self.active():
            self.notice.set('Start the camera before calibration.')
            return
        self.commands.put(('calibrate',label))

    def train(self):
        if not self.active():
            self.notice.set('Start the camera before training the local model.')
            return
        self.commands.put(('train',None))

    def require_stopped(self):
        if self.active():
            self.notice.set('Stop the camera before deleting history or calibration.')
            return False
        return True

    def clear_calibration(self):
        if self.require_stopped() and messagebox.askyesno('Delete calibration','Delete all calibration features and the personal model?'):
            (self.home/'calibration.json').unlink(missing_ok=True)
            self.model_text.set('Possible-gesture mode · calibration recommended')
            self.block_text.set('Completed blocks: smoking pose 0 · other activity 0')

    def clear_history(self):
        if self.require_stopped() and messagebox.askyesno('Delete history','Permanently delete all session history and observation times? Exported copies are kept.'):
            self.store.clear()
            self.refresh()

    def delete_video(self):
        if not messagebox.askyesno('Delete videos','Delete all managed local videos? Recording will be switched off. Exported copies are kept.'):
            return
        self.record_var.set(False)
        self.apply_settings()
        if self.active():
            self.commands.put(('delete_video',None))
        else:
            for path in (self.home/'video').glob('clip_*.avi'):
                path.unlink()
            self.notice.set('All managed video clips deleted.')

    def apply_settings(self):
        self.settings.update(camera=int(self.camera_var.get()),record_video=self.record_var.get(),
                             retention_hours=int(self.hours_var.get()),storage_mb=int(self.budget_var.get()),
                             threshold=float(self.threshold_var.get()))
        save_settings(self.home,self.settings)
        if self.active():
            self.commands.put(('settings',self.settings.copy()))
        self.notice.set('Settings saved. Video '+('recording enabled.' if self.settings['record_video'] else 'recording is off.'))

    def open_folder(self):
        if sys.platform=='win32':
            os.startfile(self.home)
        else:
            self.notice.set(f'Data folder: {self.home}')

    def csv(self):
        path = filedialog.asksaveasfilename(title='Export all sessions',defaultextension='.csv',initialfile='smoking_sessions.csv',filetypes=[('CSV','*.csv')])
        if path:
            export_csv(self.store,path)
            self.notice.set('CSV exported: '+path)

    def report(self):
        days = self.days[self.period.get()]
        path = filedialog.asksaveasfilename(title='Export offline HTML report',defaultextension='.html',initialfile=f'smoking_report_{days}days.html',filetypes=[('HTML report','*.html')])
        if path:
            export_report(self.store,path,days)
            self.notice.set('Offline report exported. Open it in your browser or print it to PDF: '+path)

    def refresh(self):
        rows, cov = self.store.rows(), self.store.coverage()
        self.cached_rows = rows
        m = metrics(rows,cov,*bounds(self.days[self.period.get()]))
        for label,value in zip(self.metric_labels,(m['possible'],m['calibrated'],m['sessions'],f"{m['hours']:.2f}")):
            label.configure(text=str(value))
        self.insight_text.configure(state='normal')
        self.insight_text.delete('1.0','end')
        self.insight_text.insert('1.0','\n'.join(insights(rows,cov,self.days[self.period.get()])))
        self.insight_text.configure(state='disabled')
        selected=self.table.selection()
        self.table.delete(*self.table.get_children())
        for r in rows[:2000]:
            self.table.insert('', 'end',iid=str(r['id']),values=(r['id'],datetime.fromtimestamp(r['start']).strftime('%Y-%m-%d %H:%M:%S'),
                                               f"{(r['end']-r['start'])/60:.1f}",r['puffs'],r['mode'],r['status']))
        if selected and self.table.exists(selected[0]):
            self.table.selection_set(selected)
        self.draw_chart()

    def draw_chart(self):
        if not hasattr(self,'chart'):
            return
        c = self.chart
        c.delete('all')
        width = max(c.winfo_width(),700)
        counts = []
        for offset in range(6,-1,-1):
            start,end = bounds(1,offset)
            values = [r for r in getattr(self,'cached_rows',[]) if start <= r['start'] < end]
            counts.append((start,sum(r['mode']=='possible' for r in values),sum(r['mode']=='calibrated' for r in values)))
        maximum = max([p+k for _,p,k in counts]+[1])
        for i,(start,p,k) in enumerate(counts):
            x = (i+.5)*width/7
            bh = (p+k)/maximum*65
            kh = k/maximum*65
            if bh:
                c.create_rectangle(x-22,80-bh,x+22,80,fill='#536979',outline='')
            if kh:
                c.create_rectangle(x-22,80-kh,x+22,80,fill=TEAL,outline='')
            c.create_text(x,80-bh-10,text=str(p+k),fill=TEXT,font=('Segoe UI',9))
            c.create_text(x,99,text=datetime.fromtimestamp(start).strftime('%a %d'),fill=MUTED,font=('Segoe UI',9))

    def maintenance(self):
        if self.closing:
            return
        if not self.active():
            # No heavy vision import is needed to enforce retention on launch.
            try:
                folder = self.home/'video'
                files = sorted(folder.glob('clip_*.avi'),key=lambda p:p.stat().st_mtime)
                for p in files.copy():
                    if time.time()-p.stat().st_mtime >= self.settings['retention_hours']*3600:
                        p.unlink()
                        files.remove(p)
                total = sum(p.stat().st_size for p in files)
                for p in files:
                    if total <= self.settings['storage_mb']*1024*1024:
                        break
                    size = p.stat().st_size
                    p.unlink()
                    total -= size
            except OSError as exc:
                self.notice.set('Video cleanup could not finish: '+str(exc))
        self.refresh()
        self.root.after(3000,self.maintenance)

    def _poll(self):
        try:
            while True:
                kind,value = self.events.get_nowait()
                if kind=='status':
                    self.status.set(value)
                elif kind=='live':
                    status,puffs,active,score,mode = value
                    self.status.set(status)
                    self.live_text.set(f"{'Active session' if active else 'Candidate gestures'}: {puffs}"+
                                       (f' · model score {score:.0%}' if mode=='calibrated' else ''))
                elif kind=='model':
                    trained,blocks,score = value
                    self.model_text.set(f'Personal model active · holdout {score:.0%}' if trained else 'Possible-gesture mode · calibration recommended')
                    self.block_text.set(f'Completed blocks: smoking pose {blocks[0]} · other activity {blocks[1]}')
                elif kind=='notice':
                    self.notice.set(value)
                elif kind=='recording_failed':
                    self.record_var.set(False)
                    self.settings['record_video'] = False
                    save_settings(self.home,self.settings)
                    self.notice.set(value)
                elif kind=='error':
                    self.notice.set('Monitoring stopped: '+value)
                elif kind=='stopped':
                    self.status.set('Camera off')
                    self.live_text.set('No active session')
                    self.start_button.configure(state='normal')
                    self.stop_button.configure(state='disabled')
                    self.preview.delete('all')
                    self.preview.create_text(self.preview.winfo_width()/2,self.preview.winfo_height()/2,
                                             text='Camera is off',fill=MUTED,font=('Segoe UI',14))
                    self.refresh()
        except queue.Empty:
            pass
        if self.worker and self.worker.is_alive():
            try:
                frame = self.worker.frames.get_nowait()
                from PIL import Image, ImageTk
                im = Image.fromarray(frame)
                im.thumbnail((max(10,self.preview.winfo_width()),max(10,self.preview.winfo_height())))
                self.tkimage = ImageTk.PhotoImage(im)
                self.preview.delete('all')
                self.preview.create_image(self.preview.winfo_width()/2,self.preview.winfo_height()/2,image=self.tkimage)
            except queue.Empty:
                pass
        if self.closing and not self.active():
            self.store.close()
            self.root.destroy()
            return
        self.root.after(80,self._poll)

    def close(self):
        self.closing = True
        self.stop()
        self.root.title('Smoking Monitor · releasing camera…')


def lock_instance(home):
    lock = open(home/'.instance.lock','a+b')
    lock.seek(0)
    lock.write(b'0')
    lock.flush()
    lock.seek(0)
    try:
        if sys.platform=='win32':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
    except OSError:
        lock.close()
        raise RuntimeError('Smoking Monitor is already open for this user.')
    return lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--demo',action='store_true',help='Temporary synthetic history; camera disabled')
    parser.add_argument('--data-dir',type=Path,help='Override local data location')
    args = parser.parse_args()
    temporary = None
    if args.demo:
        import tempfile
        temporary = tempfile.TemporaryDirectory(prefix='smoking-monitor-demo-')
        home = Path(temporary.name)
    else:
        home = args.data_dir or data_home()
        home.mkdir(parents=True,exist_ok=True)
    instance_lock = lock_instance(home)
    if args.demo:
        from engine import Session
        demo_store = Store(home)
        for offset in range(7):
            start,_ = bounds(1,offset)
            c = demo_store.begin_coverage(start+9*3600)
            demo_store.heartbeat(c,start+14*3600)
            for i in range(2+offset%4):
                t = start+(9+i)*3600
                demo_store.save_session(Session(t,t+180,7,.87,'calibrated' if i%2 else 'possible'),'demo')
        demo_store.close()
    root = tk.Tk()
    try:
        app = Application(root,home,args.demo)
        root.mainloop()
    finally:
        instance_lock.close()
        if temporary:
            temporary.cleanup()


if __name__=='__main__':
    main()
