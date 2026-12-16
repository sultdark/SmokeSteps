import json
import time
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
from datetime import datetime
from joints import JointBook,measure
from storage import bounds


class JointWindow:
    def __init__(self,app):
        self.app=app
        self.book=JointBook(app.store.db)
        self.win=tk.Toplevel(app.root)
        self.win.title('Joint tracking · fixed resting areas · experimental')
        self.win.geometry('1000x800')
        self.win.configure(bg='#101b26')
        self.slot=tk.IntVar(value=1)
        self.source=tk.StringVar(value=str(app.settings.get('joint_camera',-1)))
        self.message=tk.StringVar(value='Start camera. Draw an area around an EMPTY plain resting surface, then capture its background.')
        self.totals=tk.StringVar()
        self.frame=None
        self.roi=None
        self.drag=None
        self.rectangle=None
        bar=ttk.Frame(self.win,padding=10);bar.pack(fill='x')
        ttk.Label(bar,text='Resting area').pack(side='left')
        ttk.Combobox(bar,textvariable=self.slot,values=[1,2,3],width=3,state='readonly').pack(side='left',padx=5)
        ttk.Label(bar,text='Camera index (-1 = main)').pack(side='left',padx=8)
        ttk.Combobox(bar,textvariable=self.source,values=['-1','0','1','2','3'],width=4,state='readonly').pack(side='left')
        ttk.Button(bar,text='Apply camera (restart required)',command=self.camera).pack(side='left',padx=8)
        self.canvas=tk.Canvas(self.win,width=640,height=360,bg='#09131d',highlightthickness=0)
        self.canvas.pack()
        self.canvas.bind('<ButtonPress-1>',self.begin)
        self.canvas.bind('<B1-Motion>',self.move)
        self.canvas.bind('<ButtonRelease-1>',self.end)
        buttons=ttk.Frame(self.win,padding=8);buttons.pack(fill='x')
        for title,fn in [('Capture empty area',self.background),('Register new joint',self.register),('Mark finished',self.finish),('Link selected history session',self.link),('Export joint CSV',self.export)]:
            ttk.Button(buttons,text=title,command=fn).pack(side='left',padx=3)
        ttk.Label(self.win,textvariable=self.message,wraplength=950).pack(fill='x',padx=12,pady=8)
        ttk.Label(self.win,textvariable=self.totals,wraplength=950).pack(fill='x',padx=12,pady=4)
        self.table=ttk.Treeview(self.win,columns=('id','slot','state','length','sessions'),show='headings',height=3)
        for c,title in zip(self.table['columns'],('Joint ID','Area','Status','Remaining length %','Linked sessions')):
            self.table.heading(c,text=title);self.table.column(c,width=150)
        self.table.pack(fill='both',expand=True,padx=12)
        row=ttk.Frame(self.win,padding=8);row.pack(fill='x')
        ttk.Button(row,text='Unlink selected history session',command=self.unlink).pack(side='left')
        ttk.Button(row,text='Delete all joint data',command=self.clear).pack(side='left',padx=8)
        ttk.Label(self.win,text='Experimental slot-based association. Length is relative geometry. Confirm finished status manually. See START_HERE for setup and limits.',wraplength=950).pack(fill='x',padx=12,pady=8)
        self.poll()

    def camera(self):
        from storage import save_settings
        self.app.settings['joint_camera']=int(self.source.get())
        save_settings(self.app.home,self.app.settings)
        self.message.set('Camera saved. Stop and start the main camera to apply. Use a different device index for a second close-up camera.')

    def begin(self,e):
        self.drag=(max(0,min(639,e.x)),max(0,min(359,e.y)))
    def move(self,e):
        if self.drag:
            x,y=self.drag
            self.roi=[min(x,e.x),min(y,e.y),max(x,e.x),max(y,e.y)]
    def end(self,e):
        self.move(e)
        if self.roi:
            self.roi=[max(0,min(v,640 if i%2==0 else 360)) for i,v in enumerate(self.roi)]
        self.drag=None

    def reset(self):
        if self.app.active():
            self.app.commands.put(('joint_reset',None))

    def background(self):
        if self.frame is None or not self.roi:
            self.message.set('Start the camera and draw an area first.');return
        x0,y0,x1,y1=self.roi
        if x1-x0<40 or y1-y0<20:
            self.message.set('Choose a larger area around the whole resting object.');return
        if not messagebox.askyesno('Empty background','Is the selected area empty? Reframing removes its current assignment while keeping history.',parent=self.win):
            return
        self.book.configure(self.slot.get(),self.roi,self.frame[y0:y1,x0:x1].tolist())
        self.reset()
        self.message.set('Background saved. Place one joint in this area, remove your hand, then register it once.')

    def current(self):
        return next((r for r in self.book.slots() if r['slot']==self.slot.get()),None)

    def register(self):
        slot=self.current()
        if slot is None or self.frame is None:
            self.message.set('Capture the empty area and start the camera first.');return
        state,length,fp=measure(self.frame,json.loads(slot['roi']),json.loads(slot['background']))
        if state!='present':
            self.message.set('One clear elongated object was not detected. Use a contrasting plain surface, improve lighting and remove your hand.');return
        try:
            jid=self.book.register(self.slot.get(),length,fp)
            self.reset()
            self.message.set(f'Registered J{jid:04d}. Reuse this area for the same joint. Register a replacement after marking the old one finished.')
        except ValueError as exc:
            self.message.set(str(exc))

    def selected_joint(self):
        selection=self.table.selection()
        if selection:
            return int(selection[0])
        slot=self.current()
        return slot['joint_id'] if slot else None

    def finish(self):
        jid=self.selected_joint()
        if jid and messagebox.askyesno('Finish joint',f'Confirm J{jid:04d} is finished or retired? Its history will remain.',parent=self.win):
            self.book.finish(jid);self.reset()
            self.message.set('Finished status saved by your confirmation. No consumption quantity was inferred.')

    def selected_session(self):
        selected=self.app.table.selection()
        return int(self.app.table.item(selected[0])['values'][0]) if selected else None

    def link(self):
        sid,jid=self.selected_session(),self.selected_joint()
        if sid is None or jid is None:
            self.message.set('Select a session in the main Session history and a joint in this table.');return
        self.book.link(sid,jid,'confirmed')
        self.message.set(f'Session {sid} linked to J{jid:04d} by your confirmation.')

    def unlink(self):
        sid=self.selected_session()
        if sid:
            self.book.db.execute("INSERT OR REPLACE INTO joint_links VALUES(?,NULL,'unknown')",(sid,))
            self.book.db.commit()
            self.message.set('Session association set to unknown. Automatic linking will not overwrite this correction.')

    def export(self):
        path=filedialog.asksaveasfilename(parent=self.win,defaultextension='.csv',initialfile='joint_sessions.csv')
        if path:self.book.export(path)

    def clear(self):
        if not self.app.require_stopped():return
        if messagebox.askyesno('Delete joint data','Delete all joint identities, background images, measurements and associations? Session history stays.',parent=self.win):
            self.book.clear();self.message.set('All joint tracking data deleted.')

    def poll(self):
        if not self.win.winfo_exists():return
        worker=self.app.worker
        if worker and worker.is_alive() and getattr(worker,'joint_frame',None) is not None:
            self.frame=worker.joint_frame.copy()
            from PIL import Image,ImageTk
            import cv2
            self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(self.frame,cv2.COLOR_BGR2RGB)))
            self.canvas.delete('all');self.canvas.create_image(0,0,anchor='nw',image=self.photo)
            for slot in self.book.slots():
                self.canvas.create_rectangle(*json.loads(slot['roi']),outline='#4bdbbd',width=2)
                self.canvas.create_text(*json.loads(slot['roi'])[:2],anchor='nw',fill='#4bdbbd',text=f"Area {slot['slot']} {slot['state']}")
            if self.roi:self.canvas.create_rectangle(*self.roi,outline='yellow',width=2)
        selection=self.table.selection()
        self.table.delete(*self.table.get_children())
        for r in self.book.db.execute('''SELECT j.*,s.state,(SELECT COUNT(*) FROM joint_links l WHERE l.joint_id=j.id) AS sessions
                                       FROM joints j LEFT JOIN joint_slots s ON s.joint_id=j.id ORDER BY j.id'''):
            self.table.insert('', 'end',iid=str(r['id']),values=(f"J{r['id']:04d}",r['slot'],'finished' if r['finished'] else (r['state'] or 'unassigned'),f"{r['remaining']:.0f}",r['sessions']))
        if selection and self.table.exists(selection[0]):self.table.selection_set(selection)
        confirmed,total,unknown,finished=self.book.summary(*bounds())
        self.totals.set(f'Today · unique IDs used {total} (confirmed {confirmed}, remaining inferred) · unassigned sessions {unknown} · marked finished {finished}')
        self.win.after(500,self.poll)
