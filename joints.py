"""Persistent joint IDs and experimental fixed-slot visual association."""
import csv
import json
import time
from datetime import datetime


def schema(db):
    db.executescript('''
    CREATE TABLE IF NOT EXISTS joints(id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL,
      finished REAL, slot INTEGER, baseline REAL, remaining REAL, fingerprint TEXT);
    CREATE TABLE IF NOT EXISTS joint_slots(slot INTEGER PRIMARY KEY, roi TEXT, background TEXT,
      joint_id INTEGER, state TEXT DEFAULT 'unknown');
    CREATE TABLE IF NOT EXISTS joint_links(session_id INTEGER PRIMARY KEY, joint_id INTEGER,
      method TEXT, FOREIGN KEY(session_id) REFERENCES sessions(id));
    CREATE TABLE IF NOT EXISTS joint_events(id INTEGER PRIMARY KEY, joint_id INTEGER,
      time REAL, kind TEXT, remaining REAL);
    ''')
    db.commit()


class JointBook:
    def __init__(self,db):
        self.db=db
        schema(db)

    def slots(self):
        return [dict(r) for r in self.db.execute('SELECT * FROM joint_slots ORDER BY slot')]

    def configure(self,slot,roi,background):
        # Reframing invalidates the slot assignment, retaining historical IDs.
        self.db.execute('INSERT OR REPLACE INTO joint_slots(slot,roi,background,joint_id,state) VALUES(?,?,?,NULL,?)',
                        (slot,json.dumps(roi),json.dumps(background),'unknown'))
        self.db.commit()

    def register(self,slot,length,fingerprint,now=None):
        now=time.time() if now is None else now
        row=self.db.execute('SELECT joint_id FROM joint_slots WHERE slot=?',(slot,)).fetchone()
        if row is None:
            raise ValueError('Define the empty resting area first.')
        if row['joint_id']:
            old=self.db.execute('SELECT finished FROM joints WHERE id=?',(row['joint_id'],)).fetchone()
            if old and old['finished'] is None:
                raise ValueError('Finish or retire the assigned joint before registering another in this area.')
        ident=self.db.execute('INSERT INTO joints(created,slot,baseline,remaining,fingerprint) VALUES(?,?,?,?,?)',
                             (now,slot,length,100.,json.dumps(fingerprint))).lastrowid
        self.db.execute("UPDATE joint_slots SET joint_id=?,state='present' WHERE slot=?",(ident,slot))
        self.db.execute('INSERT INTO joint_events(joint_id,time,kind,remaining) VALUES(?,?,?,?)',(ident,now,'registered',100.))
        self.db.commit()
        return ident

    def finish(self,ident,now=None):
        now=time.time() if now is None else now
        self.db.execute('UPDATE joints SET finished=? WHERE id=?',(now,ident))
        self.db.execute('INSERT INTO joint_events(joint_id,time,kind) VALUES(?,?,?)',(ident,now,'finished by user'))
        self.db.commit()

    def link(self,sid,jid,method='confirmed'):
        if not self.db.execute('SELECT id FROM sessions WHERE id=?',(sid,)).fetchone():
            raise ValueError('Select a recorded session first.')
        if not self.db.execute('SELECT id FROM joints WHERE id=?',(jid,)).fetchone():
            raise ValueError('Select a registered joint first.')
        old=self.db.execute('SELECT method FROM joint_links WHERE session_id=?',(sid,)).fetchone()
        if method=='inferred' and old:
            return
        self.db.execute('INSERT OR REPLACE INTO joint_links VALUES(?,?,?)',(sid,jid,method))
        self.db.commit()

    def summary(self,start,end):
        rows=self.db.execute('''SELECT l.joint_id,l.method FROM joint_links l JOIN sessions s ON s.id=l.session_id
                               WHERE s.start>=? AND s.start<?''',(start,end)).fetchall()
        confirmed={r['joint_id'] for r in rows if r['method']=='confirmed' and r['joint_id'] is not None}
        inferred={r['joint_id'] for r in rows if r['joint_id'] is not None}
        unlinked=self.db.execute('''SELECT COUNT(*) FROM sessions s LEFT JOIN joint_links l ON l.session_id=s.id
                                   WHERE s.start>=? AND s.start<? AND l.joint_id IS NULL''',(start,end)).fetchone()[0]
        finished=self.db.execute('SELECT COUNT(*) FROM joints WHERE finished>=? AND finished<?',(start,end)).fetchone()[0]
        return len(confirmed),len(inferred),unlinked,finished

    def export(self,path):
        with open(path,'w',newline='',encoding='utf-8-sig') as f:
            writer=csv.writer(f)
            writer.writerow(['session_id','start_local','joint_id','association','latest_remaining_length_percent_not_dose','finished_local'])
            for r in self.db.execute('''SELECT s.id,s.start,l.joint_id,l.method,j.remaining,j.finished FROM sessions s
              LEFT JOIN joint_links l ON l.session_id=s.id LEFT JOIN joints j ON j.id=l.joint_id ORDER BY s.start'''):
                writer.writerow([r['id'],datetime.fromtimestamp(r['start']).astimezone().isoformat(),r['joint_id'],
                                 r['method'] or 'unknown',r['remaining'],datetime.fromtimestamp(r['finished']).astimezone().isoformat() if r['finished'] else ''])

    def clear(self):
        for table in ('joint_links','joint_events','joint_slots','joints'):
            self.db.execute('DELETE FROM '+table)
        self.db.commit()
        self.db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        self.db.execute('VACUUM')


def measure(frame,roi,background):
    """Foreground segmentation assumes one slender object on a fixed plain surface.
    Returns unknown for large occluders, multiple objects or invalid geometry.
    """
    import cv2
    import numpy as np
    frame=cv2.resize(frame,(640,360))
    x0,y0,x1,y1=roi
    patch=frame[y0:y1,x0:x1]
    bg=np.array(background,dtype=np.uint8)
    if patch.size==0 or bg.shape!=patch.shape:
        return 'unknown',None,None
    diff=np.max(cv2.absdiff(cv2.GaussianBlur(patch,(3,3),0),cv2.GaussianBlur(bg,(3,3),0)),axis=2)
    mask=(diff>35).astype(np.uint8)*255
    mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    objects=[c for c in contours if cv2.contourArea(c)>20]
    if not objects:
        return 'empty',None,None
    if len(objects)!=1 or np.count_nonzero(mask)>.45*mask.size:
        return 'unknown',None,None
    c=objects[0]
    (_, _),(a,b),_=cv2.minAreaRect(c)
    length,thickness=max(a,b),min(a,b)
    if thickness<2 or length<15 or length/max(thickness,1)<2.5:
        return 'unknown',None,None
    x,y,w,h=cv2.boundingRect(c)
    if x<2 or y<2 or x+w>=patch.shape[1]-2 or y+h>=patch.shape[0]-2:
        return 'unknown',None,None
    pixels=patch[mask>0].astype(float)
    fingerprint=np.concatenate((pixels.mean(axis=0)/255,pixels.std(axis=0)/255)).tolist()
    return 'present',float(length),fingerprint


class SlotTracker:
    def __init__(self,book):
        self.book=book
        self.states={}
        self.candidate=None
        self.last=0

    def observe(self,frame,now):
        if now-self.last<.25:
            return
        self.last=now
        for slot in self.book.slots():
            key=slot['slot']
            state,length,fp=measure(frame,json.loads(slot['roi']),json.loads(slot['background']))
            memory=self.states.setdefault(key,{'stable':'unknown','next':None,'since':now})
            if memory['next']!=state:
                memory.update(next=state,since=now)
            if now-memory['since']<1:
                continue
            previous=memory['stable']
            memory['stable']=state
            jid=slot['joint_id']
            joint=self.book.db.execute('SELECT * FROM joints WHERE id=?',(jid,)).fetchone() if jid else None
            if joint and joint['finished'] is None:
                if previous=='present' and state=='empty':
                    # Ambiguous simultaneous removal invalidates attribution.
                    assigned={r['slot'] for r in self.book.db.execute('SELECT slot FROM joints WHERE finished IS NULL')}
                    missing=[s for k,s in self.states.items() if k!=key and k in assigned and s['stable']=='empty']
                    self.candidate=(jid,now) if not missing else None
                elif state=='unknown':
                    self.candidate=None
                elif state=='present':
                    if self.candidate and self.candidate[0]==jid:
                        self.candidate=None
                    import numpy as np
                    delta=float(np.linalg.norm(np.array(fp)-np.array(json.loads(joint['fingerprint']))))
                    ratio=length/joint['baseline']
                    if delta>.30 or ratio>1.15:
                        state='review'
                        self.candidate=None
                    else:
                        remaining=min(100.,100*ratio)
                        self.book.db.execute('UPDATE joints SET remaining=? WHERE id=?',(remaining,jid))
                        if previous!='present':
                            self.book.db.execute('INSERT INTO joint_events(joint_id,time,kind,remaining) VALUES(?,?,?,?)',(jid,now,'returned (inferred)',remaining))
            self.book.db.execute('UPDATE joint_slots SET state=? WHERE slot=?',(state,key))
        self.book.db.commit()

    def save_session(self,session,status):
        # Store.save_session must have assigned the database ID already.
        if self.candidate and 0<=session.start-self.candidate[1]<=120:
            self.book.link(session.db_id,self.candidate[0],'inferred')
