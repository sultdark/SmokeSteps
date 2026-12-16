import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import cv2
from storage import Store
from engine import Session
from joints import JointBook,SlotTracker,measure

class JointTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.store=Store(self.tmp.name)
        self.book=JointBook(self.store.db)
        self.roi=[100,100,300,200]
        self.empty=np.zeros((360,640,3),np.uint8)
        self.full=self.empty.copy()
        cv2.rectangle(self.full,(125,140),(275,153),(220,220,220),-1)
        self.book.configure(1,self.roi,self.empty[100:200,100:300].tolist())
    def tearDown(self):
        self.store.close();self.tmp.cleanup()
    def register(self):
        state,length,fp=measure(self.full,self.roi,self.empty[100:200,100:300].tolist())
        self.assertEqual(state,'present')
        return self.book.register(1,length,fp,now=1)
    def test_segmentation_empty_object_shortened_and_occlusion(self):
        bg=self.empty[100:200,100:300].tolist()
        self.assertEqual(measure(self.empty,self.roi,bg)[0],'empty')
        _,length,_=measure(self.full,self.roi,bg)
        short=self.empty.copy();cv2.rectangle(short,(150,140),(225,153),(220,220,220),-1)
        state,new,_=measure(short,self.roi,bg)
        self.assertEqual(state,'present');self.assertAlmostEqual(new/length,.5,delta=.03)
        blocked=self.empty.copy();blocked[100:200,100:300]=255
        self.assertEqual(measure(blocked,self.roi,bg)[0],'unknown')
    def test_one_joint_multiple_sessions_and_next_day(self):
        jid=self.register()
        for start in [10,100,90000]:
            session=Session(start,start+40,5,4.,'calibrated')
            self.store.save_session(session,'stopped');self.book.link(session.db_id,jid)
        self.assertEqual(self.book.summary(0,200), (1,1,0,0))
        self.assertEqual(self.book.summary(86400,172800),(1,1,0,0))
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM joints').fetchone()[0],1)
    def test_pickup_return_repeated_sessions_do_not_create_new_joint(self):
        jid=self.register();tracker=SlotTracker(self.book)
        for t in (10,11.1):tracker.observe(self.full,t)
        for t in (12,13.1):tracker.observe(self.empty,t)
        self.assertEqual(tracker.candidate[0],jid)
        session=Session(14,25,3,2.7,'calibrated');self.store.save_session(session,'active')
        tracker.save_session(session,'active')
        for t in (26,27.1):tracker.observe(self.full,t)
        self.assertIsNone(tracker.candidate)
        self.assertEqual(self.book.summary(0,100),(0,1,0,0))
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM joints').fetchone()[0],1)
    def test_confirmed_correction_is_not_overwritten(self):
        jid=self.register();session=Session(10,30,3,2.7,'calibrated');self.store.save_session(session,'stopped')
        self.book.link(session.db_id,jid,'confirmed')
        self.book.link(session.db_id,jid,'inferred')
        self.assertEqual(self.book.summary(0,100),(1,1,0,0))
        self.store.db.execute("INSERT OR REPLACE INTO joint_links VALUES(?,NULL,'unknown')",(session.db_id,));self.store.db.commit()
        self.book.link(session.db_id,jid,'inferred')
        self.assertEqual(self.book.summary(0,100),(0,0,1,0))
    def test_expired_pickup_not_linked_and_finish_is_explicit(self):
        jid=self.register();tracker=SlotTracker(self.book);tracker.candidate=(jid,5)
        session=Session(130,150,3,2.7,'calibrated');self.store.save_session(session,'stopped');tracker.save_session(session,'stopped')
        self.assertEqual(self.book.summary(0,200),(0,0,1,0))
        self.book.finish(jid,now=160)
        self.assertEqual(self.book.summary(0,200)[3],1)
    def test_unassigned_empty_area_does_not_block_pickup(self):
        jid=self.register()
        roi=[320,100,520,200]
        self.book.configure(2,roi,self.empty[100:200,320:520].tolist())
        tracker=SlotTracker(self.book)
        for t in (10,11.1):tracker.observe(self.full,t)
        for t in (12,13.1):tracker.observe(self.empty,t)
        self.assertEqual(tracker.candidate[0],jid)

    def test_appearance_change_requires_review(self):
        self.register();tracker=SlotTracker(self.book)
        changed=self.empty.copy()
        cv2.rectangle(changed,(125,140),(275,153),(20,20,255),-1)
        for t in (10,11.1):tracker.observe(changed,t)
        self.assertEqual(self.book.slots()[0]['state'],'review')
        self.assertIsNone(tracker.candidate)

    def test_export_reload_delete(self):
        jid=self.register();self.store.close();self.store=Store(self.tmp.name);self.book=JointBook(self.store.db)
        self.assertEqual(self.book.slots()[0]['joint_id'],jid)
        target=Path(self.tmp.name)/'joint.csv';self.book.export(target)
        self.assertIn('association',target.read_text('utf-8-sig'))
        self.book.clear();self.assertEqual(self.book.slots(),[])
        self.assertEqual(self.store.db.execute('SELECT COUNT(*) FROM joints').fetchone()[0],0)

if __name__=='__main__':unittest.main(verbosity=2)
