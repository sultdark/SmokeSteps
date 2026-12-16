import json
import os
import socket
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from engine import Session, SessionEngine
from storage import Store, bounds, metrics, export_csv, export_report


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.saved = []
        self.engine = SessionEngine(lambda s,reason:self.saved.append((s.start,s.last,s.puffs,s.mode,reason)))

    def puff(self,t,mode='calibrated'):
        self.engine.update(t,True,.9,mode)
        self.engine.update(t+.7,True,.9,mode)
        self.engine.update(t+1,False,0,mode)
        self.engine.update(t+1.7,False,0,mode)

    def wait(self,start,end,mode='calibrated'):
        for t in range(int(start),int(end)+1):
            self.engine.update(t,False,0,mode)

    def test_three_distinct_gestures_start_session(self):
        self.puff(0)
        self.wait(2,7)
        self.puff(8)
        self.wait(10,15)
        self.puff(16)
        self.assertEqual(self.engine.active.puffs,3)
        self.assertEqual(self.saved[-1][-1],'active')
        self.engine.finish()
        self.assertEqual(self.saved[-1][-1],'stopped')

    def test_held_hand_counts_once(self):
        for t in range(60):
            self.engine.update(t,True,1)
        self.assertIsNone(self.engine.active)
        self.assertEqual(len(self.engine.pending),1)

    def test_missing_face_never_rearms_held_gesture(self):
        self.engine.update(0,True,1)
        self.engine.update(1,True,1)
        self.engine.update(2,None)
        self.engine.update(3,True,1)
        self.engine.update(4,True,1)
        self.assertEqual(len(self.engine.pending),1)

    def test_minimum_gap_and_expired_candidate(self):
        self.puff(0)
        self.puff(2)
        self.assertEqual(len(self.engine.pending),1)
        self.wait(4,125)
        self.assertEqual(len(self.engine.pending),0)

    def test_idle_ends_at_last_gesture(self):
        for t in (0,4,8):
            self.puff(t)
        self.assertIsNotNone(self.engine.active)
        self.wait(10,191)
        self.assertIsNone(self.engine.active)
        self.assertEqual(self.saved[-1][-1],'inactivity')
        self.assertAlmostEqual(self.saved[-1][1],8.7)

    def test_mode_change_does_not_mix_candidates(self):
        self.puff(0,'possible')
        self.puff(4,'possible')
        self.puff(8,'calibrated')
        self.assertIsNone(self.engine.active)
        self.assertEqual(len(self.engine.pending),1)

    def test_time_jump_cannot_join_sessions(self):
        self.puff(0)
        self.puff(4)
        self.puff(100)
        self.assertIsNone(self.engine.active)
        self.assertEqual(len(self.engine.pending),1)


class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = Store(self.root)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_active_update_recovery_and_exports(self):
        now = time.time()
        session = Session(now-80,now-30,3,2.7,'possible')
        self.store.save_session(session,'active')
        session.last = now
        session.puffs = 4
        session.score_sum = 3.6
        self.store.save_session(session,'active')
        self.assertEqual(len(self.store.rows()),1)
        self.store.recover()
        self.assertEqual(self.store.rows()[0]['status'],'interrupted')
        cid = self.store.begin_coverage(now-3600)
        self.store.heartbeat(cid,now)
        m = metrics(self.store.rows(),self.store.coverage(),now-7200,now+1)
        self.assertEqual(m['possible'],1)
        self.assertEqual(m['estimated_cigarettes'],0)
        self.assertEqual(m['hours'],1)
        export_csv(self.store,self.root/'history.csv')
        export_report(self.store,self.root/'report.html',7)
        self.assertIn('unknown',(self.root/'history.csv').read_text('utf-8-sig'))
        self.assertIn('Unique cigarettes/joints',(self.root/'report.html').read_text('utf-8'))
        self.store.clear()
        self.assertEqual(self.store.rows(),[])
        self.assertEqual(self.store.coverage(),[])

    def test_empty_coverage_never_invents_zero_rate(self):
        self.assertIsNone(metrics([],[],0,1)['rate'])

    def test_timezone_daylight_saving_boundaries(self):
        if not hasattr(time,'tzset'):
            self.skipTest('Host has no tzset')
        original = os.environ.get('TZ')
        os.environ['TZ'] = 'Europe/Berlin'
        time.tzset()
        try:
            start,end = bounds(1,now=datetime(2026,3,29,12))
            self.assertEqual(end-start,23*3600)
            start,end = bounds(1,now=datetime(2026,10,25,12))
            self.assertEqual(end-start,25*3600)
        finally:
            if original is None:
                os.environ.pop('TZ',None)
            else:
                os.environ['TZ'] = original
            time.tzset()


class VisionTests(unittest.TestCase):
    def test_worker_stops_and_releases_camera_without_inventing_coverage(self):
        import numpy as np
        import queue
        import threading
        from app import Worker
        from storage import DEFAULTS
        class FakeCapture:
            released = False
            def set(self,*args):
                return True
            def isOpened(self):
                return True
            def read(self):
                return True,np.zeros((240,320,3),dtype=np.uint8)
            def release(self):
                self.released = True
        camera = FakeCapture()
        with tempfile.TemporaryDirectory() as tmp:
            events,commands = queue.Queue(),queue.Queue()
            stop = threading.Event()
            worker = Worker(Path(tmp),DEFAULTS,events,commands,stop)
            with patch('cv2.VideoCapture',return_value=camera):
                worker.start()
                deadline = time.monotonic()+15
                seen = []
                while time.monotonic()<deadline:
                    kind,value = events.get(timeout=15)
                    seen.append(kind)
                    if kind=='error':
                        self.fail(str(value))
                    if kind=='live':
                        break
                stop.set()
                worker.join(timeout=10)
            self.assertFalse(worker.is_alive())
            self.assertTrue(camera.released)
            self.assertIn('live',seen)
            store = Store(tmp)
            try:
                self.assertEqual(store.rows(),[])
                self.assertEqual(store.coverage(),[])
            finally:
                store.close()

    def test_local_training_uses_distinct_blocks_and_survives_reload(self):
        import numpy as np
        from vision import PersonalModel
        rng = np.random.default_rng(42)
        with tempfile.TemporaryDirectory() as tmp:
            model = PersonalModel(tmp)
            with self.assertRaises(ValueError):
                model.train()
            for label in (0,1):
                for block in range(2):
                    x = rng.normal(label*5,.1,size=(24,812)).astype(np.float32)
                    model.add_block(list(x),label)
            self.assertGreaterEqual(model.train(),.75)
            self.assertGreater(model.score(np.full(812,5,dtype=np.float32)),.75)
            loaded = PersonalModel(tmp)
            self.assertIsNotNone(loaded.model)
            self.assertEqual(loaded.summary(),(2,2))
            loaded.add_block([np.zeros(812,dtype=np.float32)]*20,0)
            self.assertIsNone(loaded.model)

    def test_recording_is_opt_in_and_expired_videos_are_removed(self):
        import numpy as np
        import cv2
        from vision import Recorder
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Recorder(tmp)
            frame = np.zeros((480,640,3),dtype=np.uint8)
            recorder.write(frame,False,1,128)
            self.assertEqual(list(recorder.root.iterdir()),[])
            recorder.write(frame,True,1,128)
            recorder.close()
            clips = list(recorder.root.glob('clip_*.avi'))
            self.assertEqual(len(clips),1)
            cap = cv2.VideoCapture(str(clips[0]))
            ok,_ = cap.read()
            cap.release()
            self.assertTrue(ok)
            old = time.time()-7200
            os.utime(clips[0],(old,old))
            recorder.cleanup(1,128)
            self.assertEqual(list(recorder.root.glob('*.avi')),[])

    def test_storage_budget_deletes_oldest_first(self):
        from vision import Recorder
        with tempfile.TemporaryDirectory() as tmp:
            recorder = Recorder(tmp)
            a,b = recorder.root/'clip_1.avi',recorder.root/'clip_2.avi'
            a.write_bytes(b'0'*2000)
            b.write_bytes(b'1'*2000)
            os.utime(a,(time.time()-10,time.time()-10))
            recorder.cleanup(24,.0025)
            self.assertFalse(a.exists())
            self.assertTrue(b.exists())

    def test_python_network_operations_are_blocked(self):
        import app
        with self.assertRaises(PermissionError):
            socket.getaddrinfo('example.com',443)
        s = socket.socket()
        try:
            with self.assertRaises(PermissionError):
                s.connect(('127.0.0.1',12345))
        finally:
            s.close()


if __name__=='__main__':
    unittest.main(verbosity=2)
