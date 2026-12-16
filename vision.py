"""Bundled MediaPipe landmark models plus an optional locally trained classifier.

No model downloads, hosted APIs, identity recognition, or network calls.
"""
import json
import time
import uuid
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import balanced_accuracy_score


class Vision:
    def __init__(self):
        # This pinned MediaPipe wheel contains these legacy model assets.
        self.face = mp.solutions.face_mesh.FaceMesh(
            max_num_faces=1, refine_landmarks=False,
            min_detection_confidence=.6, min_tracking_confidence=.6)
        self.hands = mp.solutions.hands.Hands(
            max_num_hands=2, model_complexity=1,
            min_detection_confidence=.6, min_tracking_confidence=.6)

    def extract(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        face = self.face.process(rgb)
        hands = self.hands.process(rgb)
        if not face.multi_face_landmarks:
            return None, None, None
        h, w = frame.shape[:2]
        lm = face.multi_face_landmarks[0].landmark
        mouth = np.array([(lm[13].x+lm[14].x)*w/2, (lm[13].y+lm[14].y)*h/2])
        width = max(10, np.linalg.norm(np.array([(lm[234].x-lm[454].x)*w,
                                                (lm[234].y-lm[454].y)*h])))
        candidates = []
        for hand in hands.multi_hand_landmarks or []:
            pts = np.array([[p.x*w, p.y*h] for p in hand.landmark], dtype=np.float32)
            distance = min(np.linalg.norm(pts[8]-mouth), np.linalg.norm(pts[12]-mouth))/width
            candidates.append((distance, pts))
        if candidates:
            distance, pts = min(candidates, key=lambda a:a[0])
            rel = np.clip((pts-mouth)/width, -4, 4).flatten()
            present = 1.
        else:
            distance, rel, present = 4., np.zeros(42), 0.
        radius = int(width*.75)
        x, y = mouth.astype(int)
        x0, y0, x1, y1 = max(0,x-radius), max(0,y-radius), min(w,x+radius), min(h,y+radius)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None, None, None
        # Low-resolution color texture helps separate cups, food and fingers.
        # Calibration stores these derived features locally; no full images.
        patch = cv2.resize(crop, (16,16)).astype(np.float32).flatten()/255
        features = np.concatenate(([present, min(distance,4)], rel, patch)).astype(np.float32)
        near = bool(present and distance < .65)
        overlay = (x, y, int(width*.65), near)
        return features, near, overlay

    def close(self):
        self.face.close()
        self.hands.close()


class PersonalModel:
    def __init__(self, root):
        self.path = Path(root) / 'calibration.json'
        self.records = []
        self.model = None
        self.validation = None
        self._load()

    def _load(self):
        if not self.path.exists():
            return
        obj = json.loads(self.path.read_text('utf-8'))
        self.records = obj.get('records', [])
        if obj.get('trained'):
            self.train(persist=False)

    def save(self):
        tmp = self.path.with_suffix('.tmp')
        tmp.write_text(json.dumps({'trained': self.model is not None, 'records': self.records}), encoding='utf-8')
        tmp.replace(self.path)

    def add_block(self, features, label):
        if not features:
            return 0
        group = uuid.uuid4().hex
        for f in features:
            self.records.append({'x':f.tolist(), 'y':int(label), 'group':group})
        # New samples invalidate the previous model until explicitly retrained.
        self.model = None
        self.validation = None
        self.save()
        return len(features)

    def summary(self):
        return tuple(len({r['group'] for r in self.records if r['y']==label}) for label in (1,0))

    def train(self, persist=True):
        groups = {label:list(dict.fromkeys(r['group'] for r in self.records if r['y']==label)) for label in (0,1)}
        for label in (0,1):
            good = [g for g in groups[label] if sum(r['group']==g for r in self.records)>=20]
            groups[label] = good
            if len(good)<2:
                raise ValueError('Record at least two blocks per class, with 20 visible-face samples in each block. '
                                 'Use varied poses and include eating, drinking and face touching in the other-activity blocks.')
        allowed = set(groups[0]+groups[1])
        rows = [r for r in self.records if r['group'] in allowed]
        x = np.asarray([r['x'] for r in rows], dtype=np.float32)
        y = np.asarray([r['y'] for r in rows])
        held = {groups[0][-1], groups[1][-1]}
        test = np.asarray([r['group'] in held for r in rows])
        model = ExtraTreesClassifier(n_estimators=100, max_depth=14, min_samples_leaf=2,
                                    class_weight='balanced', n_jobs=2, random_state=41)
        model.fit(x[~test], y[~test])
        self.validation = float(balanced_accuracy_score(y[test], model.predict(x[test])))
        if self.validation < .75:
            self.model = None
            if persist:
                self.save()
            raise ValueError(f'Calibration holdout balanced accuracy: {self.validation:.0%}. '
                             'Below the experimental 75% gate. Add more varied blocks and retrain.')
        # Holdout test above uses entire unseen recording blocks, not adjacent
        # frames from the same recording. Production refits on all samples.
        model.fit(x, y)
        self.model = model
        if persist:
            self.save()
        return self.validation

    def score(self, features):
        if self.model is None:
            return None
        return float(self.model.predict_proba(features.reshape(1,-1))[0,1])


class Recorder:
    """Opt-in local AVI segments, age limit and storage budget. No audio."""
    def __init__(self, root):
        self.root = Path(root) / 'video'
        self.root.mkdir(exist_ok=True)
        self.writer = None
        self.path = None
        self.start = self.last_write = 0

    def cleanup(self, hours, max_mb, now=None):
        now = time.time() if now is None else now
        files = sorted(self.root.glob('clip_*.avi'), key=lambda p:p.stat().st_mtime)
        for p in files.copy():
            if p != self.path and now-p.stat().st_mtime >= hours*3600:
                p.unlink()
                files.remove(p)
        total = sum(p.stat().st_size for p in files)
        for p in files:
            if total <= max_mb*1024*1024:
                break
            if p != self.path:
                size = p.stat().st_size
                p.unlink()
                total -= size

    def write(self, frame, enabled, hours, max_mb):
        if not enabled:
            self.close()
            return
        import shutil
        now = time.time()
        if self.writer and (now-self.start>=60 or
                            (self.path.exists() and self.path.stat().st_size > max_mb*1024*1024)):
            self.close()
        if self.writer is None:
            self.cleanup(hours,max_mb)
            if shutil.disk_usage(self.root).free < 256*1024*1024:
                raise OSError('Video recording stopped: less than 256 MB disk space remains.')
            self.path = self.root / f'clip_{time.time_ns()}.avi'
            self.writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*'MJPG'),
                                         5, (640,480))
            if not self.writer.isOpened():
                self.close()
                raise OSError('The local MJPG video writer could not open.')
            self.start = now
            self.last_write = now-.2
        resized = cv2.resize(frame, (640,480))
        # Repeat frames to preserve wall-clock playback at five frames/second.
        for _ in range(min(25, int((now-self.last_write)/.2))):
            self.writer.write(resized)
            self.last_write += .2

    def close(self):
        if self.writer is not None:
            self.writer.release()
        self.writer = None
        self.path = None

    def delete_all(self):
        self.close()
        for path in self.root.glob('clip_*.avi'):
            path.unlink()
