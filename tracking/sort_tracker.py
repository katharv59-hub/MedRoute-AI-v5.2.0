"""
MedRoute AI — Enhanced SORT Tracker  v5.0
============================================
Enhancements: Track states, EMA velocity, speed rejection, trajectory history.
"""

import time
import numpy as np
from collections import deque
from typing import List, Dict, Tuple, Optional
from logger import get_logger
from config import (
    SORT_MAX_AGE, SORT_MIN_HITS, SORT_IOU_THRESHOLD,
    TRACK_HISTORY_LENGTH, MAX_SPEED_KMH, SPEED_JUMP_THRESHOLD,
    PIXELS_PER_METER, SPEED_SMOOTHING_FRAMES,
)

log = get_logger("tracker")

try:
    from scipy.optimize import linear_sum_assignment
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    log.warning("scipy not found — falling back to SimpleTracker.")

class TrackState:
    TENTATIVE = 0
    CONFIRMED = 1
    LOST = 2
    DELETED = 3

def _bbox_to_z(bbox):
    w = bbox[2] - bbox[0]; h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0; cy = bbox[1] + h / 2.0
    return np.array([cx, cy, w * h, w / float(h) if h > 0 else 1.0]).reshape((4, 1))

def _z_to_bbox(z):
    w = np.sqrt(z[2] * z[3]) if z[2] * z[3] > 0 else 0
    h = z[2] / w if w > 0 else 0
    return np.array([z[0]-w/2, z[1]-h/2, z[0]+w/2, z[1]+h/2]).flatten()

def _iou_batch(bb_det, bb_trk):
    nd, nt = len(bb_det), len(bb_trk)
    if nd == 0 or nt == 0: return np.empty((nd, nt))
    det, trk = np.array(bb_det), np.array(bb_trk)
    xx1 = np.maximum(det[:,0:1], trk[:,0:1].T)
    yy1 = np.maximum(det[:,1:2], trk[:,1:2].T)
    xx2 = np.minimum(det[:,2:3], trk[:,2:3].T)
    yy2 = np.minimum(det[:,3:4], trk[:,3:4].T)
    inter = np.maximum(0, xx2-xx1) * np.maximum(0, yy2-yy1)
    a_d = (det[:,2]-det[:,0])*(det[:,3]-det[:,1])
    a_t = (trk[:,2]-trk[:,0])*(trk[:,3]-trk[:,1])
    return inter / (a_d[:,None] + a_t[None,:] - inter + 1e-6)

class _KalmanBoxTracker:
    _count = 0
    def __init__(self, bbox, min_hits=SORT_MIN_HITS):
        _KalmanBoxTracker._count += 1
        self.id = _KalmanBoxTracker._count
        self.x = np.zeros((7,1)); self.x[:4] = _bbox_to_z(bbox)
        self.P = np.eye(7)*10.0; self.P[4:,4:] *= 1000.0
        self.F = np.eye(7); self.F[0,4]=1; self.F[1,5]=1; self.F[2,6]=1
        self.H = np.zeros((4,7)); self.H[:4,:4] = np.eye(4)
        self.Q = np.eye(7)*1.0; self.Q[4:,4:] *= 0.01
        self.R = np.eye(4)*1.0; self.R[2,2]*=10; self.R[3,3]*=10
        self.time_since_update = 0; self.hits = 0; self.hit_streak = 0; self.age = 0
        self._min_hits = min_hits; self.state = TrackState.TENTATIVE
        self.history: deque = deque(maxlen=TRACK_HISTORY_LENGTH)
        self._speed_history: deque = deque(maxlen=SPEED_SMOOTHING_FRAMES)
        self._last_pos = None; self._last_time = time.time()
        self.current_speed_kmh = 0.0; self._vel_ema = np.zeros(2)
        self._record_pos()

    def _record_pos(self):
        b = self.get_state(); cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2
        self.history.append({"cx":float(cx),"cy":float(cy),"time":time.time()})

    def predict(self):
        if self.x[6]+self.x[2] <= 0: self.x[6]=0.0
        self.x = self.F @ self.x; self.P = self.F@self.P@self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0: self.hit_streak = 0
        self.time_since_update += 1
        if self.state == TrackState.CONFIRMED and self.time_since_update > 1:
            self.state = TrackState.LOST
        self._record_pos()
        return _z_to_bbox(self.x[:4].flatten())

    def update(self, bbox):
        self.time_since_update = 0; self.hits += 1; self.hit_streak += 1
        z = _bbox_to_z(bbox); S = self.H@self.P@self.H.T + self.R
        try: K = self.P@self.H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError: return
        self.x = self.x + K @ (z - self.H@self.x)
        self.P = (np.eye(7) - K@self.H) @ self.P
        rv = np.array([self.x[4, 0], self.x[5, 0]])
        self._vel_ema = 0.3*rv + 0.7*self._vel_ema
        if self.state==TrackState.TENTATIVE and self.hits>=self._min_hits:
            self.state = TrackState.CONFIRMED
        elif self.state==TrackState.LOST: self.state = TrackState.CONFIRMED
        self._update_speed(); self._record_pos()

    def _update_speed(self):
        b = self.get_state(); cx=(b[0]+b[2])/2; cy=(b[1]+b[3])/2; now=time.time()
        if self._last_pos is not None:
            dt = now - self._last_time
            if dt > 0:
                dx=cx-self._last_pos[0]; dy=cy-self._last_pos[1]
                raw = ((dx**2+dy**2)**0.5 / max(PIXELS_PER_METER,1) / dt) * 3.6
                if raw <= MAX_SPEED_KMH:
                    prev = self.current_speed_kmh
                    if abs(raw-prev)<=SPEED_JUMP_THRESHOLD or prev==0:
                        self._speed_history.append(raw)
                        if self._speed_history:
                            self.current_speed_kmh = round(
                                sum(self._speed_history)/len(self._speed_history),1)
        self._last_pos = (cx,cy); self._last_time = now

    def get_state(self):
        return _z_to_bbox(self.x[:4].flatten())

    def get_trajectory(self):
        return [(h["cx"],h["cy"]) for h in self.history]

class SORTTracker:
    def __init__(self, max_age=SORT_MAX_AGE, min_hits=SORT_MIN_HITS,
                 iou_threshold=SORT_IOU_THRESHOLD):
        self._max_age=max_age; self._min_hits=min_hits
        self._iou_threshold=iou_threshold; self._trackers=[]

    def update(self, detections):
        preds=[]; rm=[]
        for i,t in enumerate(self._trackers):
            p=t.predict()
            if np.any(np.isnan(p)): rm.append(i)
            else: preds.append(p)
        for i in reversed(rm): self._trackers.pop(i)
        det_bb=[d[:4] for d in detections]
        matched, ud, ut = self._associate(det_bb, preds)
        for di,ti in matched: self._trackers[ti].update(detections[di][:4])
        for di in ud:
            self._trackers.append(_KalmanBoxTracker(detections[di][:4],self._min_hits))
        self._trackers=[t for t in self._trackers if t.time_since_update<=self._max_age]
        results=[]
        for trk in self._trackers:
            if trk.time_since_update>0: continue
            bb=trk.get_state(); x1,y1,x2,y2=map(int,bb)
            best_d=None; best_i=0
            for d in detections:
                io=self._siou(d[:4],(x1,y1,x2,y2))
                if io>best_i: best_i=io; best_d=d
            c,l = (best_d[4],best_d[5]) if best_d else (0.0,"ambulance")
            results.append((trk.id,x1,y1,x2,y2,c,l))
        return results

    def _associate(self, det_bb, trk_bb):
        if not trk_bb: return [],list(range(len(det_bb))),[]
        if not det_bb: return [],[],list(range(len(trk_bb)))
        iou=_iou_batch(det_bb,trk_bb); cost=1.0-iou
        ri,ci=linear_sum_assignment(cost)
        m=[]; ud=list(range(len(det_bb))); ut=list(range(len(trk_bb)))
        for r,c in zip(ri,ci):
            if iou[r,c]>=self._iou_threshold:
                m.append((r,c))
                if r in ud: ud.remove(r)
                if c in ut: ut.remove(c)
        return m,ud,ut

    @staticmethod
    def _siou(a,b):
        xa=max(a[0],b[0]);ya=max(a[1],b[1]);xb=min(a[2],b[2]);yb=min(a[3],b[3])
        i=max(0,xb-xa)*max(0,yb-ya)
        return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-6)

    @property
    def active_ids(self): return {t.id for t in self._trackers if t.time_since_update<=self._max_age}

    def get_tracker(self, tid):
        for t in self._trackers:
            if t.id==tid: return t
        return None

    def get_all_trajectories(self):
        return {t.id:t.get_trajectory() for t in self._trackers
                if t.state in (TrackState.CONFIRMED,TrackState.TENTATIVE)}

    def get_speed(self, tid):
        t=self.get_tracker(tid)
        return t.current_speed_kmh if t else 0.0


class SimpleTracker:
    def __init__(self, iou_thresh=0.3, max_lost=10):
        self._next_id=1; self._tracks={}
        self._iou_thresh=iou_thresh; self._max_lost=max_lost

    def _iou(self,a,b):
        xa=max(a[0],b[0]);ya=max(a[1],b[1]);xb=min(a[2],b[2]);yb=min(a[3],b[3])
        i=max(0,xb-xa)*max(0,yb-ya)
        return i/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i+1e-6)

    def update(self, detections):
        matched=[]; ud=set(); ut=set()
        for tid,trk in self._tracks.items():
            bi,bx=0,-1
            for i,d in enumerate(detections):
                if i in ud: continue
                io=self._iou(trk["bbox"],d[:4])
                if io>bi: bi=io;bx=i
            if bi>=self._iou_thresh and bx>=0:
                d=detections[bx]; self._tracks[tid]={"bbox":d[:4],"lost":0,
                    "history":trk.get("history",deque(maxlen=60))}
                matched.append((tid,*d)); ud.add(bx); ut.add(tid)
        for i,d in enumerate(detections):
            if i not in ud:
                tid=self._next_id; self._next_id+=1
                self._tracks[tid]={"bbox":d[:4],"lost":0,"history":deque(maxlen=60)}
                matched.append((tid,*d))
        for tid in list(self._tracks):
            if tid not in ut and tid in self._tracks:
                self._tracks[tid]["lost"]+=1
                if self._tracks[tid]["lost"]>self._max_lost: del self._tracks[tid]
        return matched

    @property
    def active_ids(self): return set(self._tracks.keys())
    def get_tracker(self,tid): return None
    def get_all_trajectories(self): return {}
    def get_speed(self,tid): return 0.0


def create_tracker(max_age=SORT_MAX_AGE, min_hits=SORT_MIN_HITS,
                   iou_threshold=SORT_IOU_THRESHOLD):
    if _HAS_SCIPY:
        log.info("Using Enhanced SORT tracker v5.0")
        return SORTTracker(max_age, min_hits, iou_threshold)
    log.warning("Using SimpleTracker fallback")
    return SimpleTracker(iou_thresh=iou_threshold, max_lost=max_age)
