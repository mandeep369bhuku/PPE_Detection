# simple_tracker.py
# Minimal, pure-Python IOU tracker fallback used by your pipeline.

import numpy as np


def iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, (a[2] - a[0])) * max(0, (a[3] - a[1]))
    area_b = max(0, (b[2] - b[0])) * max(0, (b[3] - b[1]))
    denom = area_a + area_b - inter
    if denom <= 0:
        return 0.0
    return inter / (denom + 1e-6)


class SimpleIOUTracker:
    """
    Lightweight tracker that matches detections to existing tracks by IOU.
    Keeps a small 'lost' counter and removes tracks that are lost for too long.
    Exposes update(dets) and returns a list of dicts:
      [{"track_id": id, "tlbr": [x1,y1,x2,y2], "score": score}, ...]
    Accepts dets as np.array of shape (N,5): [x1,y1,x2,y2,score]
    """

    def __init__(self, iou_threshold=0.3, max_lost=30):
        self.iou_th = iou_threshold
        self.max_lost = max_lost
        self.tracks = {}  # track_id -> tlbr (list-like [x1,y1,x2,y2])
        self.lost = {}  # track_id -> consecutive missed frames
        self.next_id = 1

    def update(self, dets):
        """
        dets: numpy array shape (N,5) or list of [x1,y1,x2,y2,score]
        returns list of dicts: {"track_id": id, "tlbr": [x1,y1,x2,y2], "score": score}
        """
        if dets is None:
            dets = np.zeros((0, 5))
        dets = np.asarray(dets)
        results = []
        assigned = set()

        # Try to match existing tracks
        for tid, tb in list(self.tracks.items()):
            best_iou, best_j = 0.0, -1
            for j, d in enumerate(dets):
                if j in assigned:
                    continue
                cur = iou(tb[:4], d[:4])
                if cur > best_iou:
                    best_iou, best_j = cur, j

            if best_iou >= self.iou_th and best_j != -1:
                self.tracks[tid] = dets[best_j][:4].tolist()
                self.lost[tid] = 0
                assigned.add(best_j)
                results.append(
                    {
                        "track_id": tid,
                        "tlbr": [float(x) for x in dets[best_j][:4]],
                        "score": float(dets[best_j][4]) if dets.shape[1] > 4 else 1.0,
                    }
                )
            else:
                self.lost[tid] = self.lost.get(tid, 0) + 1
                if self.lost[tid] > self.max_lost:
                    # remove track
                    del self.tracks[tid]
                    del self.lost[tid]

        # create new tracks for unmatched detections
        for j, d in enumerate(dets):
            if j in assigned:
                continue
            tid = self.next_id
            self.next_id += 1
            self.tracks[tid] = d[:4].tolist()
            self.lost[tid] = 0
            results.append(
                {
                    "track_id": tid,
                    "tlbr": [float(x) for x in d[:4]],
                    "score": float(d[4]) if d.shape and d.shape[0] >= 5 else 1.0,
                }
            )

        return results
