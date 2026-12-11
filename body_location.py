# -*- coding: utf-8 -*-
"""
体に対する手首の位置（Fingerspelling-word-division の skeleton/body_location.py の locate と同じ計算）

  手の点  : MediaPipe Hands の 0 番（手首）
  基準    : 両肩を結ぶ線。原点 = 両肩の中点、x 軸 = 左肩→右肩の向き（表現者の右手側が正）、
            y 軸 = x 軸に直交して鼻のある側（頭の方向）が正、単位 = 肩幅
"""
import numpy as np

NOSE, L_SHOULDER, R_SHOULDER, R_WRIST = 0, 11, 12, 16
VIS_THRESH = 0.5
MAX_DIST = 0.6          # 手の手首と Pose の右手首がこれ（肩幅単位）より離れていたら、その手は右手でないとみなす


def body_axes(pose_px):
    """Pose のピクセル座標 (33,2) → (原点, x 軸, y 軸, 肩幅)"""
    ls, rs, nose = pose_px[L_SHOULDER], pose_px[R_SHOULDER], pose_px[NOSE]
    origin = (ls + rs) / 2.0
    ex = rs - ls
    width = float(np.linalg.norm(ex))
    if width < 1e-6:
        return None
    ex = ex / width
    ey = np.array([-ex[1], ex[0]])
    if np.dot(nose - origin, ey) < 0:
        ey = -ey
    return origin, ex, ey, width


def locate(pose, hands, width, height):
    """
    pose : [(x, y, visibility)] 33点（正規化座標）または None
    hands: [[(x, y)] 21点] 検出された手（正規化座標）
    返り値: {pose_ok, hand_ok, loc_x, loc_y}
    """
    out = {'pose_ok': 0, 'hand_ok': 0, 'loc_x': None, 'loc_y': None}
    if pose is None:
        return out
    P = np.array([[p[0] * width, p[1] * height] for p in pose], dtype=float)
    vis = np.array([p[2] for p in pose], dtype=float)
    if min(vis[L_SHOULDER], vis[R_SHOULDER], vis[NOSE]) < VIS_THRESH:
        return out
    axes = body_axes(P)
    if axes is None:
        return out
    origin, ex, ey, sw = axes
    out['pose_ok'] = 1
    if not hands:
        return out
    wrists = [np.array([h[0][0] * width, h[0][1] * height]) for h in hands]
    if vis[R_WRIST] >= VIS_THRESH:
        d = [np.linalg.norm(w - P[R_WRIST]) / sw for w in wrists]
        i = int(np.argmin(d))
        if d[i] > MAX_DIST:
            return out
    elif len(wrists) == 1:
        i = 0
    else:
        return out
    v = wrists[i] - origin
    out.update(hand_ok=1, loc_x=float(v @ ex / sw), loc_y=float(v @ ey / sw))
    return out
