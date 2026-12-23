# -*- coding: utf-8 -*-
"""
動画 → 右手と体の骨格（フレームごと）。一度計算した動画は cache/landmarks/ に保存して使い回すので、
特徴量（seg_features.py）を直しても MediaPipe を動かし直す必要はない。

  lm    (T,21,3) 右手（正規化座標 x, y と奥行き z）。右手が無いフレームは NaN
  world (T,21,3) 右手（メートル単位の3次元座標）
  pose  (T,33,3) 体（正規化座標 x, y と見えている確からしさ）。体が無いフレームは NaN
右手の選び方: 体の右手首（Pose 16番）に一番近い手（手首どうしの距離が肩幅の0.6倍より遠ければ選ばない）。
             体の右手首が見えないときは、手が1つだけならその手。
"""
import hashlib
import importlib
import sys
import unicodedata
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from config import CACHE_DIR, VIDEO_EXTS

VERSION = 'lb-1'
L_SHOULDER, R_SHOULDER, R_WRIST, L_WRIST = 11, 12, 16, 15
VIS = 0.5
MAX_DIST = 0.6


def norm(name):
    """macOS の濁点の分解（NFD）と全角・半角スペースの違いを吸収する"""
    return unicodedata.normalize('NFC', str(name)).replace('　', '').replace(' ', '')


# ---------------------------------------------------------------- ほかのリポジトリの読み込み
_imported = {}


def isolated_import(repo, names):
    """features.py・models.py など同じ名前のファイルがリポジトリごとにあるので、読み込む間だけ外して読み込む"""
    key = (str(repo), tuple(names))
    if key in _imported:
        return _imported[key]
    repo = str(Path(repo).expanduser().resolve())
    saved = {n: sys.modules.pop(n) for n in list(sys.modules) if n in names}
    sys.path.insert(0, repo)
    try:
        mods = {n: importlib.import_module(n) for n in names}
    finally:
        sys.path.remove(repo)
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(saved)
    _imported[key] = mods
    return mods


# ---------------------------------------------------------------- MediaPipe
class Detector:
    def __init__(self, cfg):
        import mediapipe as mp
        self.mp = mp
        self.tasks = bool(cfg.get('hand_task') and cfg.get('pose_task')) or not hasattr(mp, 'solutions')
        if self.tasks:
            from mediapipe.tasks.python import BaseOptions, vision
            if not (cfg.get('hand_task') and cfg.get('pose_task')):
                raise RuntimeError('この mediapipe には mp.solutions がありません。config.json に hand_task と pose_task を書いてください')
            mode = vision.RunningMode.VIDEO
            self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(Path(cfg['hand_task']).expanduser())), running_mode=mode,
                num_hands=2, min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5))
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=str(Path(cfg['pose_task']).expanduser())), running_mode=mode))
        else:
            self.hands = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                                  min_detection_confidence=0.8, min_tracking_confidence=0.8)
            self.pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1,
                                               min_detection_confidence=0.5, min_tracking_confidence=0.5)

    def __call__(self, rgb, t_ms):
        """→ ([(lm 21×3, world 21×3 or None)], pose 33×3 or None)"""
        if self.tasks:
            img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
            hr = self.hands.detect_for_video(img, t_ms)
            pr = self.pose.detect_for_video(img, t_ms)
            hands = [([[p.x, p.y, p.z] for p in lm],
                      [[p.x, p.y, p.z] for p in hr.hand_world_landmarks[k]] if k < len(hr.hand_world_landmarks) else None)
                     for k, lm in enumerate(hr.hand_landmarks)]
            pose = [[p.x, p.y, p.visibility or 0.0] for p in pr.pose_landmarks[0]] if pr.pose_landmarks else None
        else:
            hr = self.hands.process(rgb)
            pr = self.pose.process(rgb)
            ws = hr.multi_hand_world_landmarks or []
            hands = [([[p.x, p.y, p.z] for p in lm.landmark],
                      [[p.x, p.y, p.z] for p in ws[k].landmark] if k < len(ws) else None)
                     for k, lm in enumerate(hr.multi_hand_landmarks or [])]
            pose = [[p.x, p.y, p.visibility] for p in pr.pose_landmarks.landmark] if pr.pose_landmarks else None
        return hands, pose

    def close(self):
        self.hands.close()
        self.pose.close()


def pick_right(hands, pose, w, h, flip=False):
    """右手の番号（選べなければ None）"""
    if not hands:
        return None
    rw, lw = (L_WRIST, R_WRIST) if flip else (R_WRIST, L_WRIST)      # 反転した画像では Pose の「右」は実際の左
    if pose is not None and pose[rw][2] >= VIS:
        P = np.array([[p[0] * w, p[1] * h] for p in pose])
        sw = np.linalg.norm(P[L_SHOULDER] - P[R_SHOULDER]) or 1.0
        d = [np.linalg.norm(np.array([lm[0][0] * w, lm[0][1] * h]) - P[rw]) / sw for lm, _ in hands]
        k = int(np.argmin(d))
        if d[k] > MAX_DIST:
            return None
        if pose[lw][2] >= VIS:                     # 左手首の方が近ければ左手
            dl = np.linalg.norm(np.array([hands[k][0][0][0] * w, hands[k][0][0][1] * h]) - P[lw]) / sw
            if dl < d[k]:
                return None
        return k
    return 0 if len(hands) == 1 else None


def extract(video, cfg):
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    flip = bool(cfg.get('flip'))
    det = Detector(cfg)
    lms, worlds, poses, lms_l, worlds_l = [], [], [], [], []
    nan21, nan33 = np.full((21, 3), np.nan), np.full((33, 3), np.nan)
    t = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if flip:
                frame = cv2.flip(frame, 1)
            hands, pose = det(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int(round(t * 1000.0 / fps)))
            t += 1
            k = pick_right(hands, pose, w, h, flip)
            lms.append(hands[k][0] if k is not None else nan21)
            worlds.append(hands[k][1] if k is not None and hands[k][1] is not None else nan21)
            kl = pick_right(hands, pose, w, h, not flip)          # 左手＝ Pose の左手首に近い手（左右を入れ替えて同じ選び方）
            if kl is not None and kl == k:
                kl = None
            lms_l.append(hands[kl][0] if kl is not None else nan21)
            worlds_l.append(hands[kl][1] if kl is not None and hands[kl][1] is not None else nan21)
            poses.append(pose if pose is not None else nan33)
    finally:
        det.close()
        cap.release()
    return {'lm': np.asarray(lms, np.float32).reshape(-1, 21, 3), 'world': np.asarray(worlds, np.float32).reshape(-1, 21, 3),
            'pose': np.asarray(poses, np.float32).reshape(-1, 33, 3), 'width': w, 'height': h, 'fps': float(fps),
            'lm_left': np.asarray(lms_l, np.float32).reshape(-1, 21, 3), 'world_left': np.asarray(worlds_l, np.float32).reshape(-1, 21, 3)}


def file_key(video):
    """
    動画ごとの結果・切った動画の保存名：名前＋動画の場所（フルパス）のハッシュ。
    違うフォルダに同じ名前の違う動画があっても混ざらない
    """
    p = Path(video)
    return f'{norm(p.stem)}-{hashlib.md5(str(p.expanduser().resolve()).encode()).hexdigest()[:8]}'


def video_key(video, cfg):
    p = Path(video)
    st = p.stat()
    h = hashlib.md5(f'{p.resolve()}|{st.st_size}|{st.st_mtime}|{bool(cfg.get("flip"))}|{VERSION}'.encode()).hexdigest()[:10]
    return f'{norm(p.stem)}-{h}'


def load(video, cfg, refresh=False):
    path = CACHE_DIR / 'landmarks' / f'{video_key(video, cfg)}.npz'
    if path.exists() and not refresh:
        d = np.load(path)
        return {k: (d[k].item() if d[k].ndim == 0 else d[k]) for k in d.files}
    raw = extract(video, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **raw)
    return raw


def load_left(video, cfg, refresh=False):
    """
    右手の骨格（load）に左手の21点（lm_left・world_left）を足して返す。
    前に保存した骨格には左手が無いので、そのときは左手のために骨格を取り直し、左手だけ cache/landmarks_left/ に保存する
    （右手の保存はそのまま使うので、3クラスのモデルの結果は変わらない）
    """
    raw = load(video, cfg, refresh)
    if 'lm_left' in raw:
        return raw
    path = CACHE_DIR / 'landmarks_left' / f'{video_key(video, cfg)}.npz'
    if path.exists() and not refresh:
        d = np.load(path)
        left = {'lm_left': d['lm_left'], 'world_left': d['world_left']}
    else:
        full = extract(video, cfg)
        left = {'lm_left': full['lm_left'], 'world_left': full['world_left']}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **left)
    T = len(raw['lm'])
    for k, v in left.items():                                  # 長さを右手にそろえる
        if len(v) < T:
            v = np.concatenate([v, np.full((T - len(v), 21, 3), np.nan, np.float32)])
        raw[k] = v[:T]
    return raw


# ---------------------------------------------------------------- 顔（口の動き。Face Mesh の一部の点だけ保存する）
# 内側の唇の上下 13・14、口の端 78・308、外側の唇の上下 0・17、口の端（外）61・291、額 10・あご 152、頬 234・454、鼻先 1、目尻 33・263
FACE_IDX = [13, 14, 78, 308, 0, 17, 61, 291, 10, 152, 234, 454, 1, 33, 263]


def extract_face(video, cfg):
    """→ (T, len(FACE_IDX), 3) 正規化座標（顔が取れないフレームは NaN）"""
    import mediapipe as mp
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    flip = bool(cfg.get('flip'))
    task = cfg.get('face_task') or ''
    if task or not hasattr(mp, 'solutions'):
        if not task:
            raise RuntimeError('この mediapipe には mp.solutions がありません。config.json に face_task（face_landmarker.task）を書いてください')
        from mediapipe.tasks.python import BaseOptions, vision
        det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(Path(task).expanduser())), running_mode=vision.RunningMode.VIDEO))
    else:
        det = mp.solutions.face_mesh.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
    out, t = [], 0
    nan = np.full((len(FACE_IDX), 3), np.nan)
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if flip:
                frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if task or not hasattr(mp, 'solutions'):
                r = det.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                         int(round(t * 1000.0 / fps)))
                lm = r.face_landmarks[0] if r.face_landmarks else None
            else:
                r = det.process(rgb)
                lm = r.multi_face_landmarks[0].landmark if r.multi_face_landmarks else None
            out.append([[lm[i].x, lm[i].y, lm[i].z] for i in FACE_IDX] if lm else nan)
            t += 1
    finally:
        det.close()
        cap.release()
    return np.asarray(out, np.float32).reshape(-1, len(FACE_IDX), 3)


def load_face(video, cfg, raw=None, refresh=False):
    """raw（load か load_left の結果）に face（口の周りの点）を足して返す。cache/landmarks_face/ に保存"""
    raw = raw if raw is not None else load(video, cfg, refresh)
    if 'face' in raw:
        return raw
    path = CACHE_DIR / 'landmarks_face' / f'{video_key(video, cfg)}.npz'
    if path.exists() and not refresh:
        face = np.load(path)['face']
    else:
        face = extract_face(video, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, face=face)
    T = len(raw['lm'])
    if len(face) < T:
        face = np.concatenate([face, np.full((T - len(face), len(FACE_IDX), 3), np.nan, np.float32)])
    raw['face'] = face[:T]
    return raw


def index_videos(dirs):
    """
    {正規化した動画名: パス}（サブフォルダも。*_labeled は元のコードの出力なので除く）
    動画名は「ファイル名（拡張子なし）」と「フォルダからの相対パス（拡張子なし。例 が/が_1）」の両方で引けるようにする
    （アノテーションの CSV にはサブフォルダ付きの名前で入っているものがあるため）
    """
    out = {}
    for d in dirs:
        d = Path(d).expanduser()
        if not d.is_dir():
            continue
        for p in sorted(d.rglob('*')):
            if p.suffix.lower() in VIDEO_EXTS and not p.name.startswith('.') and '_labeled' not in p.stem:
                rel = p.relative_to(d).with_suffix('').as_posix()
                out.setdefault(norm(f'{d.name}/{rel}'), p)       # アノテーションで「呼び名/相対パス」の名前になった動画（高速/が/が_1）
                out.setdefault(norm(rel), p)
                out.setdefault(norm(p.stem), p)
    return out


def find_video(vids, name):
    """ラベルの動画名 → パス。サブフォルダ付きの名前（が/が_1）は、相対パス → 後ろの部分 の順に探す"""
    name = norm(name)
    if name in vids:
        return vids[name]
    parts = name.split('/')
    for k in range(1, len(parts)):
        hit = vids.get('/'.join(parts[k:]))
        if hit is not None:
            return hit
    return None
