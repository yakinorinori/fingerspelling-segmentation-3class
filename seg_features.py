# -*- coding: utf-8 -*-
"""
遷移／静止／動作 の3クラス分類の特徴量（学習 train.py と切り出し segment.py が同じ関数を使う）

グループ（どれを使うかは conditions.py の条件で決める）
  A      既存の3クラスの特徴量（eval_transformer.py と同じ計算。hand.pickle の1位の文字は確信度と重なるので除く）125
  B1     手の形：5本×3関節の曲がり・指の伸び具合・となりの指の開き（3次元の座標 world）24
  B2     指ごとの動き：B1 の変化（1・3フレーム）・手のひらから見た指先の速さ（指ごと・平均）と、
         その速さを動画の中の中央値で割ったもの（速く表現する人・ゆっくりの人の差をそろえる）72
  B3     手の向き：手首→中指の付け根の向き・手のひらの法線・向きの変わる速さ（1・3フレーム）8
  B4     体に対する位置：手首の横・縦（両肩の中点が原点・肩幅単位）・手の大きさ÷肩幅・体と右手が取れたか 5
  B5     位置のガウス分布：B4 の位置の指文字らしさ（学習データの静止・動作フレームで作る混合ガウス分布の対数尤度）。
         学習データで作るので、ここではなく seg_data.Featurizer が足す 1
  B6     手全体の動き：手首の速さ（肩幅単位、1・3フレーム）・動く向き（横・縦）・速さの変化と、
         速さを動画の中の中央値で割ったもの 8
  B7     右手の有無・その切り替わり 2
  B8     移動の向きの変化：今の移動の向きと 1・3・5 フレーム前の移動の向きのなす角（cos・sin を動きの大きさで重み付け）6
  B9     動きのまっすぐさ：始点〜終点の距離÷道のり・向きのそろい方（窓＝文字区間の長さの中央値とその半分）4
  B10    手首の速さと指の形・手の向きの変化の比（手首は動くのに形・向きが変わらない → 1 に近い）4
  B11    手の向きを基準にした移動の向き（手の縦の軸・横の軸に対する cos・sin）4
  B12    腕の動き：前腕・上腕の向き・肘の位置と速さ・前腕の向きの変わる速さ・肘の速さ÷(肘＋手首) 13
  C1     手型7クラスSVM：7クラスの確率・最大値・2位との差・エントロピー・前後3フレームでの確率の変化 11
  C2t    動き5クラス（Transformer）：5クラスの確率・最大値・2位との差・エントロピー・確率の変化 9
  C2c    動き5クラス（1D-CNN）：同上 9
  C3     単体認識の3モデル（静止状態SVM・動作指文字・統一）：それぞれ最大値・2位との差・エントロピー・確率の変化 12
  C3top  単体認識の3モデルの 1〜5位の確率 15

特徴量を直すとき: 関数を直せば、そのグループの保存済みの計算結果（cache/features/）は自動で作り直す
（関数のコードから鍵を作る）。MediaPipe の骨格（cache/landmarks/）は使い回す。
"""
import hashlib
import inspect
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import body_location
from config import CACHE_DIR, exists
from landmarks import VIS as LM_VIS, isolated_import

TIPS = [4, 8, 12, 16, 20]
ROOTS = [1, 5, 9, 13, 17]
MIDS = [2, 6, 10, 14, 18]
FINGER_CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
FINGER_NAMES = ['thumb', 'index', 'middle', 'ring', 'pinky']
JOINT_NAMES = ['base', 'mid', 'tip']
L_SHOULDER, R_SHOULDER = 11, 12


# ================================================================ 共通
def valid_of(lm):
    return ~np.isnan(lm).any(axis=(1, 2))


def angle_3d(p1, p2, p3):
    """p2 を頂点とする角度（ラジアン）。(T,3) ずつ"""
    v1, v2 = p1 - p2, p3 - p2
    c = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-12)
    return np.arccos(np.clip(c, -1, 1))


def shift_diff(x, d):
    """中心差分の大きさ ||x[t+d] - x[t-d]|| / (2d)。x (T,D)。端と NaN は NaN"""
    T = len(x)
    out = np.full(T, np.nan, np.float32)
    if T > 2 * d:
        out[d:T - d] = np.linalg.norm(x[2 * d:] - x[:T - 2 * d], axis=1) / (2 * d)
    return out


def signed_diff(x, d):
    """列ごとの中心差分 (x[t+d] - x[t-d]) / (2d)"""
    T = len(x)
    out = np.full(x.shape, np.nan, np.float32)
    if T > 2 * d:
        out[d:T - d] = (x[2 * d:] - x[:T - 2 * d]) / (2 * d)
    return out


def rel_to_median(x):
    """動画の中の中央値で割る（その人の普段の速さに対する比。決め打ちの数字を使わずに個人差をそろえる）"""
    m = np.nanmedian(x, axis=0) if np.isfinite(x).any() else np.nan
    return (x / np.where(np.asarray(m) > 0, m, np.nan)).astype(np.float32)


def prob_summary(p, prefix):
    """確率 (T,C) → 最大値・2位との差・エントロピー・前後3フレームでの確率の変化（JSダイバージェンス）"""
    C = p.shape[1]
    q = np.where(np.isnan(p), 1.0 / C, p)
    s = np.sort(q, 1)
    mx = s[:, -1]
    margin = s[:, -1] - s[:, -2] if C > 1 else s[:, -1]
    qc = np.clip(q, 1e-8, 1)
    ent = -(qc * np.log(qc)).sum(1) / np.log(C)
    js = np.full(len(p), np.nan, np.float32)
    d = 3
    if len(p) > 2 * d:
        a, b = qc[2 * d:], qc[:-2 * d]
        m = (a + b) / 2
        js[d:-d] = 0.5 * ((a * np.log(a / m)).sum(1) + (b * np.log(b / m)).sum(1)) / np.log(2)
    bad = np.isnan(p).all(1)
    X = np.stack([mx, margin, ent, js], 1).astype(np.float32)
    X[bad] = np.nan
    return X, [f'{prefix}_max', f'{prefix}_margin', f'{prefix}_entropy', f'{prefix}_change']


def _world(raw):
    W = raw['world'].astype(np.float64)
    W[~valid_of(raw['lm'])] = np.nan
    return W


# ================================================================ A 既存の3クラスの特徴量（eval_transformer.py と同じ）
def group_A(raw, cfg, ctx):
    """
    eval_transformer.py の extract_hand_features と同じ計算（正規化座標）。hand.pickle の1位の文字は除く。
    元のコードと同じく、速さは「1つ前に手が取れたフレーム」との差を 1/30 秒で割る
    """
    L = raw['lm'].astype(np.float64)
    T = len(L)
    valid = valid_of(raw['lm'])
    prev = np.full_like(L, np.nan)
    last = None
    for t in range(T):
        prev[t] = last if last is not None else np.nan
        if valid[t]:
            last = L[t]
    has_prev = ~np.isnan(prev).any(axis=(1, 2))
    dist3 = lambda a, b: np.linalg.norm(a - b, axis=-1)
    wrist, mroot = L[:, 0], L[:, 9]
    fd = np.stack([dist3(wrist, L[:, t]) for t in TIPS], 1)
    fa = np.stack([angle_3d(L[:, m], mroot, L[:, t]) for m, t in zip(MIDS, TIPS)], 1)
    wm = dist3(wrist, mroot)[:, None]
    en = np.stack([dist3(L[:, t], L[:, r]) ** 2 for t, r in zip(TIPS, ROOTS)], 1)
    mom = np.where(has_prev[:, None, None], (L[:, TIPS] - np.nan_to_num(prev[:, TIPS])) * 30.0, 0.0).reshape(T, 15)
    dx = np.where(has_prev, L[:, 0, 0] - np.nan_to_num(prev[:, 0, 0]), 0.0)
    lr = np.maximum(dx, 0) / (np.maximum(-dx, 0) + 1e-6)
    th = dist3(L[:, 4], L[:, 1])
    thp = np.where(has_prev, dist3(np.nan_to_num(prev[:, 4]), np.nan_to_num(prev[:, 1])), th)
    fe = (th + 1e-6) / (thp + 1e-6)
    rel = (L - L[:, :1]).reshape(T, 63)
    d2 = lambda a, b: np.linalg.norm(L[:, a, :2] - L[:, b, :2], axis=1)
    adj = np.stack([d2(4, 8), d2(4, 12), d2(4, 16), d2(4, 20), d2(8, 12), d2(8, 5), d2(7, 11), d2(12, 9), d2(16, 20)], 1)
    ang2 = lambda a, b: np.degrees(np.arctan2(L[:, b, 1] - L[:, a, 1], L[:, b, 0] - L[:, a, 0]))

    def vertex(a, b, c):
        ab, ac = L[:, b, :2] - L[:, a, :2], L[:, c, :2] - L[:, a, :2]
        cs = (ab * ac).sum(1) / (np.linalg.norm(ab, axis=1) * np.linalg.norm(ac, axis=1) + 1e-12)
        return np.degrees(np.arccos(np.clip(cs, -1, 1)))
    xz = lambda a, b: np.degrees(np.arctan2(L[:, b, 2] - L[:, a, 2], L[:, b, 0] - L[:, a, 0]))
    angs = ([ang2(9, t) for t in TIPS] + [vertex(t, 2, 17) for t in TIPS] +
            [ang2(a, t) for a, t in zip([3, 7, 11, 15, 19], TIPS)] + [ang2(0, 9), xz(9, 2), xz(9, 19)])
    X = np.concatenate([fd, fa, wm, fd.mean(1, keepdims=True), fa.mean(1, keepdims=True), en, mom,
                        lr[:, None], fe[:, None], rel, adj, np.stack(angs, 1)], 1).astype(np.float32)
    X[~valid] = np.nan
    names = ([f'tip_dist_{i}' for i in range(5)] + [f'tip_angle_{i}' for i in range(5)] +
             ['wrist_middle_dist', 'mean_dist', 'mean_angle'] + [f'energy_{i}' for i in range(5)] +
             [f'momentum_{i}_{a}' for i in range(5) for a in 'xyz'] + ['left_right_ratio', 'flex_ext_ratio'] +
             [f'rel_{k}_{a}' for k in range(21) for a in 'xyz'] + [f'adj_dist_{i}' for i in range(9)] +
             [f'angle2d_{i}' for i in range(18)])
    return X, names


# ================================================================ B 新しい特徴量
def _bends(W):
    out = []
    for ch in FINGER_CHAINS:
        for j in range(3):
            out.append(180.0 - np.degrees(angle_3d(W[:, ch[j]], W[:, ch[j + 1]], W[:, ch[j + 2]])))
    return np.stack(out, 1).astype(np.float32)


def _ext_spread(W):
    ext, dirs = [], []
    for ch in FINGER_CHAINS:
        bones = sum(np.linalg.norm(W[:, ch[k + 1]] - W[:, ch[k]], axis=1) for k in range(1, 4))
        ext.append(np.linalg.norm(W[:, ch[4]] - W[:, ch[1]], axis=1) / (bones + 1e-12))
        dirs.append(W[:, ch[4]] - W[:, ch[1]])
    S = [np.degrees(np.arccos(np.clip((dirs[i] * dirs[i + 1]).sum(1) /
                                      (np.linalg.norm(dirs[i], axis=1) * np.linalg.norm(dirs[i + 1], axis=1) + 1e-12), -1, 1)))
         for i in range(4)]
    return np.concatenate([np.stack(ext, 1), np.stack(S, 1)], 1).astype(np.float32)


def palm_frame(W):
    """手のひらの座標系: 原点＝手首、y＝手首→中指の付け根、z＝手のひらの法線、x＝y×z。単位＝手首〜中指の付け根"""
    o = W[:, 0]
    y = W[:, 9] - o
    size = np.linalg.norm(y, axis=1)
    y = y / (size[:, None] + 1e-12)
    z = np.cross(W[:, 5] - o, W[:, 17] - o)
    z = z - (z * y).sum(1, keepdims=True) * y
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    return o, np.stack([np.cross(y, z), y, z], 1), size


def group_B1(raw, cfg, ctx):
    """手の形：曲がり（度。まっすぐ＝0）15・伸び具合（付け根〜指先÷指の長さ。まっすぐ＝1）5・となりの指の開き（度）4"""
    W = _world(raw)
    X = np.concatenate([_bends(W), _ext_spread(W)], 1)
    names = ([f'bend_{f}_{j}' for f in FINGER_NAMES for j in JOINT_NAMES] + [f'ext_{f}' for f in FINGER_NAMES] +
             [f'spread_{FINGER_NAMES[i]}_{FINGER_NAMES[i + 1]}' for i in range(4)])
    return X, names


def group_B2(raw, cfg, ctx):
    """
    指ごとの動き
      B1 の24列の変化（1・3フレームの中心差分。正＝曲げている・伸ばしている・開いている）48
      手のひらから見た指先の速さ（手全体の移動・回転を除く。指ごと＋平均、1・3フレーム）12
      その速さ ÷ 動画の中の中央値 12
    """
    W = _world(raw)
    shape = np.concatenate([_bends(W), _ext_spread(W)], 1)
    base_names = ([f'bend_{f}_{j}' for f in FINGER_NAMES for j in JOINT_NAMES] + [f'ext_{f}' for f in FINGER_NAMES] +
                  [f'spread_{FINGER_NAMES[i]}_{FINGER_NAMES[i + 1]}' for i in range(4)])
    cols, names = [], []
    for d in (1, 3):
        cols.append(signed_diff(shape, d))
        names += [f'{n}_v{d}' for n in base_names]
    o, R, size = palm_frame(W)
    tips = (np.einsum('tij,tkj->tki', R, W[:, TIPS] - o[:, None]) / (size[:, None, None] + 1e-12)).reshape(len(W), -1)
    sp, spn = [], []
    for d in (1, 3):
        v = np.linalg.norm(signed_diff(tips.astype(np.float32), d).reshape(len(W), 5, 3), axis=2)
        sp += [v, np.nanmean(v, 1, keepdims=True)]
        spn += [f'tip_speed_{f}_v{d}' for f in FINGER_NAMES] + [f'tip_speed_mean_v{d}']
    S = np.concatenate(sp, 1)
    cols += [S, rel_to_median(S)]
    names += spn + [f'{n}_rel' for n in spn]
    return np.concatenate(cols, 1).astype(np.float32), names


def _rot_angle(R, d):
    """回転 R[t-d] → R[t+d] の角度（度/フレーム）"""
    T = len(R)
    out = np.full(T, np.nan, np.float32)
    if T > 2 * d:
        M = np.einsum('tij,tkj->tik', R[2 * d:], R[:T - 2 * d])
        tr = np.trace(M, axis1=1, axis2=2)
        out[d:T - d] = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1))) / (2 * d)
    return out


def group_B3(raw, cfg, ctx):
    """手の向き：手首→中指の付け根の向き（x,y,z）・手のひらの法線（x,y,z）・向きの変わる速さ（度/フレーム、1・3フレーム）"""
    W = _world(raw)
    o, R, size = palm_frame(W)
    X = np.concatenate([R[:, 1], R[:, 2], _rot_angle(R, 1)[:, None], _rot_angle(R, 3)[:, None]], 1).astype(np.float32)
    X[~valid_of(raw['lm'])] = np.nan
    return X, ['dir_x', 'dir_y', 'dir_z', 'normal_x', 'normal_y', 'normal_z', 'turn_v1', 'turn_v3']


def group_B4(raw, cfg, ctx):
    """体に対する位置：手首の横・縦（両肩の中点が原点・肩幅単位）・手の大きさ÷肩幅・体と右手が取れたか"""
    w, h = raw['width'], raw['height']
    T = len(raw['lm'])
    X = np.full((T, 5), np.nan, np.float32)
    for t in range(T):
        P = raw['pose'][t]
        pose = None if np.isnan(P).any() else [tuple(p) for p in P]
        hands = [] if np.isnan(raw['lm'][t]).any() else [[(p[0], p[1]) for p in raw['lm'][t]]]
        o = body_location.locate(pose, hands, w, h)
        scale = np.nan
        if o['hand_ok']:
            sw = np.linalg.norm((P[L_SHOULDER, :2] - P[R_SHOULDER, :2]) * [w, h])
            hs = np.linalg.norm((raw['lm'][t, 0, :2] - raw['lm'][t, 9, :2]) * [w, h])
            scale = hs / sw if sw > 0 else np.nan
        X[t] = [o['loc_x'] if o['loc_x'] is not None else np.nan, o['loc_y'] if o['loc_y'] is not None else np.nan,
                scale, o['pose_ok'], o['hand_ok']]
    ctx['B4'] = X
    return X, ['loc_x', 'loc_y', 'hand_size_ratio', 'pose_ok', 'hand_ok']


def group_B6(raw, cfg, ctx):
    """手全体の動き：手首の速さ（肩幅単位、1・3フレーム）・動く向き（横・縦の成分）・速さの変化、速さ÷動画の中の中央値"""
    loc = ctx.get('B4')
    if loc is None:
        loc = group_B4(raw, cfg, ctx)[0]
    xy = loc[:, :2]
    v1, v3 = shift_diff(xy, 1), shift_diff(xy, 3)
    d = signed_diff(xy, 3)
    dirn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    acc = signed_diff(v1[:, None], 1)[:, 0]
    S = np.stack([v1, v3], 1)
    R = rel_to_median(S)
    X = np.concatenate([S, dirn, acc[:, None], R, rel_to_median(np.abs(acc[:, None]))], 1).astype(np.float32)
    return X, ['wrist_speed_v1', 'wrist_speed_v3', 'move_dir_x', 'move_dir_y', 'wrist_accel',
               'wrist_speed_v1_rel', 'wrist_speed_v3_rel', 'wrist_accel_rel']


def group_B7(raw, cfg, ctx):
    v = valid_of(raw['lm']).astype(np.float32)
    return np.stack([v, np.r_[0, np.abs(np.diff(v))]], 1).astype(np.float32), ['hand', 'hand_change']


# ================================================================ B8〜B12 動きの形（濁点・半濁点・ー の動きと遷移を見分ける）
def _wrist_xy(raw, cfg, ctx):
    """体に対する手首の位置（B4 の横・縦。肩幅単位）"""
    loc = ctx.get('B4')
    if loc is None:
        loc = group_B4(raw, cfg, ctx)[0]
    return loc[:, :2].astype(np.float64)


def _move_weight(xy):
    """
    動きの大きさの重み r/(1+r)。r = 手首の速さ（3フレーム）÷ 動画の中の中央値。
    止まっているとき（向きが骨格の揺れで決まらないとき）は 0 に近づく。決め打ちの閾値は使わない
    """
    r = rel_to_median(shift_diff(xy, 3)[:, None])[:, 0].astype(np.float64)
    return r / (1 + r)


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def _lag(x, k):
    """k フレーム前の値（最初の k フレームは NaN）"""
    out = np.full(x.shape, np.nan)
    if len(x) > k:
        out[k:] = x[:-k]
    return out


def group_B8(raw, cfg, ctx):
    """
    移動の向きの変化（前のフレームとの比較）
      今の移動の向き（横 x・縦 y に対する角度。3フレームの差分の向き）と k フレーム前（k=1,3,5）の移動の向きのなす角 Δθ を
        turn_k   = w × (1 − cos Δθ)   向きが変わった大きさ（まっすぐ＝0、逆向き＝2w）
        turnsg_k = w × sin Δθ          曲がる向き（左回り＋・右回り−）
      w = 動きの大きさの重み（止まっているときは 0 に近い）。角度は cos・sin で入れるので ±180° のつなぎ目が無い
    """
    xy = _wrist_xy(raw, cfg, ctx)
    d = _unit(signed_diff(xy, 3).astype(np.float64))
    w = _move_weight(xy)
    cols, names = [], []
    for k in (1, 3, 5):
        p = _lag(d, k)
        wk = np.sqrt(w * _lag(w[:, None], k)[:, 0])           # 今と k フレーム前の両方が動いているときだけ大きい
        cos = (d * p).sum(1)
        sin = p[:, 0] * d[:, 1] - p[:, 1] * d[:, 0]
        cols += [wk * (1 - cos), wk * sin]
        names += [f'turn_{k}', f'turnsg_{k}']
    return np.stack(cols, 1).astype(np.float32), names


def _window_sum(v, h):
    """各フレームを中心とする ±h フレームの和（NaN を含む窓は NaN）"""
    T = len(v)
    bad = ~np.isfinite(v)
    if v.ndim == 1:
        v, bad = v[:, None], bad[:, None]
    bad = bad.any(1)
    c = np.vstack([np.zeros((1, v.shape[1])), np.cumsum(np.where(np.isfinite(v), v, 0), 0)])
    cb = np.r_[0, np.cumsum(bad)]
    out = np.full(v.shape, np.nan)
    if T > 2 * h:
        a, b = np.arange(0, T - 2 * h), np.arange(2 * h + 1, T + 1)
        s = c[b] - c[a]
        s[(cb[b] - cb[a]) > 0] = np.nan
        out[h:T - h] = s
    return out


def group_B9(raw, cfg, ctx):
    """
    動きのまっすぐさ（窓＝文字区間の長さの中央値 char_window と、その半分。学習データから決まる）
      straight_*  = 始点から終点までの距離 ÷ 実際に動いた道のり（直線＝1、曲がるほど・行って戻るほど小さい）
      consist_*   = 窓の中の各ステップの向き（単位ベクトル）を、動きの大きさの重みで平均した長さ（同じ向きに動き続けると1。
                    道のりではなく重みで平均するので、小さく行ったり来たりする揺れの影響が straight と違う）
    """
    xy = _wrist_xy(raw, cfg, ctx)
    step = np.diff(xy, axis=0, prepend=np.full((1, 2), np.nan))
    slen = np.linalg.norm(step, axis=1)
    win = char_window(cfg)
    # 各ステップの向き（単位ベクトル）と重み（動きの大きさ r/(1+r)。止まっているステップの揺れは効かない）
    r = rel_to_median(slen[:, None].astype(np.float32))[:, 0].astype(np.float64)
    ws = r / (1 + r)
    wu = _unit(step) * ws[:, None]
    cols, names = [], []
    for tag, h in (('full', max(1, win // 2)), ('half', max(1, win // 4))):
        path = _window_sum(slen, h)[:, 0]
        T = len(xy)
        chord = np.full(T, np.nan)
        if T > 2 * h:
            chord[h:T - h] = np.linalg.norm(xy[2 * h:] - xy[:T - 2 * h], axis=1)
        straight = chord / (path + 1e-12)
        num = np.linalg.norm(_window_sum(wu, h), axis=1)
        consist = num / (_window_sum(ws, h)[:, 0] + 1e-12)
        cols += [np.clip(straight, 0, 1), np.clip(consist, 0, 1)]
        names += [f'straight_{tag}', f'consist_{tag}']
    return np.stack(cols, 1).astype(np.float32), names


def group_B10(raw, cfg, ctx):
    """
    手首の速さと、指の形・手の向きの変化の比（1・3フレーム）
      wrist_vs_shape_k  = a / (a + b)   a = 手首の速さ ÷ 動画の中の中央値、b = 指の形（B1 の24列）の変化の速さ ÷ 動画の中の中央値
      wrist_vs_orient_k = a / (a + o)   o = 手の向きの変わる速さ ÷ 動画の中の中央値
      手首は動くのに指の形・向きが変わらない（濁点・半濁点・ー の移動）→ 1 に近い。形が変わる（遷移）→ 小さい。
      どちらも中央値で割ってから比べるので、単位の違いと個人差をそろえる
    """
    xy = _wrist_xy(raw, cfg, ctx)
    W = _world(raw)
    shape = np.concatenate([_bends(W), _ext_spread(W)], 1)
    shape = (shape - np.nanmean(shape, 0)) / (np.nanstd(shape, 0) + 1e-6)   # 列ごとの単位をそろえる（その動画の中で）
    o, R, size = palm_frame(W)
    cols, names = [], []
    for d in (1, 3):
        a = rel_to_median(shift_diff(xy, d)[:, None])[:, 0]
        b = rel_to_median(shift_diff(shape.astype(np.float32), d)[:, None])[:, 0]
        r = rel_to_median(_rot_angle(R, d)[:, None])[:, 0]
        cols += [a / (a + b + 1e-6), a / (a + r + 1e-6)]
        names += [f'wrist_vs_shape_{d}', f'wrist_vs_orient_{d}']
    X = np.stack(cols, 1).astype(np.float32)
    X[~valid_of(raw['lm'])] = np.nan
    return X, names


def group_B11(raw, cfg, ctx):
    """
    手の向きを基準にした移動の向き（画像の上で）
      手の縦の軸 = 手首→中指の付け根、手の横の軸 = 小指の付け根→人差し指の付け根（どちらも画像の座標）
      移動の向き（手首の3フレームの差分）と、それぞれの軸のなす角を cos・sin で、動きの大きさの重み w を掛けて入れる。
      体やカメラの向きが変わっても、手から見た表現の向き（指の方へ・横へ など）としてそろう
    """
    w_, h_ = raw['width'], raw['height']
    P = raw['lm'][:, :, :2].astype(np.float64) * [w_, h_]
    along = _unit(P[:, 9] - P[:, 0])
    across = _unit(P[:, 5] - P[:, 17])
    d = _unit(signed_diff(P[:, 0], 3).astype(np.float64))
    w = _move_weight(_wrist_xy(raw, cfg, ctx))
    cols = []
    for ax in (along, across):
        cols += [w * (d * ax).sum(1), w * (ax[:, 0] * d[:, 1] - ax[:, 1] * d[:, 0])]
    return np.stack(cols, 1).astype(np.float32), ['mv_along_cos', 'mv_along_sin', 'mv_across_cos', 'mv_across_sin']


def group_B12(raw, cfg, ctx):
    """
    腕の動き（Pose の右の肩・肘・手首。肩幅単位）
      前腕（肘→手首）と上腕（肩→肘）の向き（cos・sin）4
      肘の位置（両肩の中点から。横・縦）2
      肘の速さ（1・3フレーム）と ÷ 動画の中の中央値 4
      前腕の向きの変わる速さ（度/フレーム、1・3フレーム）2
      肘の速さ ÷ (肘の速さ ＋ 手首の速さ)：腕全体で動かす（濁点・半濁点・ー）と大きく、手首から先だけ動く（遷移）と小さい 1
    """
    flip = bool(cfg.get('flip'))
    sh, el, wr = ((11, 13, 15) if flip else (12, 14, 16))            # 反転した画像では Pose の「右」は実際の左
    w_, h_ = raw['width'], raw['height']
    pose = raw['pose'].astype(np.float64)
    P = pose[:, :, :2] * [w_, h_]
    vis = pose[:, :, 2]
    ok = (vis[:, [11, 12, sh, el, wr]] >= LM_VIS).all(1)
    sw = np.linalg.norm(P[:, 11] - P[:, 12], axis=1)
    sw = np.where(sw > 0, sw, np.nan)
    P = P / sw[:, None, None]
    P[~ok] = np.nan
    mid = (P[:, 11] + P[:, 12]) / 2
    fore = _unit(P[:, wr] - P[:, el])
    upper = _unit(P[:, el] - P[:, sh])
    elbow = P[:, el] - mid
    ev = np.stack([shift_diff(elbow, 1), shift_diff(elbow, 3)], 1)
    wv = shift_diff(P[:, wr] - mid, 3)
    ang = np.degrees(np.arctan2(fore[:, 1], fore[:, 0]))
    turn = []
    for d in (1, 3):
        t = np.full(len(ang), np.nan)
        if len(ang) > 2 * d:
            t[d:len(ang) - d] = np.abs((ang[2 * d:] - ang[:len(ang) - 2 * d] + 180) % 360 - 180) / (2 * d)
        turn.append(t)
    X = np.concatenate([fore, upper, elbow, ev, rel_to_median(ev.astype(np.float32)), np.stack(turn, 1),
                        (ev[:, 1] / (ev[:, 1] + wv + 1e-12))[:, None]], 1).astype(np.float32)
    return X, ['fore_cos', 'fore_sin', 'upper_cos', 'upper_sin', 'elbow_x', 'elbow_y', 'elbow_speed_v1', 'elbow_speed_v3',
               'elbow_speed_v1_rel', 'elbow_speed_v3_rel', 'fore_turn_v1', 'fore_turn_v3', 'elbow_vs_wrist']


# ================================================================ C 確信度
_models = {}
HANDSHAPE_SEQ = 10          # 手型7クラスSVM が学習したときの窓（10フレーム）
MOTION_WINDOW = 15


def _handshape(cfg):
    if not all(exists(cfg[k]) for k in ('handshape_model', 'handshape_scaler', 'handshape_dir')):
        raise RuntimeError('C1 には手型7クラスSVM（config の handshape_*）が必要です')
    key = ('hs', cfg['handshape_model'])
    if key not in _models:
        import joblib
        _models[key] = {'svm': joblib.load(Path(cfg['handshape_model']).expanduser()),
                        'scaler': joblib.load(Path(cfg['handshape_scaler']).expanduser()),
                        'mod': isolated_import(cfg['handshape_dir'], ['generate_skeleton_training_data'])['generate_skeleton_training_data']}
    return _models[key]


def group_C1(raw, cfg, ctx):
    """手型7クラスSVM：手が取れたフレームを並べ、各フレームを中心とする10フレームで7クラスの確率"""
    pack = _handshape(cfg)
    lm = raw['lm']
    idx = np.flatnonzero(valid_of(lm))
    C = len(pack['svm'].classes_)
    P = np.full((len(lm), C), np.nan, np.float32)
    if len(idx):
        ext = pack['mod'].SkeletonFeatureExtractor.extract_features_from_frame
        F = np.asarray([ext(SimpleNamespace(landmark=[SimpleNamespace(x=float(a[0]), y=float(a[1]), z=float(a[2])) for a in lm[t]]))
                        for t in idx], np.float32)
        n = len(F)
        if n < HANDSHAPE_SEQ:
            F = F[np.linspace(0, n - 1, HANDSHAPE_SEQ).round().astype(int)]
        m = len(F)
        starts = np.clip(np.arange(n) * (m / n) - HANDSHAPE_SEQ // 2, 0, m - HANDSHAPE_SEQ).astype(int)
        P[idx] = pack['svm'].predict_proba(pack['scaler'].transform(np.stack([F[s:s + HANDSHAPE_SEQ].reshape(-1) for s in starts])))
    S, sn = prob_summary(P, 'hs')
    return np.concatenate([P, S], 1), [f'hs_p{c}' for c in pack['svm'].classes_] + sn


def _motion(cfg, key):
    path = cfg[key]
    if not (exists(path) and exists(cfg['motion_repo'])):
        raise RuntimeError(f'動きのモデル（config の {key}）が見つかりません')
    k = ('mo', path)
    if k not in _models:
        import torch
        M = isolated_import(cfg['motion_repo'], ['features', 'models'])
        ck = torch.load(Path(path).expanduser(), map_location='cpu', weights_only=False)
        net = M['models'].build_model(ck['model'], ck['in_dim'], ck['num_classes'])
        net.load_state_dict(ck['state_dict'])
        net.eval()
        _models[k] = {'net': net, 'ck': ck, 'features': M['features']}
    return _models[k]


def _motion_group(raw, cfg, key, prefix):
    import torch
    pack = _motion(cfg, key)
    ck, lm = pack['ck'], raw['lm']
    T = len(lm)
    C = int(ck['num_classes'])
    P = np.full((T, C), np.nan, np.float32)
    seq = pack['features'].compute_features(lm, raw['width'], raw['height'], ck['features'], raw['fps'])
    seq = np.nan_to_num((seq - ck['mean']) / ck['std']).astype(np.float32)
    valid = valid_of(lm)
    half = MOTION_WINDOW // 2
    xs, ms, ts = [], [], []
    for t in range(T):
        a, b = max(0, t - half), min(T, t + half + 1)
        if not valid[a:b].any():
            continue
        x = np.zeros((MOTION_WINDOW, seq.shape[1]), np.float32)
        x[:b - a] = seq[a:b]
        mk = np.zeros(MOTION_WINDOW, bool)
        mk[:b - a] = True
        xs.append(x), ms.append(mk), ts.append(t)
    with torch.no_grad():
        for i in range(0, len(ts), 256):
            P[ts[i:i + 256]] = torch.softmax(pack['net'](torch.from_numpy(np.stack(xs[i:i + 256])),
                                                         torch.from_numpy(np.stack(ms[i:i + 256]))), 1).numpy()
    S, sn = prob_summary(P, prefix)
    return np.concatenate([P, S], 1), [f'{prefix}_p{c}' for c in range(C)] + sn


def group_C2t(raw, cfg, ctx):
    """動き5クラス（Transformer）：各フレームを中心とする15フレームの窓"""
    return _motion_group(raw, cfg, 'motion_transformer', 'mot')


def group_C2c(raw, cfg, ctx):
    """動き5クラス（1D-CNN）：各フレームを中心とする15フレームの窓"""
    return _motion_group(raw, cfg, 'motion_cnn', 'moc')


def _char_mods(cfg):
    return isolated_import(cfg['character_repo'], ['common', 'skeleton', 'features', 'models'])


def _char_pack(cfg, key):
    path = cfg[key]
    if not exists(path):
        raise RuntimeError(f'単体認識のモデル（config の {key}）が見つかりません')
    k = ('ch', path)
    if k not in _models:
        import joblib
        p = Path(path).expanduser()
        if p.suffix == '.joblib':
            _models[k] = {'type': 'svm', **joblib.load(p)}
        else:
            import torch
            M = _char_mods(cfg)
            d = torch.load(p, map_location='cpu', weights_only=False)
            net = M['models'].build_model(d['model'], d['in_dim'], len(d['classes']))
            net.load_state_dict(d['state_dict'])
            net.eval()
            d['net'], d['type'] = net, 'seq'
            if 'S' in M['features'].parse_set(d['features']):          # 統一モデルは静止状態SVMの確率も入力にする
                d['svm'] = joblib.load(p.parent / f"svm_{d['svm_features']}.joblib")
            _models[k] = d
    return _models[k]


def _svm_probs(F, pack, blocks, valid):
    feat = F.build(pack['features'], blocks)
    p = np.full((len(feat), len(pack['classes'])), np.nan, np.float32)
    if valid.any():
        q = np.zeros((int(valid.sum()), len(pack['classes'])), np.float32)
        q[:, pack['svm'].classes_] = pack['svm'].predict_proba(feat[valid])
        p[valid] = q
    return p


def char_window(cfg):
    """
    動作指文字・統一モデルの窓の長さ = 学習データの文字区間（静止・動作が続く区間）の長さの中央値。
    決め打ちせずにデータから決める（seg_data が cfg['char_window'] に入れる）
    """
    return int(cfg.get('char_window') or 15)


def _seq_probs(F, pack, blocks, valid, win):
    import torch
    extra = None
    if 'svm' in pack:                     # 統一モデル：静止状態SVMの確率も入力にする
        extra = {'S': np.nan_to_num(_svm_probs(F, {'type': 'svm', **pack['svm']}, blocks, valid))}
    seq = F.build(pack['features'], blocks, extra)
    seq = np.nan_to_num((seq - pack['mean']) / pack['std']).astype(np.float32)
    T = len(seq)
    P = np.full((T, len(pack['classes'])), np.nan, np.float32)
    half = win // 2
    ts = [t for t in range(T) if valid[max(0, t - half):t + half + 1].any()]
    with torch.no_grad():
        for i in range(0, len(ts), 128):
            chunk = ts[i:i + 128]
            idx = np.clip(np.array(chunk)[:, None] + np.arange(-half, win - half)[None], 0, T - 1)
            x = torch.from_numpy(seq[idx])
            P[chunk] = torch.softmax(pack['net'](x, torch.ones(x.shape[:2], dtype=torch.bool)), 1).numpy()
    return P


class _modules_visible:
    """fingerspelling-character の関数の中で後から import されるモジュール（skeleton など）を、使う間だけ見えるようにする"""

    def __init__(self, mods):
        self.mods = mods

    def __enter__(self):
        import sys
        self.saved = {n: sys.modules.get(n) for n in self.mods}
        sys.modules.update(self.mods)

    def __exit__(self, *a):
        import sys
        for n, m in self.saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def _char_all(raw, cfg, ctx):
    if 'char_probs' in ctx:
        return ctx['char_probs']
    with _modules_visible(_char_mods(cfg)):
        return _char_all_inner(raw, cfg, ctx)


def _char_all_inner(raw, cfg, ctx):
    M = _char_mods(cfg)
    F = M['features']
    packs = {k: _char_pack(cfg, k) for k in ('char_static', 'char_dynamic', 'char_unified')}
    need = set()
    for p in packs.values():
        need |= set(F.parse_set(p['features'])) - {'S'}
        if p['type'] == 'seq' and 'svm' in p:
            need |= set(F.parse_set(p['svm']['features']))
    lm, valid = raw['lm'], valid_of(raw['lm'])
    blocks = F.compute_blocks(lm, raw['world'], raw['width'], raw['height'], need=tuple(need))
    win = char_window(cfg)
    out = {'static': _svm_probs(F, packs['char_static'], blocks, valid),
           'dynamic': _seq_probs(F, packs['char_dynamic'], blocks, valid, win),
           'unified': _seq_probs(F, packs['char_unified'], blocks, valid, win)}
    ctx['char_probs'] = out
    return out


def group_C3(raw, cfg, ctx):
    """単体認識の3モデル：それぞれ最大値・2位との差・エントロピー・確率の変化"""
    cols, names = [], []
    for k, P in _char_all(raw, cfg, ctx).items():
        X, n = prob_summary(P, f'ch_{k}')
        cols.append(X)
        names += n
    return np.concatenate(cols, 1), names


def group_C3top(raw, cfg, ctx):
    """単体認識の3モデルの 1〜5位の確率（大きい順）"""
    cols, names = [], []
    for k, P in _char_all(raw, cfg, ctx).items():
        s = -np.sort(-np.nan_to_num(P, nan=np.nan), axis=1)[:, :5]
        s[np.isnan(P).all(1)] = np.nan
        cols.append(s.astype(np.float32))
        names += [f'ch_{k}_top{i + 1}' for i in range(5)]
    return np.concatenate(cols, 1), names


# ================================================================ L 左手（文章の中で 指文字／それ以外 を見分けるため）
def group_L(raw, cfg, ctx):
    """
    Pose の左手の手がかり（肩幅単位、両肩の中点から）6
      left_h 左手首の高さ（上が正）・left_x 左手首の横の位置（体の外側が正）・left_speed log(1+速さ÷動画の中の中央値)・
      hands_dist 両手首の距離・hands_sync 両手が同じ向きか左右対称に一緒に動く度合い（止まっていれば 0）・left_seen 左手首が見えるか
    両手を使う手話では左手が上がって動き、指文字では右手だけが動く
    """
    flip = bool(cfg.get('flip'))
    (lsh, lwr), (rsh, rwr) = ((12, 16), (11, 15)) if flip else ((11, 15), (12, 16))
    w, h = raw['width'], raw['height']
    pose = np.asarray(raw['pose'], np.float64)
    T = len(pose)
    names = ['left_h', 'left_x', 'left_speed', 'hands_dist', 'hands_sync', 'left_seen']
    if T == 0:
        return np.zeros((0, len(names)), np.float32), names
    P = pose[:, :, :2] * [w, h]
    seen = (pose[:, [lsh, rsh, lwr], 2] >= LM_VIS).all(1)
    ok = seen & (pose[:, rwr, 2] >= LM_VIS)
    sw = np.linalg.norm(P[:, lsh] - P[:, rsh], axis=1)
    sw = np.where(seen & (sw > 0), sw, np.nan)
    mid = (P[:, lsh] + P[:, rsh]) / 2
    L = (P[:, lwr] - mid) / sw[:, None]
    R = (P[:, rwr] - mid) / sw[:, None]
    R[~ok] = np.nan
    side = np.sign(P[:, lsh, 0] - P[:, rsh, 0])                  # 画像の上で、左肩が右肩のどちら側か（外側を正にそろえる）
    vl = np.full(L.shape, np.nan)
    vr = np.full(R.shape, np.nan)
    if T > 2:
        vl[1:-1] = (L[2:] - L[:-2]) / 2
        vr[1:-1] = (R[2:] - R[:-2]) / 2
    sl, sr = np.linalg.norm(vl, axis=1), np.linalg.norm(vr, axis=1)

    def rel(x):                                                   # ÷ 動いているフレームの速さの中央値
        pos = x[np.isfinite(x) & (x > 0)]
        m = np.median(pos) if len(pos) else np.nan
        return x / m if np.isfinite(m) and m > 0 else np.zeros_like(x)

    rl, rr = rel(sl), rel(sr)
    wl, wr = rl / (1 + rl), rr / (1 + rr)
    ul, ur = vl / (sl[:, None] + 1e-12), vr / (sr[:, None] + 1e-12)
    sync = np.sqrt(wl * wr) * np.maximum((ul * ur).sum(1), (ul * (ur * [-1, 1])).sum(1))
    X = np.stack([-L[:, 1], L[:, 0] * side, np.log1p(rl), np.linalg.norm(L - R, axis=1), sync, seen.astype(float)], 1)
    return X.astype(np.float32), names


# ================================================================ LB* 左手（右手と同じ特徴量を、左右を反転した左手で作る）と HH 両手の関係
# 左手の骨格（raw の lm_left・world_left。landmarks.load_left で取る）を左右に反転し、Pose も左右を入れ替えると、
# 左手が「右手」として見えるので、右手の特徴量の関数をそのまま使える（列名の頭に lh_ を付ける）。
#   LB1 手の形 / LB2 指の動き / LB3 手の向き / LB6 手全体の動き / LB8 移動の向きの変化 / LB9 動きのまっすぐさ /
#   LB10 手首の速さと指の形の変化の比 / LB11 手の向きを基準にした移動の向き / LB12 左腕の動き（Pose だけ）
# 左手が見えないフレームは NaN（学習では平均＝0 になる）
POSE_SWAP = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21, 24, 23, 26, 25,
             28, 27, 30, 29, 32, 31]
LEFT_BASE = {'LB1': 'B1', 'LB2': 'B2', 'LB3': 'B3', 'LB6': 'B6', 'LB8': 'B8', 'LB9': 'B9', 'LB10': 'B10', 'LB11': 'B11',
             'LB12': 'B12'}


def mirror_left(raw):
    """左手を左右反転して「右手」にした raw（Pose も左右反転して左右の番号を入れ替える）"""
    T = len(raw['lm'])
    lm = np.asarray(raw.get('lm_left', np.full((T, 21, 3), np.nan)), np.float32).copy()
    wd = np.asarray(raw.get('world_left', np.full((T, 21, 3), np.nan)), np.float32).copy()
    lm[..., 0] = 1.0 - lm[..., 0]
    wd[..., 0] = -wd[..., 0]
    pose = np.asarray(raw['pose'], np.float32)[:, POSE_SWAP].copy()
    pose[..., 0] = 1.0 - pose[..., 0]
    return {**{k: v for k, v in raw.items() if k not in ('lm', 'world', 'pose', 'lm_left', 'world_left')},
            'lm': lm, 'world': wd, 'pose': pose}


def _left_group(base):
    def f(raw, cfg, ctx):
        if '_mirror' not in ctx:
            ctx['_mirror'], ctx['_lctx'] = mirror_left(raw), {}
        X, names = GROUPS[base](ctx['_mirror'], cfg, ctx['_lctx'])
        return X, [f'lh_{n}' for n in names]
    f.base = base
    return f


def group_HH(raw, cfg, ctx):
    """
    両手の関係（肩幅単位、画像の座標）10
      rel_x, rel_y      左手首 − 右手首（体の外側・上を正にそろえる）
      center_dist       両手の中心（手首と中指の付け根の中点）の距離
      touch             片方の手の21点ともう片方の手の21点のいちばん近い距離 ÷ 手の大きさ（触れていると 0 に近い）
      sym_x, sym_y      左右対称のずれ（体の中心から見た横の位置の和・高さの差。対称なら 0）
      move_same, move_mirror 両手の動きが同じ向き / 左右対称の向き（動きの大きさで重み付け。止まっていれば 0）
      both_seen, left_seen   両手が見えるか / 左手が見えるか
    """
    w, h = raw['width'], raw['height']
    T = len(raw['lm'])
    R = np.asarray(raw['lm'], np.float64)[:, :, :2] * [w, h]
    L = np.asarray(raw.get('lm_left', np.full((T, 21, 3), np.nan)), np.float64)[:, :, :2] * [w, h]
    pose = np.asarray(raw['pose'], np.float64)
    P = pose[:, :, :2] * [w, h]
    flip = bool(cfg.get('flip'))
    lsh, rsh = (12, 11) if flip else (11, 12)
    sh_ok = (pose[:, [lsh, rsh], 2] >= LM_VIS).all(1)
    sw = np.linalg.norm(P[:, lsh] - P[:, rsh], axis=1)
    sw = np.where(sh_ok & (sw > 0), sw, np.nan)
    mid = (P[:, lsh] + P[:, rsh]) / 2
    side = np.sign(P[:, lsh, 0] - P[:, rsh, 0])
    side = np.where(side == 0, 1, side)
    rs, ls = np.isfinite(R).all((1, 2)), np.isfinite(L).all((1, 2))
    both = rs & ls
    cr, cl = (R[:, 0] + R[:, 9]) / 2, (L[:, 0] + L[:, 9]) / 2
    rel = (L[:, 0] - R[:, 0]) / sw[:, None]
    rel_x, rel_y = rel[:, 0] * side, -rel[:, 1]
    cdist = np.linalg.norm(cr - cl, axis=1) / sw
    size = (np.linalg.norm(R[:, 0] - R[:, 9], axis=1) + np.linalg.norm(L[:, 0] - L[:, 9], axis=1)) / 2
    d = np.linalg.norm(R[:, :, None, :] - L[:, None, :, :], axis=-1).reshape(T, -1)
    touch = np.nanmin(np.where(both[:, None], d, np.inf), axis=1) / np.where(size > 0, size, np.nan)
    touch[~both] = np.nan
    xr, xl = (cr[:, 0] - mid[:, 0]) * side, (cl[:, 0] - mid[:, 0]) * side
    sym_x = (xr + xl) / sw
    sym_y = (cl[:, 1] - cr[:, 1]) / sw
    vr, vl = np.full(cr.shape, np.nan), np.full(cl.shape, np.nan)
    if T > 2:
        vr[1:-1], vl[1:-1] = (cr[2:] - cr[:-2]) / 2, (cl[2:] - cl[:-2]) / 2
    sr, sl = np.linalg.norm(vr, axis=1), np.linalg.norm(vl, axis=1)

    def wgt(x):
        pos = x[np.isfinite(x) & (x > 0)]
        m = np.median(pos) if len(pos) else np.nan
        r = x / m if np.isfinite(m) and m > 0 else np.zeros_like(x)
        return r / (1 + r)

    wb = np.sqrt(wgt(sr) * wgt(sl))
    ur, ul = vr / (sr[:, None] + 1e-12), vl / (sl[:, None] + 1e-12)
    same = wb * (ur * ul).sum(1)
    mirror = wb * (ur * (ul * [-1, 1])).sum(1)
    X = np.stack([rel_x, rel_y, cdist, touch, sym_x, sym_y, same, mirror, both.astype(float), ls.astype(float)], 1)
    for j in range(8):                                            # 両手が見えないフレームは両手の関係を NaN
        X[~both, j] = np.nan
    return X.astype(np.float32), ['hh_rel_x', 'hh_rel_y', 'hh_center_dist', 'hh_touch', 'hh_sym_x', 'hh_sym_y',
                                  'hh_move_same', 'hh_move_mirror', 'hh_both_seen', 'hh_left_seen']


# ================================================================ HD 頭の向き（Pose）・MO 口の動き（Face Mesh）
def group_HD(raw, cfg, ctx):
    """
    頭の向きと動き（Pose の鼻・目・耳・肩。耳の間の距離で割る）6
      head_yaw 左右の向き（鼻が耳の中点からどれだけ横にずれたか）・head_pitch 上下（鼻と目の高さの差）・head_roll 傾き（目を結ぶ線の角度）・
      head_speed 頭の動きの速さ（÷動画の中の中央値の log）・head_to_shoulder 肩の中点から鼻までの高さ（うなずき・前に出る）・head_seen
    """
    w, h = raw['width'], raw['height']
    pose = np.asarray(raw['pose'], np.float64)
    T = len(pose)
    names = ['head_yaw', 'head_pitch', 'head_roll', 'head_speed', 'head_to_shoulder', 'head_seen']
    if T == 0:
        return np.zeros((0, 6), np.float32), names
    P = pose[:, :, :2] * [w, h]
    seen = (pose[:, [0, 2, 5, 7, 8, 11, 12], 2] >= LM_VIS).all(1)
    ear = (P[:, 7] + P[:, 8]) / 2
    eye = (P[:, 2] + P[:, 5]) / 2
    ed = np.linalg.norm(P[:, 7] - P[:, 8], axis=1)
    ed = np.where(seen & (ed > 0), ed, np.nan)
    yaw = (P[:, 0, 0] - ear[:, 0]) / ed
    pitch = (P[:, 0, 1] - eye[:, 1]) / ed
    roll = np.arctan2(P[:, 5, 1] - P[:, 2, 1], P[:, 5, 0] - P[:, 2, 0])
    roll = np.where(np.abs(roll) > np.pi / 2, roll - np.sign(roll) * np.pi, roll)
    nose = P[:, 0] / ed[:, None]
    v = np.full(T, np.nan)
    if T > 2:
        v[1:-1] = np.linalg.norm(nose[2:] - nose[:-2], axis=1) / 2
    pos = v[np.isfinite(v) & (v > 0)]
    m = np.median(pos) if len(pos) else np.nan
    speed = np.log1p(v / m) if np.isfinite(m) and m > 0 else np.zeros(T)
    sh = (P[:, 11] + P[:, 12]) / 2
    to_sh = (sh[:, 1] - P[:, 0, 1]) / ed
    X = np.stack([yaw, pitch, roll, speed, to_sh, seen.astype(float)], 1)
    X[~seen, :5] = np.nan
    return X.astype(np.float32), names


def group_MO(raw, cfg, ctx):
    """
    口の動き（Face Mesh。顔の高さ・幅で割る）6
      mouth_open 内側の唇の上下の間 ÷ 顔の高さ・mouth_width 口の幅 ÷ 顔の幅・mouth_open_v 開き方の変わる速さ・
      mouth_open_std 窓（文字区間の長さの中央値の2倍）の中の開き方のばらつき（話している・口型を作っている）・
      mouth_cycles 窓の中で開いたり閉じたりした回数（開き方が窓の中の平均をまたいだ回数）・face_seen
    指文字の単語を口で言いながら表すことが多いので、口が動いているかを見る
    """
    T = len(raw['lm'])
    names = ['mouth_open', 'mouth_width', 'mouth_open_v', 'mouth_open_std', 'mouth_cycles', 'face_seen']
    F = np.asarray(raw.get('face', np.full((T, 15, 3), np.nan)), np.float64)[:, :, :2] * [raw['width'], raw['height']]
    seen = np.isfinite(F).all((1, 2))
    fh = np.linalg.norm(F[:, 8] - F[:, 9], axis=1)
    fw = np.linalg.norm(F[:, 10] - F[:, 11], axis=1)
    op = np.linalg.norm(F[:, 0] - F[:, 1], axis=1) / np.where(fh > 0, fh, np.nan)
    wd = np.linalg.norm(F[:, 2] - F[:, 3], axis=1) / np.where(fw > 0, fw, np.nan)
    ov = np.full(T, np.nan)
    if T > 2:
        ov[1:-1] = np.abs(op[2:] - op[:-2]) / 2
    win = char_window(cfg)
    hw = max(1, win)
    c1 = np.r_[0, np.cumsum(np.nan_to_num(op))]
    c2 = np.r_[0, np.cumsum(np.nan_to_num(op) ** 2)]
    cn = np.r_[0, np.cumsum(np.isfinite(op))]
    a = np.clip(np.arange(T) - hw, 0, T)
    b = np.clip(np.arange(T) + hw + 1, 0, T)
    n = np.maximum(cn[b] - cn[a], 1)
    mean = (c1[b] - c1[a]) / n
    std = np.sqrt(np.maximum((c2[b] - c2[a]) / n - mean ** 2, 0))
    above = np.where(np.isfinite(op), op > mean, False)
    cross = np.r_[0, (above[1:] != above[:-1]).astype(float)]
    cc = np.r_[0, np.cumsum(cross)]
    cycles = (cc[b] - cc[a]) / 2
    X = np.stack([op, wd, ov, std, cycles, seen.astype(float)], 1)
    X[~seen, :5] = np.nan
    return X.astype(np.float32), names


# ================================================================ 一覧
GROUPS = {'A': group_A, 'B1': group_B1, 'B2': group_B2, 'B3': group_B3, 'B4': group_B4, 'B6': group_B6, 'B7': group_B7,
          'B8': group_B8, 'B9': group_B9, 'B10': group_B10, 'B11': group_B11, 'B12': group_B12, 'L': group_L,
          'C1': group_C1, 'C2t': group_C2t, 'C2c': group_C2c, 'C3': group_C3, 'C3top': group_C3top}
GROUPS.update({g: _left_group(b) for g, b in LEFT_BASE.items()})
GROUPS['HH'] = group_HH
GROUPS['HD'] = group_HD
GROUPS['MO'] = group_MO
LEFT_GROUPS = set(LEFT_BASE) | {'HH'}
# B5（位置のガウス分布）は学習データで作るので seg_data.Featurizer が足す（B4 が必要）
MODEL_FILES = {'B9': ['char_window'], 'MO': ['char_window'], 'C1': ['handshape_model', 'handshape_scaler'], 'C2t': ['motion_transformer'], 'C2c': ['motion_cnn'],
               'C3': ['char_static', 'char_dynamic', 'char_unified', 'char_window'],
               'C3top': ['char_static', 'char_dynamic', 'char_unified', 'char_window']}


def _tag(cfg, group):
    parts = [inspect.getsource(GROUPS[group])]
    if group in LEFT_BASE:                                        # 左手は右手の関数と反転の関数が変わったら作り直す
        parts += [inspect.getsource(GROUPS[LEFT_BASE[group]]), inspect.getsource(mirror_left)]
        group = LEFT_BASE[group]
    for k in MODEL_FILES.get(group, []):
        v = cfg.get(k)
        if isinstance(v, str) and v and Path(v).expanduser().exists():
            parts.append(f'{v}|{Path(v).expanduser().stat().st_mtime}')
        else:
            parts.append(str(v))
    return hashlib.md5('|'.join(parts).encode()).hexdigest()[:10]


def compute(raw, cfg, groups, key=None, refresh=False):
    """{グループ: (X, 列名)}。key（動画の鍵）があれば cache/features/ に保存して使い回す"""
    warnings.filterwarnings('ignore', message='All-NaN slice')
    warnings.filterwarnings('ignore', message='Mean of empty slice')
    warnings.filterwarnings('ignore', message='invalid value encountered')
    unknown = [g for g in groups if g not in GROUPS]
    if unknown:
        raise KeyError(f'知らないグループ: {unknown}（{list(GROUPS)}）')
    ctx, out = {}, {}
    for g in [g for g in GROUPS if g in groups]:
        path = CACHE_DIR / 'features' / f'{key}-{g}-{_tag(cfg, g)}.npz' if key else None
        if path is not None and path.exists() and not refresh:
            d = np.load(path)
            out[g] = (d['X'], [str(n) for n in d['names']])
            continue
        X, names = GROUPS[g](raw, cfg, ctx)
        out[g] = (X.astype(np.float32), names)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, X=out[g][0], names=np.array(names))
    return out
