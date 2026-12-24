# -*- coding: utf-8 -*-
"""
手話の文章の中で「指文字／それ以外」をフレームごとに見分けるモデル（学習は train_fs.py、使うのは sentence.py）

学習データ（フレームごとに 1＝指文字 / 0＝それ以外 / -1＝使わない）
  検証用       fs_eval_sentence_dirs（既定は 手話指文字動画実験001）の映像は、fs_eval_train_ratio（既定 0.3）の割合だけ学習に回し、
               残りは学習に使わず検証に残す（どれを学習に回したかは models/fs/<条件>.json。実験記録アプリが自動の検証から外す）
  文章映像     Fingerspelling-word-division の文章のアノテーション（annotation_output/sentence_fs.json）。
               「完了」の映像だけ。区間の中＝指文字、外＝それ以外。音声に名前が無く自動で「指文字なし」にした映像も使う（--no-auto で外す）
  指文字の単語 3クラスのアノテーション（training_data.csv）。最初の文字の始まりから最後の文字の終わりまで＝指文字、その前後＝それ以外
  正解の無い動画（3クラスのモデルで文字と出た最初から最後まで＝指文字、前後＝それ以外とする。仮の正解）
    単語（正解なし） 指文字の単語のフォルダにあって3クラスの正解が付いていない動画（fs_word_pseudo。既定で使う）
    高速など         fs_word_dirs の単語の動画（既定は Video/単語分割/高速：速く表した単語）
    単体指文字       単体指文字の学習の動画（fs_extra_dirs。既定は Video/transformer訓練/静止指文字・動作指文字・ub-moji_trimmed）

特徴量の条件
  f1_BML   右手（B1〜B7）＋動きの形（B8〜B12）＋左手（L）
  f3_BMLP_LH f2 ＋ 左手の21点から右手と同じ特徴量（手の形・指の動き・向き・動きの形）・左腕（LB12）・両手の関係（HH：
           位置関係・触れているか・左右対称の位置と動き）。左手の骨格が無い動画は取り直す（landmarks.load_left）
  f2_BMLP  f1 ＋ 1文字ずつに切る3クラスのモデルの確信度（P）
           P：遷移・静止・動作の確率、文字の確率、その窓（文字区間の長さの中央値の2倍）の中の平均・ばらつき・文字の始まりの数
              （指文字は短い文字が次々に続くので、窓の中に文字の始まりが多い）

区間の決め方
  フレームごとの確率を、2状態（指文字／それ以外）の隠れマルコフモデルで並べ直す（ビタビ）。
  状態の移りやすさは学習した文章映像の正解から、出力は 確率 ÷ 学習データでの割合 で求める（決め打ちの閾値は使わない）
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import config
import landmarks as LM
import seg_features as SF
import seg_model
from seg_data import FrameTransformer, Featurizer, compute_groups, letter_segments, load_labels, predict

B = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
M = ['B8', 'B9', 'B10', 'B11', 'B12']
LH = ['LB1', 'LB2', 'LB3', 'LB6', 'LB8', 'LB9', 'LB10', 'LB11', 'LB12', 'HH']     # 左手（右手と同じ特徴量）・左腕・両手の関係
FS_CONDITIONS = {
    'f1_BML': {'groups': B + M + ['L'], 'title': 'F1 右手＋動きの形＋左手'},
    'f2_BMLP': {'groups': B + M + ['L', 'P'], 'title': 'F2 F1＋3クラスの確信度'},
    'f3_BMLP_LH': {'groups': B + M + ['L', 'P'] + LH, 'title': 'F3 F2＋左手の21点・左腕・両手の関係'},
}
# 比べるための組み合わせ（基本＋1つずつ足す＋全部）
#   k_*  確信度だけ（P 3クラス / C1 手型7クラスSVM / C2t 動き Transformer / C2c 動き 1D-CNN / C3 単体指文字の3モデル / all 全部）
#   x_*  特徴量（右手・動きの形・左手・左手の21点・左腕・両手の関係・頭の向き・口の動き）＋ その確信度
CONF = {'P': ['P'], 'C1': ['C1'], 'C2t': ['C2t'], 'C2c': ['C2c'], 'C3': ['C3']}
CONF_TITLE = {'P': '3クラス', 'C1': '手型SVM', 'C2t': '動き Transformer', 'C2c': '動き 1D-CNN', 'C3': '単体指文字の3モデル'}
BASE = B + M + ['L'] + LH + ['HD', 'MO']
for _k, _g in CONF.items():
    FS_CONDITIONS[f'k_{_k}'] = {'groups': _g, 'title': f'確信度だけ：{CONF_TITLE[_k]}'}
FS_CONDITIONS['k_all'] = {'groups': sum(CONF.values(), []), 'title': '確信度だけ：全部'}
FS_CONDITIONS['x_base'] = {'groups': BASE, 'title': '特徴量だけ（右手・左手・両手・頭・口）'}
for _k, _g in CONF.items():
    FS_CONDITIONS[f'x_{_k}'] = {'groups': BASE + _g, 'title': f'特徴量＋{CONF_TITLE[_k]}'}
FS_CONDITIONS['x_all'] = {'groups': BASE + sum(CONF.values(), []), 'title': '特徴量＋確信度 全部'}
SUITE = [c for c in FS_CONDITIONS if c.startswith(('k_', 'x_'))]
FS_DIR = config.MODEL_DIR / 'fs'
EPS = 1e-9


def fs_model_path(cond):
    return FS_DIR / f'{cond}.pt'


def fs_available():
    return sorted(p.stem for p in FS_DIR.glob('*.pt')) if FS_DIR.is_dir() else []


def default_fs():
    av = fs_available()
    for c in ('f3_BMLP_LH', 'f2_BMLP', 'f1_BML'):
        if c in av:
            return c
    return av[0] if av else None


def seg_model_for_p(cfg):
    """P に使う3クラスのモデル（config の fs_seg_model。無ければ c9_B_M か学習済みのもの）"""
    av = seg_model.available()
    m = cfg.get('fs_seg_model') or ''
    if m in av:
        return m
    for c in ('c9_B_M', 'c2_B', 'c10_B_M_C'):
        if c in av:
            return c
    if not av:
        raise RuntimeError('3クラスの学習済みモデルがありません（P に使う）')
    return av[0]


# ---------------------------------------------------------------- P：3クラスのモデルの確信度
def _win_mean(x, h):
    T = len(x)
    c = np.r_[0, np.cumsum(np.nan_to_num(x))]
    a = np.clip(np.arange(T) - h, 0, T)
    b = np.clip(np.arange(T) + h + 1, 0, T)
    return (c[b] - c[a]) / np.maximum(b - a, 1)


def p_features(video, cfg, seg_cond):
    """→ (X (T,8), 列名)。3クラスの予測は動画・モデルごとに cache/features/ に保存"""
    mp = seg_model.model_path(seg_cond)
    tag = hashlib.md5(f'{mp.resolve()}|{mp.stat().st_mtime}|p1'.encode()).hexdigest()[:10]
    path = config.CACHE_DIR / 'features' / f'{LM.video_key(video, cfg)}-P-{tag}.npz'
    names = ['p_gap', 'p_static', 'p_motion', 'p_letter', 'p_letter_win', 'p_letter_std', 'letter_starts_win', 'letter_len_rel']
    if path.exists():
        return np.load(path)['X'], names
    r = seg_model.segment_video(video, seg_cond, cfg)
    P = np.asarray(r['probs'], np.float64)
    T = len(P)
    pack = seg_model.load(seg_cond)
    win = int((pack.get('cfg') or {}).get('char_window') or SF.char_window(cfg))
    h = max(1, win)                                               # 窓 ±1文字分（文字区間の長さの中央値）
    letter = P[:, 1] + P[:, 2] if T else np.zeros(0)
    lw = _win_mean(letter, h)
    sd = np.sqrt(np.maximum(_win_mean(letter ** 2, h) - lw ** 2, 0))
    is_l = P.argmax(1) > 0 if T else np.zeros(0, bool)
    starts = np.r_[is_l[:1], is_l[1:] & ~is_l[:-1]].astype(float) if T else np.zeros(0)
    st = _win_mean(starts, h) * (2 * h + 1)
    # その文字の長さ ÷ 文字区間の長さの中央値（指文字は短い文字が続く）
    rel = np.zeros(T)
    for a, b in letter_segments(np.where(is_l, 1, 0)):
        rel[a:b] = (b - a) / win
    X = np.stack([P[:, 0], P[:, 1], P[:, 2], letter, lw, sd, st, rel], 1).astype(np.float32) if T else np.zeros((0, 8), np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X)
    return X, names


def load_raw(video, cfg, groups, refresh=False):
    """骨格（左手・顔が要る条件ではそれも足す）"""
    raw = LM.load_left(video, cfg, refresh=refresh) if set(groups) & SF.LEFT_GROUPS else LM.load(video, cfg, refresh=refresh)
    if 'MO' in groups:
        raw = LM.load_face(video, cfg, raw, refresh=refresh)
    return raw


def video_feats(video, cfg, groups, seg_cond=None, refresh=False):
    raw = load_raw(video, cfg, groups, refresh)
    feats = SF.compute(raw, cfg, compute_groups([g for g in groups if g != 'P']), key=LM.video_key(video, cfg), refresh=refresh)
    if 'P' in groups:
        feats['P'] = p_features(video, cfg, seg_cond or seg_model_for_p(cfg))
    T = min([len(raw['lm'])] + [len(X) for X, _ in feats.values()])
    return {g: (X[:T], n) for g, (X, n) in feats.items()}, T


class FSFeaturizer(Featurizer):
    """Featurizer に P（3クラスの確信度）を足したもの"""

    def __init__(self, groups):
        super().__init__([g for g in groups if g != 'P'])
        self.use_p = 'P' in groups
        self.all_groups = list(groups)

    def raw(self, item):
        X, names = super().raw(item)
        if self.use_p:
            P, n = item['feats']['P']
            X, names = np.concatenate([X, P], 1), names + n
        return X, names

    def state(self):
        return {**super().state(), 'use_p': self.use_p, 'all_groups': self.all_groups}

    @classmethod
    def from_state(cls, s):
        f = cls(s['all_groups'])
        f.names, f.mean, f.std = s['names'], s['mean'], s['std']
        import pickle
        f.gmm = pickle.loads(s['gmm']) if s['gmm'] is not None else None
        return f


# ---------------------------------------------------------------- 学習データ
def sentence_annotation_path(cfg):
    p = cfg.get('sentence_annotation') or ''
    if p and Path(p).expanduser().is_file():
        return Path(p).expanduser()
    for base in config._bases():
        for name in ('Fingerspelling-word-division', 'fingerspelling-word-division'):
            c = base / name / 'skeleton' / 'annotation_output' / 'sentence_fs.json'
            if c.is_file():
                return c
    return None


def sentence_dirs(ap):
    """
    文章映像のフォルダ {呼び名: パス}（アノテーションの画面の ⚙設定。保存していなければ、画面と同じ既定
    ＝ Fingerspelling/Video/sign_scene_movie。呼び名はフォルダ名）
    """
    st = ap.parent / 'sentence_settings.json'
    if st.exists():
        try:
            dirs = json.loads(st.read_text(encoding='utf-8')).get('dirs') or []
            if dirs:
                return {d['name']: Path(d['path']).expanduser() for d in dirs}
        except (OSError, ValueError):
            pass
    for parent in list(ap.parents)[:6]:
        for c in (parent / 'Fingerspelling' / 'Video' / 'sign_scene_movie', parent / 'Video' / 'sign_scene_movie'):
            if c.is_dir():
                return {c.name: c}
    return {}


def in_eval_dirs(path, cfg):
    """
    検証用のフォルダの映像か。アノテーションでは同じ映像を別の場所（例 sign_scene_movie/手話指文字動画実験001）から
    開いていることがあるので、フォルダの名前（手話指文字動画実験001）が親にあれば検証用とみなす
    """
    p = Path(path).expanduser().resolve()
    ds = [Path(d).expanduser() for d in cfg.get('fs_eval_sentence_dirs') or []]
    names = {d.name for d in ds}
    return any(d.resolve() in p.parents for d in ds) or any(q.name in names for q in p.parents)


def eval_split(path, cfg):
    """
    検証用のフォルダ（fs_eval_sentence_dirs）の映像を 学習に回す／検証に残す に分ける。
    映像の名前から決まる数で fs_eval_train_ratio の割合だけ学習に回す（毎回同じ分け方になる）
    """
    h = int(hashlib.md5(Path(path).name.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return 'train' if h < float(cfg.get('fs_eval_train_ratio', 0.3)) else 'eval'


def all_sentence_items(cfg, include_auto=True):
    """文章のアノテーション → [{name, path, y, kind='sentence', auto, split（train / eval）}]（完了の映像だけ）"""
    out = []
    for it in _sentence_items(cfg, include_auto):
        it['split'] = eval_split(it['path'], cfg) if in_eval_dirs(it['path'], cfg) else 'train'
        out.append(it)
    return out


def sentence_items(cfg, include_auto=True):
    """学習に使う文章映像（検証用のフォルダの映像は、学習に回す分だけ）"""
    return [it for it in all_sentence_items(cfg, include_auto) if it['split'] == 'train']


def _sentence_items(cfg, include_auto=True):
    """文章のアノテーション → [{name, path, y, kind='sentence', auto}]（完了の映像だけ）"""
    ap = sentence_annotation_path(cfg)
    if ap is None:
        return []
    data = json.loads(ap.read_text(encoding='utf-8'))
    dirs = sentence_dirs(ap)
    out = []
    for vid, d in sorted(data.items()):
        if not d.get('done') or (d.get('auto') and not include_auto):
            continue
        name, _, rel = vid.partition('/')
        root = dirs.get(name)
        if root is None or not (root / rel).is_file():
            continue
        n = int(d.get('frames') or 0)
        y = np.zeros(n, np.int64)
        for a, b in d['intervals']:
            y[a:b + 1] = 1
        out.append({'name': vid, 'path': root / rel, 'y': y, 'kind': 'sentence', 'auto': d.get('auto', '')})
    return out


def word_items(cfg):
    """指文字の単語の動画（3クラスの正解）→ 最初の文字の始まり〜最後の文字の終わり＝指文字"""
    labels = load_labels(cfg['annotation_csv'])
    vids = LM.index_videos(cfg['video_dirs'])
    out = []
    for name, lab in sorted(labels.items()):
        path = LM.find_video(vids, name)
        segs = letter_segments(lab)
        if path is None or not segs:
            continue
        y = np.zeros(len(lab), np.int64)
        y[segs[0][0]:segs[-1][1]] = 1
        y[lab < 0] = -1
        out.append({'name': name, 'path': path, 'y': y, 'kind': 'word', 'labels3': lab})
    return out


def unlabeled_word_videos(cfg):
    """指文字の単語のフォルダ（video_dirs）にあるが、3クラスの正解が付いていない動画"""
    labels = load_labels(cfg['annotation_csv'])
    vids = LM.index_videos(cfg['video_dirs'])
    used = {str(LM.find_video(vids, n)) for n in labels}
    out, seen = [], set()
    for d in cfg['video_dirs']:
        root = Path(d).expanduser()
        if root.is_dir():
            for p in sorted(root.rglob('*')):
                if p.suffix.lower() in config.VIDEO_EXTS and not p.name.startswith('.') and str(p) not in used and str(p) not in seen:
                    seen.add(str(p))
                    out.append(p)
    return out


def extra_videos(cfg):
    """仮の正解で使う動画：単体指文字の学習の動画（fs_extra_dirs）＋ 正解の付いていない指文字の単語の動画"""
    out = []
    for d in cfg.get('fs_extra_dirs') or []:
        root = Path(d).expanduser()
        if root.is_dir():
            out += [(p, 'single') for p in sorted(root.rglob('*')) if p.suffix.lower() in config.VIDEO_EXTS and not p.name.startswith('.')]
    if cfg.get('fs_word_pseudo', True):
        out += [(p, 'word_pseudo') for p in unlabeled_word_videos(cfg)]
    labeled = {str(it['path']) for it in word_items(cfg)}         # アノテーションした動画は正解を使うので外す
    seen = {str(p) for p, _ in out}
    for d in cfg.get('fs_word_dirs') or []:                       # 正解の無い単語の動画（高速など）
        root = Path(d).expanduser()
        if root.is_dir():
            out += [(p, 'word_fast') for p in sorted(root.rglob('*')) if p.suffix.lower() in config.VIDEO_EXTS
                    and not p.name.startswith('.') and str(p) not in labeled and str(p) not in seen]
    return out


def extra_items(cfg, seg_cond, log=print):
    """
    正解の無い動画（単体指文字の学習の動画・正解の付いていない指文字の単語の動画）→
    3クラスのモデルで文字と出た最初から最後まで＝指文字、前後＝それ以外（仮の正解）
    """
    out = []
    for d in cfg.get('fs_extra_dirs') or []:
        if not Path(d).expanduser().is_dir():
            log(f'  ✗ fs_extra_dirs が見つかりません: {d}')
    vids = extra_videos(cfg)
    for i, (p, kind) in enumerate(vids):
        if (i + 1) % 100 == 0:
            log(f'  仮の正解 {i + 1}/{len(vids)}')
        try:
            r = seg_model.segment_video(p, seg_cond, cfg)
        except Exception as e:
            log(f'  ✗ {p.name}: {e}')
            continue
        if not r['segments']:
            continue
        y = np.zeros(r['frames'], np.int64)
        y[r['segments'][0][0]:r['segments'][-1][1]] = 1
        out.append({'name': str(p), 'path': p, 'y': y, 'kind': 'extra', 'source': kind})
    return out


def blank_left(item):
    """
    左手の特徴量を「左手が見えない」状態にした写し（学習で使う）。
    単体指文字の動画などは左手が映っていないことが多く、「左手が無い＝指文字」と覚えないように、
    文章映像の一部も左手が無い状態にして学習する
    """
    feats = {}
    for g, (X, n) in item['feats'].items():
        if g in SF.LEFT_GROUPS:
            X = np.full_like(X, np.nan)
            for j, name in enumerate(n):
                if name.endswith('_seen'):
                    X[:, j] = 0
        feats[g] = (X, n)
    return {**item, 'feats': feats}


def speed_augment(words, cfg, groups, seg_cond, log=print):
    """
    ゆっくり表した単語の動画だけを速くした写しを作る（フレームを間引く）。
      その動画の文字区間の長さの中央値 m を、単語の動画すべての m の分布と比べ、中央値より長い（ゆっくり）動画だけを使う。
      間引く割合 ＝ m ÷（すべての m の下から 1/4 の値）。速い動画の速さにそろえる（決め打ちの倍率は使わない）
    """
    meds = {}
    for it in words:
        segs = letter_segments(it.get('labels3', np.zeros(0)))
        if segs:
            meds[it['name']] = float(np.median([b - a for a, b in segs]))
    if len(meds) < 4:
        return []
    vals = np.array(list(meds.values()))
    q50, q25 = np.median(vals), np.quantile(vals, 0.25)
    out = []
    for it in words:
        m = meds.get(it['name'])
        if m is None or m <= q50 or q25 <= 0:
            continue
        f = m / q25
        T = len(it['y'])
        idx = np.unique(np.round(np.arange(0, T, f)).astype(int))
        idx = idx[idx < T]
        if len(idx) < 4:
            continue
        try:
            raw = load_raw(it['path'], cfg, groups)
            Tr = len(raw['lm'])
            idx = idx[idx < Tr]
            sub = {k: (np.asarray(v)[idx] if hasattr(v, '__len__') and not isinstance(v, (str, dict)) and len(v) == Tr else v)
                   for k, v in raw.items()}
            key = f'{LM.video_key(it["path"], cfg)}-x{f:.3f}'
            feats = SF.compute(sub, cfg, compute_groups([g for g in groups if g != 'P']), key=key)
            if 'P' in groups:
                P, n = it['feats']['P']
                feats['P'] = (P[idx[idx < len(P)]], n)
            L = min(len(X) for X, _ in feats.values())
            y = it['y'][idx][:L]
            out.append({'name': f'{it["name"]}@x{f:.2f}', 'path': it['path'], 'kind': 'word_aug', 'y': y,
                        'labels': np.where(y == 1, 1, 0), 'feats': {g: (X[:L], n) for g, (X, n) in feats.items()}})
        except Exception as e:
            log(f'  ✗ 速くした写し {it["name"]}: {e}')
    log(f'  ゆっくりな単語 {len(out)} 本を速くした写しを足しました（文字の長さの中央値 {q50:.0f} → {q25:.0f} フレームにそろえる）')
    return out


def attach_feats(items, cfg, groups, seg_cond, log=print):
    keep = []
    for i, it in enumerate(items):
        try:
            feats, T = video_feats(it['path'], cfg, groups, seg_cond)
        except Exception as e:
            log(f'  ✗ {it["name"]}: {type(e).__name__}: {e}')
            continue
        T = min(T, len(it['y']))
        it['feats'] = {g: (X[:T], n) for g, (X, n) in feats.items()}
        it['y'] = it['y'][:T]
        # 位置のガウス分布（B5）は指文字のフレームの手首の位置で作る（Featurizer は labels が 1・2 のフレームを使う）
        it['labels'] = np.where(it['y'] == 1, 1, 0)
        keep.append(it)
        if (i + 1) % 50 == 0:
            log(f'  特徴量 {i + 1}/{len(items)}')
    return keep


# ---------------------------------------------------------------- 2状態の HMM
def hmm_params(items):
    """状態の移りやすさ（学習した文章映像の正解から）と、学習データでの指文字の割合"""
    src = [it for it in items if it['kind'] == 'sentence'] or items
    stay = np.zeros(2)
    total = np.zeros(2)
    for it in src:
        y = it['y'][it['y'] >= 0]
        if len(y) < 2:
            continue
        for k in (0, 1):
            m = y[:-1] == k
            total[k] += m.sum()
            stay[k] += (m & (y[1:] == k)).sum()
    p_stay = np.where(total > 0, (stay + 1) / (total + 2), 0.99)
    y = np.concatenate([it['y'][it['y'] >= 0] for it in items])
    prior = np.bincount(y, minlength=2) / max(1, len(y))
    return {'stay': p_stay.tolist(), 'prior': np.maximum(prior, EPS).tolist()}


def decode(prob, params):
    """フレームごとの確率 (T,2) → 指文字の状態か (T,) bool（ビタビ）"""
    T = len(prob)
    if T == 0:
        return np.zeros(0, bool)
    s = np.asarray(params['stay'])
    logA = np.log(np.array([[s[0], 1 - s[0]], [1 - s[1], s[1]]]) + EPS)
    logB = np.log(np.asarray(prob) + EPS) - np.log(np.asarray(params['prior']))
    d = np.log(np.asarray(params['prior'])) + logB[0]
    back = np.zeros((T, 2), int)
    for t in range(1, T):
        sc = d[:, None] + logA
        back[t] = sc.argmax(0)
        d = sc.max(0) + logB[t]
    st = np.zeros(T, int)
    st[-1] = int(d.argmax())
    for t in range(T - 1, 0, -1):
        st[t - 1] = back[t, st[t]]
    return st == 1


# ---------------------------------------------------------------- 保存・読み込み・使う
def save(cond, net, feat, params, cfg, seg_cond, info, train_videos=()):
    """モデルと、学習に使った文章映像の一覧（<条件>.json。実験記録アプリが検証から外すのに使う）"""
    p = fs_model_path(cond)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.with_suffix('.json').write_text(json.dumps({'condition': cond, 'train_videos': [str(Path(v).resolve()) for v in train_videos],
                                                  'info': info}, ensure_ascii=False, indent=1), encoding='utf-8')
    torch.save({'condition': cond, 'in_dim': len(feat.names), 'state_dict': net.state_dict(), 'featurizer': feat.state(),
                'hmm': params, 'seg_cond': seg_cond, 'cfg': {k: cfg.get(k) for k in seg_model.CUE_KEYS}, 'info': info}, p)
    return p


_loaded = {}


def load(cond):
    p = fs_model_path(cond)
    key = (str(p), p.stat().st_mtime)
    if key not in _loaded:
        d = torch.load(p, map_location='cpu', weights_only=False)
        net = FrameTransformer(d['in_dim'], n_classes=2)
        net.load_state_dict(d['state_dict'])
        net.eval()
        d['net'], d['feat'] = net, FSFeaturizer.from_state(d['featurizer'])
        _loaded[key] = d
    return _loaded[key]


def detect(video, cond=None, cfg=None):
    """動画 → (指文字の確率 (T,), 指文字の状態か (T,) bool, モデルの情報)"""
    cfg = dict(cfg or config.load())
    cond = cond or default_fs()
    if cond is None:
        raise RuntimeError('指文字／それ以外のモデルがありません（python train_fs.py で学習してください）')
    pack = load(cond)
    for k, v in pack['cfg'].items():                  # 学習したときの設定（単体認識のモデル・窓など）
        if k in ('flip', 'char_window') or config.exists(v):
            cfg[k] = v
    feats, T = video_feats(video, cfg, pack['feat'].all_groups, pack['seg_cond'])
    X = pack['feat'].transform({'feats': feats})
    prob = predict(pack['net'], X)
    return prob[:, 1], decode(prob, pack['hmm']), {'fs_model': cond, 'seg_cond': pack['seg_cond']}
