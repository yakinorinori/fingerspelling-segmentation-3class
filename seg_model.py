# -*- coding: utf-8 -*-
"""学習したモデルの保存・読み込みと、動画1本の分割（segment.py と評価ツールが使う）"""
from pathlib import Path

import numpy as np
import torch

import config
import landmarks as LM
import seg_decode as D
import seg_features as SF
from seg_data import FrameTransformer, Featurizer, compute_groups, predict

# 特徴量の計算に使う設定（モデルと一緒に保存し、分割のときも同じものを使う）
CUE_KEYS = ['handshape_dir', 'handshape_model', 'handshape_scaler', 'motion_repo', 'motion_transformer', 'motion_cnn',
            'character_repo', 'char_static', 'char_dynamic', 'char_unified', 'char_window', 'flip']


def model_path(cond):
    return config.MODEL_DIR / f'{cond}.pt'


def save(cond, net, feat, dur, cfg, info):
    p = model_path(cond)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'condition': cond, 'in_dim': len(feat.names), 'state_dict': net.state_dict(), 'featurizer': feat.state(),
                'durations': dur, 'cfg': {k: cfg.get(k) for k in CUE_KEYS}, 'info': info}, p)
    return p


_loaded = {}


def load(cond_or_path):
    p = Path(cond_or_path) if str(cond_or_path).endswith('.pt') else model_path(cond_or_path)
    key = (str(p.resolve()), p.stat().st_mtime)
    if key not in _loaded:
        d = torch.load(p, map_location='cpu', weights_only=False)
        net = FrameTransformer(d['in_dim'])
        net.load_state_dict(d['state_dict'])
        net.eval()
        d['net'], d['feat'] = net, Featurizer.from_state(d['featurizer'])
        _loaded[key] = d
    return _loaded[key]


def available():
    """学習済みの条件（models/*.pt）"""
    return sorted(p.stem for p in config.MODEL_DIR.glob('*.pt')) if config.MODEL_DIR.is_dir() else []


def all_conditions(cfg=None):
    """評価で並べる条件：学習済みの条件 ＋ 比べるための既存手法（legacy.py。モデルが見つかったものだけ）"""
    import legacy
    return available() + legacy.available(cfg or config.load())


def title_of(cond):
    import legacy
    from conditions import CONDITIONS
    if cond in legacy.LEGACY:
        return legacy.LEGACY[cond]['title']
    if cond in CONDITIONS:
        return CONDITIONS[cond]['title']
    try:
        return load(cond)['info'].get('title', cond)
    except Exception:
        return cond


def segment_video(video, cond, cfg=None):
    """
    動画1本 → {'frames', 'fps', 'probs' (T,3), 'labels'（一番大きいクラス）, 'segments'（文字区間）, 'scale'（速さ）}
    """
    pack = load(cond)
    cfg = dict(cfg or config.load())
    for k, v in pack['cfg'].items():                  # 学習したときのモデル・窓を使う（見つからなければ今の設定）
        if k in ('flip', 'char_window') or config.exists(v):
            cfg[k] = v
    raw = LM.load(Path(video), cfg)
    f = SF.compute(raw, cfg, compute_groups(pack['feat'].groups), key=LM.video_key(Path(video), cfg))
    X = pack['feat'].transform({'feats': f})
    probs = predict(pack['net'], X) if len(X) else np.zeros((0, 3), np.float32)
    segs, scale = D.decode(probs, pack['durations'])
    return {'frames': int(len(X)), 'fps': float(raw['fps']), 'probs': probs, 'labels': probs.argmax(1).tolist(),
            'segments': segs, 'scale': scale}
