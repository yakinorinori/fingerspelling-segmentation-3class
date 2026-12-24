# -*- coding: utf-8 -*-
"""
設定：動画・ラベル・モデルの場所

既定では、このリポジトリの1つ上・2つ上（とその下の Fingerspelling-repos/・Fingerspelling/）から探す。
  学習の動画   : Video/単語分割/指文字単語学習
  ラベル       : Fingerspelling-word-division/skeleton/annotation_output/training_data.csv
                 （アノテーションツールの出力。フレームごとに 0 遷移 / 1 静止 / 2 動作）
  評価の動画   : 評価ツールの ⚙設定 で選ぶ（eval_dirs）
  手型7クラスSVM     : fingerspelling-handshape/手型モデル/skeleton_models/
  動き5クラス        : fingerspelling-motion/results/models/transformer*.pt・cnn*.pt
  単体認識の3モデル  : fingerspelling-character/results/models/
                       svm_*.joblib（静止状態）・dynamic_*.pt（動作指文字）・unified_*.pt（統一）
見つからないとき・違うものを使うときは config.json（config.example.json をコピー）に書く。
「../」「./」で始まる場所はこのリポジトリから見た場所。
"""
import glob
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / 'cache'
RESULT_DIR = HERE / 'results'
MODEL_DIR = HERE / 'models'
VIDEO_EXTS = {'.mp4', '.mov', '.avi', '.m4v', '.mkv'}


def _bases():
    out = []
    for parent in (HERE.parent, HERE.parent.parent):
        for b in (parent, parent / 'Fingerspelling-repos', parent / 'Fingerspelling'):
            if b not in out:
                out.append(b)
    return out


def _find(rels, is_dir=True):
    for b in _bases():
        for r in rels:
            p = b / r
            if p.is_dir() if is_dir else p.is_file():
                return p
    return None


def _first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(str(p)))
        if hits:
            return hits[0]
    return ''


def defaults():
    hs = _find(['fingerspelling-handshape/手型モデル', '手型モデル'])
    mo = _find(['fingerspelling-motion'])
    ch = _find(['fingerspelling-character'])
    mm = (mo / 'results' / 'models') if mo else None
    cm = (ch / 'results' / 'models') if ch else None
    return {
        # 1番目が指文字単語学習（アノテーションの画面のフォルダの順と同じにする）。高速は速く表した単語
        'video_dirs': [str(_find(['Video/単語分割/指文字単語学習']) or HERE.parent / 'Video' / '単語分割' / '指文字単語学習')]
                      + [str(p) for p in (_find([r]) for r in ('Video/単語分割/高速',)) if p],
        'annotation_csv': str(_find(['Fingerspelling-word-division/skeleton/annotation_output/training_data.csv',
                                     'fingerspelling-word-division/skeleton/annotation_output/training_data.csv'], is_dir=False) or ''),
        'eval_dirs': [],
        # 文章の 指文字／それ以外 のモデル（train_fs.py）に足す、単体指文字の学習の動画（正解なし。3クラスのモデルで仮の正解を作る）
        # 正解（3クラス）の付いていない指文字の単語の動画のフォルダ（同じく仮の正解で使う。高速＝速く表した単語）
        'fs_word_dirs': [str(p) for p in (_find([r]) for r in ('Video/単語分割/高速',)) if p],
        # 検証に使う文章映像のフォルダ（アノテーションした映像のうち fs_eval_train_ratio の割合だけ学習に回し、残りで検証する）
        'fs_eval_sentence_dirs': [str(_find([r]) or r) for r in ('Video/単語分割/手話指文字動画実験001',)],   # 見つからなくてもフォルダ名で分ける
        'fs_eval_train_ratio': 0.3,
        'fs_extra_dirs': [str(p) for p in (_find([r]) for r in ('Video/transformer訓練/静止指文字', 'Video/transformer訓練/動作指文字',
                                                                 'Video/transformer訓練/ub-moji_trimmed', 'Video/ub-moji_trimmed')) if p],
        'handshape_dir': str(hs or ''),
        'handshape_model': str(hs / 'skeleton_models' / 'best_skeleton_7class_svm_model.pkl') if hs else '',
        'handshape_scaler': str(hs / 'skeleton_models' / 'skeleton_svm_scaler.pkl') if hs else '',
        'motion_repo': str(mo or ''),
        'motion_transformer': _first([mm / 'transformer*.pt']) if mm else '',
        'motion_cnn': _first([mm / 'cnn*.pt']) if mm else '',
        'character_repo': str(ch or ''),
        'char_static': _first([cm / 'svm_H3+O.joblib', cm / 'svm_*.joblib']) if cm else '',
        'char_dynamic': _first([cm / 'dynamic_transformer_*.pt', cm / 'dynamic_*.pt']) if cm else '',
        'char_unified': _first([cm / 'unified_transformer_*.pt', cm / 'unified_*.pt']) if cm else '',
        'flip': False,
        # 実験記録アプリ（fingerspelling-experiment-tracker）のデータ。📊集計の「表に反映」で書き込む
        'password_hash': '',          # python app.py --password で決める（外から使うとき）
        'tracker_db': str(_find(['fingerspelling-experiment-tracker/data/experiments.db', 'experiment_tracker/data/experiments.db'], is_dir=False) or ''),
        'hand_task': '',
        'pose_task': '',
    }


def load(path=None):
    cfg = defaults()
    p = Path(path) if path else HERE / 'config.json'
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding='utf-8')))
    for k, v in cfg.items():
        if isinstance(v, str) and v.startswith('.'):
            cfg[k] = str((HERE / v).resolve())
        elif isinstance(v, list):
            cfg[k] = [str((HERE / x).resolve()) if isinstance(x, str) and x.startswith('.') else x for x in v]
    return cfg


def save(cfg_updates):
    """config.json に書き足す（評価ツールの ⚙設定 から）"""
    p = HERE / 'config.json'
    cur = json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    cur.update(cfg_updates)
    p.write_text(json.dumps(cur, ensure_ascii=False, indent=1), encoding='utf-8')


def exists(p):
    return bool(p) and Path(p).expanduser().exists()


def show(cfg):
    def mark(p):
        return '✓' if exists(p) else '✗ 見つかりません'
    rows = [('学習の動画', cfg['video_dirs'][0] if cfg['video_dirs'] else ''), ('ラベル', cfg['annotation_csv']),
            ('手型7クラスSVM', cfg['handshape_model']), ('動き Transformer', cfg['motion_transformer']),
            ('動き 1D-CNN', cfg['motion_cnn']), ('静止状態SVM', cfg['char_static']),
            ('動作指文字', cfg['char_dynamic']), ('統一モデル', cfg['char_unified'])]
    return '\n'.join(f'  {k:14s}: {v or "-"} {mark(v)}' for k, v in rows)
