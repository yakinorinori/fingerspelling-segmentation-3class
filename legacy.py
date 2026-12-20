# -*- coding: utf-8 -*-
"""
比べるための既存手法（Fingerspelling-word-division のコードとモデルをそのまま使う）

  old_3class  3クラス：eval_transformer.py と best_model.pth
              1フレームごとの特徴量（手が無いフレームは0）→ 5フレームずつ TimeSeriesTransformer で
              0 静止 / 1 動作 / 2 遷移（5フレーム同じラベル）。遷移以外が続く区間を1文字とする
  old_2class  2クラス：Transformer_Between_main.py の TransformerGestureRecognizer
              1フレームごとの遷移らしさのスコア → 0.46 未満の区間を文字とし、前後を2フレームずつ削り、
              10フレーム以上残った区間を1文字とする（元のコードの決め打ちの数字のまま）
（実験記録アプリ fingerspelling-experiment-tracker の単語分割と同じ計算）

config.json:
  word_division_repo  Fingerspelling-word-division のフォルダ
  old3_model          3クラスのモデル（best_model.pth）
  old2_model          2クラスのモデル（hand_sign_boundary_classifier.pth）
  old2_svm            2クラスが使う hand.pickle（元のコードは「作業フォルダの1つ上」から読む）
"""
import contextlib
import io
import os
import re
import shutil
from pathlib import Path

from config import CACHE_DIR, exists
from landmarks import isolated_import

W2_THRESHOLD = 0.46
W2_MIN_LEN = 10
W2_TRIM = 2
W3_WINDOW = 5

LEGACY = {
    'old_3class': {'title': '既存 3クラス（eval_transformer.py）', 'model_key': 'old3_model'},
    'old_2class': {'title': '既存 2クラス（Transformer_Between）', 'model_key': 'old2_model'},
}
# 評価ツールに並べる既存手法。old_2class は、学習のプログラム（TransformerModel_Between.py）が保存したモデルと
# 認識のプログラム（Transformer_Between_main.py）のモデルの形・特徴量が合わず動かないので、比較から外す
COMPARE = ['old_3class']
_cache = {}


def hand_pickle_candidates(wd):
    """hand.pickle を探す場所（Transformer_Between_main.py は「作業フォルダの1つ上」から読むので、その周り）"""
    wd = Path(wd).expanduser()
    out = []
    for base in (wd.parent, wd.parent.parent, wd.parent.parent / 'Fingerspelling', wd):
        out.append(base / 'hand.pickle')
    for base in (wd.parent, wd.parent.parent / 'Fingerspelling-repos'):
        out += [base / 'fingerspelling-svm' / 'SVM学習' / 'hand.pickle', base / 'fingerspelling-svm' / 'hand.pickle']
    seen, uniq = set(), []
    for p in out:
        k = str(p.resolve()) if p.parent.exists() else str(p)
        if k not in seen:
            seen.add(k)
            uniq.append(p)
    return uniq


def find_hand_pickle(configured, wd):
    """config.json に書いた場所にあればそれ、無ければ周りを探す（見つからなければ書いた場所のまま返す）"""
    if configured and Path(configured).expanduser().is_file():
        return str(configured)
    for p in hand_pickle_candidates(wd):
        if p.is_file():
            return str(p)
    return str(configured or hand_pickle_candidates(wd)[0])


def legacy_defaults(cfg):
    """場所が書かれていなければ、ほかのリポジトリと同じ並びから探す"""
    from config import _find
    wd = cfg.get('word_division_repo') or str(_find(['Fingerspelling-word-division', 'fingerspelling-word-division']) or '')
    out = {'word_division_repo': wd}
    if wd:
        out['old3_model'] = cfg.get('old3_model') or str(Path(wd) / 'best_model.pth')
        out['old2_model'] = cfg.get('old2_model') or str(Path(wd) / 'hand_sign_boundary_classifier.pth')
        out['old2_svm'] = find_hand_pickle(cfg.get('old2_svm'), Path(wd))
    return out


def available(cfg):
    c = {**cfg, **legacy_defaults(cfg)}
    return [k for k in COMPARE if exists(c.get('word_division_repo')) and exists(c.get(LEGACY[k]['model_key']))]


def model_file(cond, cfg):
    c = {**cfg, **legacy_defaults(cfg)}
    return Path(c[LEGACY[cond]['model_key']]).expanduser()


def runs(mask):
    segs, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start, i])
            start = None
    return segs


class chdir:
    def __init__(self, path):
        self.path, self.old = str(path), None

    def __enter__(self):
        self.old = os.getcwd()
        os.chdir(self.path)

    def __exit__(self, *a):
        os.chdir(self.old)


def _w3_config(repo, state):
    D = int(state['decoder.weight'].shape[1])
    conf = {'feature_size': D, 'num_classes': int(state['decoder.weight'].shape[0]), 'nhead': None, 'window': W3_WINDOW}
    try:
        src = (Path(repo) / 'eval_transformer.py').read_text(encoding='utf-8')
        main = src[src.find('def main'):]
        for k, pat in [('nhead', r'nhead\s*=\s*(\d+)'), ('window', r'\bwindow\s*=\s*(\d+)')]:
            m = re.search(pat, main)
            if m:
                conf[k] = int(m.group(1))
    except OSError:
        pass
    if not conf['nhead'] or D % conf['nhead']:
        conf['nhead'] = max(h for h in range(1, 10) if D % h == 0)
    return conf


def segment_old3(path, cfg):
    import cv2
    import mediapipe as mp
    import torch
    repo, model_path = Path(cfg['word_division_repo']).expanduser(), model_file('old_3class', cfg)
    mods = isolated_import(repo, ['TransformerModel', 'eval_transformer'])
    E, T = mods['eval_transformer'], mods['TransformerModel']
    key = ('old3', str(model_path), model_path.stat().st_mtime)
    if key not in _cache:
        state = torch.load(model_path, map_location='cpu')
        conf = _w3_config(repo, state)
        model = T.TimeSeriesTransformer(feature_size=conf['feature_size'], num_classes=conf['num_classes'],
                                        seq_length=conf['window'], nhead=conf['nhead'])
        model.load_state_dict(state)
        model.eval()
        _cache[key] = (model, conf)
    model, conf = _cache[key]
    D, window = conf['feature_size'], conf['window']
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    feats, prev = [], None
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=1,
                                  min_detection_confidence=0.8, min_tracking_confidence=0.8) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            res = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.multi_hand_landmarks:
                hl = res.multi_hand_landmarks[0]
                f = list(E.extract_hand_features(hl, prev))
                if len(f) != D:
                    raise RuntimeError(f'既存3クラスのモデルは {D} 次元ですが、eval_transformer.py の特徴量は {len(f)} 次元です')
                feats.append(f)
                prev = hl
            else:
                feats.append([0] * D)
    cap.release()
    n = len(feats)
    labels, gap = [], []
    with torch.no_grad():
        for i in range(0, n - window + 1, window):
            p = torch.softmax(model(torch.tensor(feats[i:i + window], dtype=torch.float).unsqueeze(0)), dim=1).numpy()[0]
            labels += [int(p.argmax())] * window
            gap += [float(p[2])] * window
    if labels and len(labels) < n:
        labels += [labels[-1]] * (n - len(labels))
        gap += [gap[-1]] * (n - len(gap))
    if not labels:
        labels, gap = [2] * n, [1.0] * n
    return {'frames': n, 'fps': float(fps), 'segments': runs([l != 2 for l in labels]), 'gap': gap, 'labels': labels}


def _work_dir(svm):
    """Transformer_Between_main.py は「作業フォルダの1つ上の hand.pickle」を読むので、cache/old2_work/hand.pickle に置く"""
    base = CACHE_DIR / 'old2_work'
    run = base / 'run'
    run.mkdir(parents=True, exist_ok=True)
    link = base / 'hand.pickle'
    try:
        ok = link.exists() and link.resolve() == svm.resolve()
    except OSError:
        ok = False
    if not ok:
        if link.exists() or link.is_symlink():
            link.unlink()
        try:
            link.symlink_to(svm.resolve())
        except OSError:
            shutil.copy2(svm, link)
    return run


def segment_old2(path, cfg):
    import cv2
    repo, model_path = Path(cfg['word_division_repo']).expanduser(), model_file('old_2class', cfg)
    svm = Path(cfg['old2_svm']).expanduser()
    if not svm.is_file():
        places = '、'.join(str(p) for p in hand_pickle_candidates(cfg['word_division_repo']))
        raise RuntimeError(f'既存2クラスに使う hand.pickle が見つかりません（探した場所: {places}）。'
                           'ターミナルで find ~/Desktop/研究室 -name hand.pickle を実行して場所を確かめ、'
                           'config.json の old2_svm に書いてください')
    with chdir(_work_dir(svm)):
        B = isolated_import(repo, ['Transformer_Between_main'])['Transformer_Between_main']
        key = ('old2', str(model_path), model_path.stat().st_mtime)
        if key not in _cache:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rec = B.TransformerGestureRecognizer(model_path=str(model_path))
            if 'エラー' in buf.getvalue():
                raise RuntimeError(f'既存2クラスのモデルを読み込めません（{model_path.name}）: '
                                   + buf.getvalue().strip().splitlines()[-1][:200])
            _cache[key] = rec
        rec = _cache[key]
        rec.feature_buffer, rec.prev_landmarks = [], None
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        scores = []
        with contextlib.redirect_stdout(io.StringIO()):
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                prob, _ = rec.recognize_gesture(frame)
                scores.append(float(prob) if prob is not None else 0.0)
        cap.release()
    segs = []
    for a, b in runs([s < W2_THRESHOLD for s in scores]):
        a2, b2 = a + W2_TRIM, b - W2_TRIM
        if b2 > a2 and b2 - a2 >= W2_MIN_LEN:
            segs.append([a2, b2])
    return {'frames': len(scores), 'fps': float(fps), 'segments': segs, 'gap': scores}


def segment_video(path, cond, cfg):
    """→ {'frames', 'fps', 'segments', 'gap'（遷移らしさ。タイムラインの線）}"""
    c = {**cfg, **legacy_defaults(cfg)}
    return (segment_old3 if cond == 'old_3class' else segment_old2)(path, c)
