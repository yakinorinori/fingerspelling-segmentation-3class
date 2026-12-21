# -*- coding: utf-8 -*-
"""
切った1本ずつ（文字区間）を、単体指文字の3モデルで認識し、正解の単語と自動で比べる

認識（fingerspelling-character の recognize_video.py と同じ方法で、動画全体ではなく区間ごとに）
  static   静止状態SVM：手が見えているフレームのうち中央の半分の確率の平均
  dynamic  動作指文字：区間（最初〜最後に手が見えたフレーム。長ければ学習と同じ長さに間引く）を1つの系列として
  unified  統一モデル：同上（静止状態SVMの確率も入力）
骨格は seg_features と同じ（cache/landmarks/ の右手）

自動の判定（正解の単語は1つ。同じ単語を何回も繰り返す動画もあるので、繰り返しは正解とする）
  切り方  切った本数が単語の文字数の整数倍（1倍以上）なら ○
  認識    認識した文字の並びが「単語を k 回繰り返したもの」と同じなら ○（k は本数から決める）
          文字の正解率 = 1 − 編集距離 ÷ 正解の並びの長さ（正解の並び = 単語 × k、k = 本数 ÷ 文字数 を四捨五入（1以上））
"""
import re
import unicodedata
from pathlib import Path

import numpy as np

import seg_features as SF

MODELS = {'static': ('char_static', '静止状態SVM'), 'dynamic': ('char_dynamic', '動作指文字'),
          'unified': ('char_unified', '統一モデル')}
# 比べる認識方法（画面・集計に出すもの）
#   unified   統一モデル：1つのモデルで静止・動作の指文字を認識
#   existing  既存（静止状態SVM＋動作指文字）：区間ごとに2つのモデルの結果を出し、
#             正解の単語（の繰り返し）を、区間ごとにどちらかの結果を選んで作れれば ○（その単語を採用）、
#             作れなければ両方の結果をそのまま出す
COMPARE = {'unified': '統一モデル', 'existing': '既存（静止SVM＋動作指文字）'}


def available(cfg):
    return all(SF.exists(cfg.get(k)) for k, _ in MODELS.values()) and SF.exists(cfg.get('character_repo'))


def _center(valid, ratio=0.5):
    idx = np.flatnonzero(valid)
    n = len(idx)
    cut = int(round(n * (1 - ratio) / 2))
    return idx[cut:n - cut] if n - 2 * cut > 0 else idx


def _top(p, classes, k=3):
    order = np.argsort(-p)[:k]
    return [[classes[i], round(float(p[i]), 3)] for i in order]


def recognize_segments(raw, cfg, segs):
    """
    → {'static': [[文字, 確率], ...], 'dynamic': [...], 'unified': [...], 'top3': {...}}（区間ごと。手が無い区間は '？'）
    """
    import torch
    mods = SF._char_mods(cfg)
    with SF._modules_visible(mods):
        F = mods['features']
        packs = {m: SF._char_pack(cfg, k) for m, (k, _) in MODELS.items()}
        need = set()
        for p in packs.values():
            need |= set(F.parse_set(p['features'])) - {'S'}
            if p['type'] == 'seq' and 'svm' in p:
                need |= set(F.parse_set(p['svm']['features']))
        out = {m: [] for m in MODELS}
        top3 = {m: [] for m in MODELS}
        w, h = raw['width'], raw['height']
        for a, b in segs:
            lm, world = raw['lm'][a:b], raw['world'][a:b]
            valid = SF.valid_of(lm)
            if not valid.any():
                for m in MODELS:
                    out[m].append(['？', 0.0])
                    top3[m].append([])
                continue
            blocks = F.compute_blocks(lm, world, w, h, need=tuple(need))
            for m, pack in packs.items():
                classes = pack['classes']
                if pack['type'] == 'svm':
                    probs = SF._svm_probs(F, pack, blocks, valid)
                    p = np.nanmean(probs[_center(valid)], 0)
                else:
                    extra = None
                    if 'svm' in pack:
                        extra = {'S': np.nan_to_num(SF._svm_probs(F, {'type': 'svm', **pack['svm']}, blocks, valid))}
                    seq = F.build(pack['features'], blocks, extra)
                    seq, _ = F.fit_length(seq, valid, pack.get('max_len', 0))
                    x = torch.from_numpy(np.nan_to_num((seq - pack['mean']) / pack['std']).astype(np.float32)[None])
                    with torch.no_grad():
                        p = torch.softmax(pack['net'](x, torch.ones(1, len(seq), dtype=torch.bool)), 1)[0].numpy()
                k = int(np.argmax(p))
                out[m].append([classes[k], round(float(p[k]), 3)])
                top3[m].append(_top(p, classes))
    out['top3'] = top3
    return out


# ---------------------------------------------------------------- 正解の単語
KANA = re.compile(r'[ぁ-ゖァ-ヺー]+')


# 小さい文字は普通の文字として扱う（指文字では同じ形のため）。例：りょこう → りよこう
# カタカナはひらがなと同じに扱う（ア→あ。半角カタカナも）。ー はそのまま
KATA = {c: c - 0x60 for c in range(0x30A1, 0x30F7)}
SMALL = str.maketrans('ぁぃぅぇぉっゃゅょゎゕゖァィゥェォッャュョヮヵヶ', 'あいうえおつやゆよわかけアイウエオツヤユヨワカケ')


def norm_word(w):
    return unicodedata.normalize('NFKC', str(w or '')).translate(KATA).replace(' ', '').replace('　', '').translate(SMALL)


def candidate_word(video_id):
    """
    動画名（とフォルダ名）から正解の単語の候補を作る。
    例：が/が_1 → が、あいう_03.mp4 → あいう、フォルダ「さくら」の中の 01.mp4 → さくら
    """
    p = Path(unicodedata.normalize('NFC', video_id))
    for name in (p.stem, p.parent.name):
        head = re.split(r'[_\-\s0-9０-９()（）]', name)[0]
        m = KANA.fullmatch(head) or KANA.match(name)
        if m:
            return m.group(0)
    return ''


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)]


def judge_cut(n_clips, word):
    """切り方の自動判定：本数が文字数の整数倍（1倍以上）なら ○。→ (○か, 繰り返しの回数)"""
    L = len(norm_word(word))
    if not L:
        return None, None
    return bool(n_clips > 0 and n_clips % L == 0), (n_clips // L if n_clips % L == 0 else round(n_clips / L, 1))


def _find_word(cands, word):
    """
    区間ごとの候補の文字（cands[i] = その区間で選べる文字の集まり）の中で、正解の単語が続けて並ぶ場所を探す。
    見つかれば最初の位置、無ければ None
    """
    L = len(word)
    for i in range(len(cands) - L + 1):
        if all(word[j] in cands[i + j] for j in range(L)):
            return i
    return None


def judge_recognition(letters, word):
    """
    認識の自動判定
      ok       単語 ○ ：認識した並びの中に正解の単語が1つでもあれば正解
      all_ok   全文字 ○：検出した文字が全て正しい（並び＝単語を k 回繰り返したもの）
      char_acc 文字の正解率：1 − 編集距離 ÷ 正解の並びの長さ
      found    単語があった位置（何本目から）
    """
    word = norm_word(word)
    s = norm_word(''.join(letters))
    if not word:
        return None
    k = max(1, int(round(len(s) / len(word)))) if s else 1
    target = word * k
    acc = max(0.0, 1 - edit_distance(s, target) / len(target))
    found = _find_word([{c} for c in s], word)
    return {'ok': found is not None, 'all_ok': s == target, 'found': found,
            'char_acc': round(acc, 3), 'target': target, 'recognized': s}


def judge_existing(static_letters, dynamic_letters, word):
    """
    既存（静止状態SVM＋動作指文字）の判定。区間ごとに2つのモデルのどちらかの文字を選べるとして
      ok       単語 ○ ：正解の単語を作れる場所が1つでもあれば正解（その単語を採用）
      all_ok   全文字 ○：検出した全ての区間で、どちらかが正解の並び（単語 × k）の文字
      char_acc 文字の正解率：区間ごとにどちらかが正解の文字なら当たりとして数える
    """
    word = norm_word(word)
    if not word:
        return None
    static_letters = [norm_word(c) for c in static_letters]
    dynamic_letters = [norm_word(c) for c in dynamic_letters]
    n = len(static_letters)
    k = max(1, int(round(n / len(word)))) if n else 1
    target = word * k
    # 正解の並びに合う方を選んだ並び（どちらも合わなければ静止状態SVMの文字）
    chosen = ''.join(d if (s != t and d == t) else s for s, d, t in zip(static_letters, dynamic_letters, target))
    chosen += ''.join(static_letters[len(target):])
    all_ok = n == len(target) and all(s == t or d == t for s, d, t in zip(static_letters, dynamic_letters, target))
    acc = max(0.0, 1 - edit_distance(chosen, target) / len(target))
    found = _find_word([{s, d} for s, d in zip(static_letters, dynamic_letters)], word)
    pick = None
    if found is not None:
        pick = ['static' if static_letters[found + j] == word[j] else 'dynamic' for j in range(len(word))]
    return {'ok': found is not None, 'all_ok': all_ok, 'found': found, 'pick': pick,
            'char_acc': round(acc, 3), 'target': target, 'recognized': chosen,
            'static': ''.join(static_letters), 'dynamic': ''.join(dynamic_letters)}


def auto_judge(seg_result, word):
    """1本 × 1条件の自動判定（正解の単語が無ければ None）"""
    raw_word = unicodedata.normalize('NFC', str(word or '')).strip()
    word = norm_word(word)
    if not word:
        return None
    n = len(seg_result.get('segments', []))
    ok, reps = judge_cut(n, word)
    out = {'word': word, 'word_raw': raw_word, 'clips': n, 'cut_ok': ok, 'repeats': reps, 'models': {}}
    rec = seg_result.get('recognized') or {}
    if 'unified' in rec:
        out['models']['unified'] = judge_recognition([x[0] for x in rec['unified']], word)
    if 'static' in rec and 'dynamic' in rec:
        out['models']['existing'] = judge_existing([x[0] for x in rec['static']], [x[0] for x in rec['dynamic']], word)
    return out
