# -*- coding: utf-8 -*-
"""
3クラスの確率 → 文字区間（遷移区間で切る）。閾値や最短の長さを決め打ちしない

考え方（隠れセミマルコフモデルのビタビ復号）
  ・動画は「（最初の遷移）→ 文字 → 遷移 → 文字 → … → 文字 →（最後の遷移）」の並び
  ・各フレームの「文字らしさ」= 静止＋動作の確率、「遷移らしさ」= 遷移の確率（学習データでの割合で割る）
  ・区間の長さの分布は学習データから求める。その際、長さをその動画の「文字区間の長さの中央値」で割った
    相対的な長さで表す（速く表現する人も、ゆっくりの人も同じ分布になる）
  ・分割するときは、その動画の速さ（文字区間の長さの中央値）を「一番大きいクラスで分けた結果」から見積もり、
    復号 → 速さを求め直す → 復号 … を変わらなくなるまで繰り返して決める（学習データの速さの範囲に収める）
  ・最初の遷移・最後の遷移（手を上げる・下ろす）の長さは自由（分布を置かない）
決め打ちの数字は置かず、長さの分布（対数正規分布の平均・ばらつき）・一番長い区間・クラスの割合は学習データから求める。
"""
import numpy as np

from seg_data import runs

EPS = 1e-8


def _lognorm_fit(x):
    lx = np.log(np.asarray(x, float))
    return {'mu': float(lx.mean()), 'sigma': float(max(lx.std(), 1e-3)), 'max': float(np.max(x))}


def fit_durations(label_list):
    """
    学習データのラベル → 長さの分布など（モデルと一緒に保存する）
      letter / gap: 文字区間・文字の間の遷移区間の長さ ÷ その動画の文字区間の長さの中央値（対数正規分布）
      prior_letter: 文字区間（静止・動作）のフレームの割合
    """
    letters, gaps, n_letter, n_all, meds = [], [], 0, 0, []
    for lab in label_list:
        lab = np.asarray(lab)
        m = lab >= 0
        n_letter += int(((lab == 1) | (lab == 2)).sum())
        n_all += int(m.sum())
        segs = runs((lab == 1) | (lab == 2))
        if not segs:
            continue
        med = np.median([b - a for a, b in segs])
        meds.append(float(med))
        letters += [(b - a) / med for a, b in segs]
        gaps += [(segs[i + 1][0] - segs[i][1]) / med for i in range(len(segs) - 1) if segs[i + 1][0] > segs[i][1]]
    return {'letter': _lognorm_fit(letters), 'gap': _lognorm_fit(gaps) if gaps else _lognorm_fit(letters),
            'prior_letter': n_letter / max(1, n_all),
            # 速さの候補：学習データの動画ごとの文字区間の長さの中央値（の分位点）
            'scales': sorted(set(np.quantile(meds, np.linspace(0, 1, 21)).round(1).tolist())) if meds else [15.0]}


def _dur_logpdf(d, p, scale):
    """長さ d フレームの対数尤度（相対的な長さ d/scale の対数正規分布）"""
    r = d / scale
    return -np.log(r * p['sigma'] * np.sqrt(2 * np.pi)) - (np.log(r) - p['mu']) ** 2 / (2 * p['sigma'] ** 2) - np.log(scale)


def viterbi(e_letter, e_gap, dur, scale):
    """
    e_letter / e_gap: 各フレームの文字・遷移の対数尤度比 (T,)
    → 文字区間 [[開始, 終了(含まない)], ...]
    """
    T = len(e_letter)
    if T == 0:
        return []
    cl = np.r_[0, np.cumsum(e_letter)]
    cg = np.r_[0, np.cumsum(e_gap)]
    Lmax = max(1, int(np.ceil(dur['letter']['max'] * scale)))
    Gmax = max(1, int(np.ceil(dur['gap']['max'] * scale)))
    dl = np.array([-np.inf] + [_dur_logpdf(d, dur['letter'], scale) for d in range(1, Lmax + 1)])
    dg = np.array([-np.inf] + [_dur_logpdf(d, dur['gap'], scale) for d in range(1, Gmax + 1)])
    # L[t]: 文字区間が t で終わる最良の値、G[t]: 文字の間の遷移区間が t で終わる最良の値（t は「終了(含まない)」）
    L = np.full(T + 1, -np.inf)
    G = np.full(T + 1, -np.inf)
    bl = np.zeros(T + 1, int)
    bg = np.zeros(T + 1, int)
    from_start = np.zeros(T + 1, bool)
    for t in range(1, T + 1):
        # 文字区間 [s, t)。前は「最初の遷移」（0〜s を遷移とする。長さは自由）か、文字の間の遷移
        d = np.arange(1, min(Lmax, t) + 1)
        s_ = t - d
        seg = cl[t] - cl[s_] + dl[d]
        v0 = cg[s_] - cg[0]
        v1 = np.where(s_ > 0, G[s_], -np.inf)
        prev = np.maximum(v0, v1)
        k = int(np.argmax(seg + prev))
        L[t], bl[t], from_start[t] = seg[k] + prev[k], s_[k], v0[k] >= v1[k]
        # 文字の間の遷移区間 [s, t)（前は文字区間）
        d = np.arange(1, min(Gmax, t) + 1)
        s_ = t - d
        v = L[s_] + cg[t] - cg[s_] + dg[d]
        k = int(np.argmax(v))
        G[t], bg[t] = v[k], s_[k]
    # 終わり：最後の文字区間のあとは「最後の遷移」（長さは自由）
    ends = [L[t] + (cg[T] - cg[t]) for t in range(T + 1)]
    t = int(np.argmax(ends))
    if not np.isfinite(ends[t]):
        return [], -np.inf
    score = float(ends[t])
    segs = []
    while True:
        s = bl[t]
        segs.append([int(s), int(t)])
        if from_start[t]:
            break
        t = bg[s]
    return segs[::-1], score


def weighted_median(lengths):
    x = np.sort(np.asarray(lengths, float))
    c = np.cumsum(x)
    return float(x[np.searchsorted(c, c[-1] / 2)])


def decode(probs, dur, max_iter=10):
    """
    3クラスの確率 (T,3) → (文字区間, その動画の速さ＝文字区間の長さの中央値)
    """
    p = np.asarray(probs, float)
    if len(p) == 0:
        return [], None
    pl = np.clip(p[:, 1] + p[:, 2], EPS, 1)
    pg = np.clip(p[:, 0], EPS, 1)
    e_letter = np.log(pl) - np.log(dur['prior_letter'])
    e_gap = np.log(pg) - np.log(1 - dur['prior_letter'])
    # 速さの初めの値：一番大きいクラスで分けた文字区間の長さの「長さで重み付けした中央値」
    # （1〜2フレームの細かい切れ端は重みが小さいので影響しにくい）。区間が無ければ学習データの真ん中
    first = [b - a for a, b in runs(pl > pg)]
    scale = weighted_median(first) if first else float(np.median(dur['scales']))
    scale = float(np.clip(scale, min(dur['scales']), max(dur['scales'])))   # 学習データの速さの範囲に収める
    segs, score = viterbi(e_letter, e_gap, dur, scale)
    for _ in range(max_iter):                                 # 速さを求め直して復号し直す（変わらなくなるまで）
        if not segs:
            break
        new = float(np.median([b - a for a, b in segs]))
        if abs(new - scale) < 0.5:
            break
        segs, score = viterbi(e_letter, e_gap, dur, new)
        scale = new
    return segs, scale


def argmax_segments(probs):
    """比べるための、一番大きいクラスで分けるだけの結果（後処理なし）"""
    p = np.asarray(probs)
    return runs(p[:, 1] + p[:, 2] > p[:, 0]) if len(p) else []
