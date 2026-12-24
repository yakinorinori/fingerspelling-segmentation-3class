# -*- coding: utf-8 -*-
"""
手話の文章動画の中の指文字を見つけて1文字ずつ切り、切った1本ずつを単体指文字の3モデルで認識する

見つけ方（条件）
  s_3class    3クラスだけで切る
              文章全体を、単語動画で学習した3クラス（遷移/静止/動作）のモデル＋区間の長さの復号（HSMM）で切る。
              単語動画と同じやり方なので、普通の手話の部分も文字として切られることがある（比べる基準）
  s_loc3class 指文字らしさ（手の位置）→3クラスで切る
              1. フレームごとの「指文字らしさ」＝ 単語動画の静止・動作フレームの手首の位置に当てはめた
                 混合ガウス分布（3クラスのモデルの B5 と同じもの）の対数尤度
              2. 動画ごとに「指文字／それ以外」の2状態の隠れマルコフモデルを当てはめる（EM で動画ごとに学習。
                 状態ごとの指文字らしさの平均・分散、右手が見えない割合、状態の移りやすさをその動画から求めるので、
                 閾値を決め打ちしない）。指文字らしさの平均が大きい方の状態を「指文字」とし、続くフレームを指文字の部分とする
              3. 見つけた部分を前後に1文字分（学習データの文字区間の長さの中央値）ずつ広げる（速く表した単語の端が削れないように）
              4. 指文字の部分ごとに、3クラス＋HSMM で1文字ずつに切る
  s_lh_loc3class 左手＋指文字らしさ→3クラスで切る
              両手を使う手話は左手が上がって動き、片手の手話は指文字の位置から外れることが多い。そこで
              右手の指文字らしさ（上と同じ）と、Pose から取る左手の手がかり（左手首の高さ・速さ・両手の距離・両手の動きのそろい方）を並べ、
              動画ごとに3状態（指文字／両手の手話／片手の手話・休み）の隠れマルコフモデルを EM で当てはめる
              （状態ごとの平均・分散・移りやすさはその動画から求める）。指文字らしさが高く左手が下がって動かない状態を「指文字」とし、
              その部分ごとに 3クラス＋HSMM で1文字ずつに切る
  s_fsmodel3class 指文字モデル→3クラスで切る
              文章映像の指文字区間の正解と指文字の単語の動画で学習した「指文字／それ以外」のモデル（fs_model.py・train_fs.py）で
              指文字の部分を見つけ、その中を 3クラス＋HSMM で切る（前後は他の条件と同じく1文字分ずつ広げる）
  （文章の指文字区間の正解ができたら、その正解で学習した「指文字／それ以外」のモデルで見つける条件を足す）

使い方
  python sentence.py 動画.mp4 [...] --model c2_B --json      結果を JSON で出す（実験記録アプリから呼ぶ）
  python sentence.py 動画.mp4 --models c2_B,c9_B_M --json    3クラスのモデルを並べて比べる（all＝学習済みのすべて）
  python sentence.py --dir 文章動画のフォルダ                  フォルダ内をすべて処理
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

import char_recognize as CR
import config
import landmarks as LM
import seg_decode as D
import seg_features as SF
import seg_model
import segment as SG

CONDITIONS = {
    's_3class': '3クラスだけで切る',
    's_loc3class': '指文字らしさ（手の位置）→3クラスで切る',
    's_lh_loc3class': '左手＋指文字らしさ→3クラスで切る',
    's_fsmodel3class': '指文字モデル→3クラスで切る',
}
OUT_DIR = config.RESULT_DIR / 'sentence'
EPS = 1e-12


def default_model():
    av = seg_model.available()
    for c in ('c2_B', 'c5_B_C1_C2t', 'c3_B_C1_C2t'):
        if c in av:
            return c
    if not av:
        raise RuntimeError('3クラスの学習済みモデルがありません（python train.py で学習してください）')
    return av[0]


def location_gmm(model):
    """指文字らしさに使う混合ガウス分布（選んだモデルに無ければ、持っている学習済みモデルのもの）"""
    for c in [model] + seg_model.available():
        g = seg_model.load(c)['feat'].gmm
        if g is not None:
            return g, c
    raise RuntimeError('手の位置のガウス分布を持つモデルがありません（B5 を使う条件を学習してください）')


# ---------------------------------------------------------------- 指文字／それ以外 の2状態 HMM（動画ごとに EM）
def _norm_logpdf(x, m, v):
    return -0.5 * (np.log(2 * np.pi * v) + (x - m) ** 2 / v)


def fs_hmm(x, n_iter=50, tol=1e-4):
    """
    x: フレームごとの指文字らしさ（右手が無いフレームは nan）
    → (フレームごとの指文字の状態の確率 (T,), 指文字の状態か (T,) bool, 学習した値)
    """
    T = len(x)
    has = np.isfinite(x)
    if T == 0 or has.sum() < 2:
        return np.zeros(T), np.zeros(T, bool), {}
    xs = np.where(has, x, 0.0)
    # 初めの値：右手が見えるフレームを指文字らしさの中央値で2つに分ける
    med = np.median(x[has])
    hi = has & (x >= med)
    lo = ~hi
    mu = np.array([x[has & lo].mean() if (has & lo).any() else med - 1, x[hi].mean()])
    var = np.array([max(x[has & lo].var() if (has & lo).sum() > 1 else 1, 1e-3), max(x[hi].var() if hi.sum() > 1 else 1, 1e-3)])
    miss = np.array([np.clip((~has[lo]).mean(), 1e-3, 1 - 1e-3), 1e-3 if hi.any() else 0.5])
    A = np.array([[0.95, 0.05], [0.05, 0.95]])
    pi = np.array([0.5, 0.5])
    prev = -np.inf
    for _ in range(n_iter):
        # 出力の対数確率 (T,2)：右手が無い確率 × 位置の正規分布
        logB = np.where(has[:, None], np.log(1 - miss)[None] + _norm_logpdf(xs[:, None], mu[None], var[None]),
                        np.log(miss)[None])
        # 前向き・後ろ向き（スケーリング）
        Bm = np.exp(logB - logB.max(1, keepdims=True))
        alpha = np.zeros((T, 2))
        c = np.zeros(T)
        alpha[0] = pi * Bm[0]
        c[0] = alpha[0].sum() + EPS
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * Bm[t]
            c[t] = alpha[t].sum() + EPS
            alpha[t] /= c[t]
        beta = np.ones((T, 2))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (Bm[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True) + EPS
        xi = (alpha[:-1, :, None] * A[None] * (Bm[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
        ll = float(np.log(c).sum() + logB.max(1).sum())
        # 更新
        pi = np.clip(gamma[0], 1e-3, None)
        pi /= pi.sum()
        A = xi.sum(0) + EPS
        A /= A.sum(1, keepdims=True)
        w = gamma * has[:, None]
        sw = w.sum(0) + EPS
        mu = (w * xs[:, None]).sum(0) / sw
        var = np.maximum((w * (xs[:, None] - mu[None]) ** 2).sum(0) / sw, 1e-3)
        miss = np.clip((gamma * (~has)[:, None]).sum(0) / (gamma.sum(0) + EPS), 1e-3, 1 - 1e-3)
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    fs = int(np.argmax(mu))                       # 指文字らしさの平均が大きい方が「指文字」
    # 一番もっともらしい状態の並び（ビタビ）
    logA = np.log(A + EPS)
    d = np.log(pi + EPS) + logB[0]
    back = np.zeros((T, 2), int)
    for t in range(1, T):
        s = d[:, None] + logA
        back[t] = s.argmax(0)
        d = s.max(0) + logB[t]
    st = np.zeros(T, int)
    st[-1] = int(d.argmax())
    for t in range(T - 1, 0, -1):
        st[t - 1] = back[t, st[t]]
    info = {'mean': mu.round(3).tolist(), 'var': var.round(3).tolist(), 'miss': miss.round(3).tolist(),
            'stay': np.diag(A).round(4).tolist(), 'fs_state': fs}
    return gamma[:, fs], st == fs, info


# ---------------------------------------------------------------- 左手の手がかり＋指文字らしさ の3状態 HMM
LEFT_NAMES = ['指文字らしさ', '左手首の高さ', '左手首の速さ', '両手の距離', '両手の動きのそろい方']


def left_features(raw, cfg):
    """
    Pose から左手の手がかり (T,4)：左手首の高さ（両肩の中点から上が正、肩幅単位）・左手首の速さ（log(1+速さ÷動画の中の中央値)）・
    両手首の距離（肩幅単位）・両手の動きのそろい方（同じ向き か 左右対称 の向きにどれだけ一緒に動くか。止まっていれば 0）。
    体か手首が見えないフレームは NaN
    """
    flip = bool(cfg.get('flip'))
    (lsh, lwr), (rsh, rwr) = ((12, 16), (11, 15)) if flip else ((11, 15), (12, 16))   # 反転した画像では Pose の左右が逆
    w, h = raw['width'], raw['height']
    pose = np.asarray(raw['pose'], np.float64)
    T = len(pose)
    if T == 0:
        return np.zeros((0, 4))
    P = pose[:, :, :2] * [w, h]
    ok = (pose[:, [lsh, rsh, lwr, rwr], 2] >= LM.VIS).all(1)
    sw = np.linalg.norm(P[:, lsh] - P[:, rsh], axis=1)
    sw = np.where(ok & (sw > 0), sw, np.nan)
    mid = (P[:, lsh] + P[:, rsh]) / 2
    L = (P[:, lwr] - mid) / sw[:, None]
    R = (P[:, rwr] - mid) / sw[:, None]
    height = -L[:, 1]                                             # 画像の y は下向きなので符号を反転

    def vel(X):
        v = np.full(X.shape, np.nan)
        if T > 2:
            v[1:-1] = (X[2:] - X[:-2]) / 2
        return v

    vl, vr = vel(L), vel(R)
    sl, sr = np.linalg.norm(vl, axis=1), np.linalg.norm(vr, axis=1)

    def rel(x):
        m = np.nanmedian(x) if np.isfinite(x).any() else np.nan
        return x / m if m and np.isfinite(m) and m > 0 else np.zeros_like(x)

    rl, rr = rel(sl), rel(sr)
    wl, wr = rl / (1 + rl), rr / (1 + rr)
    ul = vl / (sl[:, None] + 1e-12)
    ur = vr / (sr[:, None] + 1e-12)
    same = (ul * ur).sum(1)
    mirror = (ul * (ur * [-1, 1])).sum(1)                         # 左右対称の動き（横だけ反対）
    sync = np.sqrt(wl * wr) * np.maximum(same, mirror)
    return np.stack([height, np.log1p(rl), np.linalg.norm(L - R, axis=1), sync], 1)


def multi_hmm(X, miss, K=3, n_iter=60, tol=1e-4, seed=0):
    """
    X: (T,D) 観測（NaN の次元はそのフレームでは使わない）、miss: (T,) bool 右手が見えないフレーム（状態ごとの割合も学習）
    → (状態ごとの確率 (T,K), ビタビの状態 (T,), 平均 (K,D), 分散 (K,D), 推移 (K,K), 右手が見えない割合 (K,))
    対角の正規分布の HMM を EM で当てはめる（初めの値は k-means）
    """
    from sklearn.cluster import KMeans
    T, D = X.shape
    has = np.isfinite(X)
    mu0 = np.array([np.nanmean(X[:, d]) if has[:, d].any() else 0.0 for d in range(D)])
    sd0 = np.array([np.nanstd(X[:, d]) if has[:, d].sum() > 1 else 1.0 for d in range(D)])
    sd0 = np.where(sd0 > 0, sd0, 1.0)
    Z = np.where(has, (X - mu0) / sd0, 0.0)                       # 標準化して計算（最後に戻す）
    lab = KMeans(K, n_init=10, random_state=seed).fit_predict(np.c_[Z, miss.astype(float)])
    G = np.eye(K)[lab]
    A = np.full((K, K), 0.05 / max(1, K - 1)) + np.eye(K) * (0.95 - 0.05 / max(1, K - 1))
    pi = np.full(K, 1.0 / K)
    prev = -np.inf
    for it in range(n_iter + 1):
        # M ステップ（1回目は k-means の割り当てから）
        w = G[:, :, None] * has[:, None, :]                       # (T,K,D)
        sw = w.sum(0) + 1e-9
        mu = (w * Z[:, None, :]).sum(0) / sw
        var = np.maximum((w * (Z[:, None, :] - mu[None]) ** 2).sum(0) / sw, 1e-2)
        pm = np.clip((G * miss[:, None]).sum(0) / (G.sum(0) + 1e-9), 1e-3, 1 - 1e-3)
        if it:
            pi = np.clip(G[0], 1e-3, None)
            pi /= pi.sum()
            A = xi_sum + 1e-9
            A /= A.sum(1, keepdims=True)
        # 出力の対数確率
        lp = -0.5 * (np.log(2 * np.pi * var)[None] + (Z[:, None, :] - mu[None]) ** 2 / var[None])
        logB = (lp * has[:, None, :]).sum(2) + np.where(miss[:, None], np.log(pm)[None], np.log(1 - pm)[None])
        mx = logB.max(1, keepdims=True)
        Bm = np.exp(logB - mx)
        alpha = np.zeros((T, K))
        c = np.zeros(T)
        alpha[0] = pi * Bm[0]
        c[0] = alpha[0].sum() + EPS
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ A) * Bm[t]
            c[t] = alpha[t].sum() + EPS
            alpha[t] /= c[t]
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (Bm[t + 1] * beta[t + 1])) / c[t + 1]
        G = alpha * beta
        G /= G.sum(1, keepdims=True) + EPS
        xi_sum = ((alpha[:-1, :, None] * A[None] * (Bm[1:] * beta[1:])[:, None, :]) / c[1:, None, None]).sum(0)
        ll = float(np.log(c).sum() + mx.sum())
        if it and abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    logA = np.log(A + EPS)
    d = np.log(pi + EPS) + logB[0]
    back = np.zeros((T, K), int)
    for t in range(1, T):
        sc = d[:, None] + logA
        back[t] = sc.argmax(0)
        d = sc.max(0) + logB[t]
    st = np.zeros(T, int)
    st[-1] = int(d.argmax())
    for t in range(T - 1, 0, -1):
        st[t - 1] = back[t, st[t]]
    return G, st, mu * sd0 + mu0, var * sd0 ** 2, A, pm, (mu, pm)


def lh_regions(like, left):
    """
    指文字らしさ (T,) と左手の手がかり (T,4) → 3状態に分けて、指文字の状態の部分を返す。
    状態の名前は学習した平均から決める（標準化した値で比べる。決め打ちの閾値は使わない）：
      指文字       = 指文字らしさ − 左手首の高さ − 左手首の速さ が最も大きい状態
      両手の手話   = 残りのうち 左手首の高さ＋左手首の速さ＋両手の動きのそろい方 が大きい状態
      片手の手話・休み = 残り
    """
    X = np.c_[like, left]
    T = len(X)
    miss = ~np.isfinite(like)
    if T < 3 or np.isfinite(like).sum() < 3:
        return np.zeros(T), np.zeros(T, bool), {}, np.zeros((T, 3))
    G, st, mu, var, A, pm, (mz, _) = multi_hmm(X, miss, 3)
    fs = int(np.argmax(mz[:, 0] - mz[:, 1] - mz[:, 2] - 2 * pm))   # 右手が見えない状態は指文字ではない
    rest = [k for k in range(3) if k != fs]
    two = max(rest, key=lambda k: mz[k, 1] + mz[k, 2] + mz[k, 4])
    other = [k for k in rest if k != two][0]
    order = [fs, two, other]
    info = {'states': ['指文字', '両手の手話', '片手の手話・休み'], 'features': LEFT_NAMES,
            'mean': np.round(mu[order], 3).tolist(), 'var': np.round(var[order], 3).tolist(),
            'miss': np.round(pm[order], 3).tolist(), 'stay': np.round(np.diag(A)[order], 4).tolist()}
    return G[:, fs], st == fs, info, G[:, order]


# ---------------------------------------------------------------- 1本
def result_path(cond, model, video):
    return OUT_DIR / cond / model / f'{LM.file_key(video)}.json'   # フォルダが違う同じ名前の動画を分ける


_SEG_CACHE = {}


def fs_models():
    """学習済みの 指文字／それ以外 のモデル [{key, title}]"""
    try:
        import fs_model as FM
        return [{'key': c, 'title': FM.FS_CONDITIONS.get(c, {}).get('title', c)} for c in FM.fs_available()]
    except Exception:
        return []


def cond_title(cond):
    base, _, fs = cond.partition('@')
    t = CONDITIONS[base]
    if fs:
        import fs_model as FM
        t += f'（{FM.FS_CONDITIONS.get(fs, {}).get("title", fs)}）'
    return t
VERSION = 2          # 結果の作り方を変えたら上げる（前の結果は作り直す）。2：見つけた部分の前後を広げる


def widen(regions, margin, T):
    """
    見つけた指文字の部分を前後に margin フレームずつ広げる（重なったらつなぐ）。
    速く表した単語は、手の位置が指文字の位置に入っている時間が短く、HMM で部分の端が削れやすいため。
    広げた分は 3クラス＋HSMM で切るときに遷移になれば文字にはならない（端の遷移の長さは自由）
    """
    out = []
    for a, b in regions:
        a, b = max(0, a - margin), min(T, b + margin)
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def margin_of(pack, cfg, cond=''):
    """
    広げる幅＝学習データの文字区間の長さの中央値（1文字分。モデルを学習したときの値。決め打ちしない）。
    指文字モデル（s_fsmodel3class）は端が削れないので広げない（0）。見つけた部分の中だけを1文字ずつに切る
    """
    if cond.partition('@')[0] == 's_fsmodel3class':
        return 0
    return int((pack.get('cfg') or {}).get('char_window') or cfg.get('char_window') or SF.char_window(cfg))


def video_meta(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    T, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    return T, fps


def run(video, cond, model=None, cfg=None, force=False, letters=True):
    """
    letters=False：指文字の部分を見つけるだけ（1文字ずつに切る・認識はしない。stage='regions'）。
    あとで letters=True で呼ぶと、同じ部分を1文字ずつに切って認識する（stage='letters'）
    """
    video = Path(video)
    if cond == 's_3class':                                         # 部分を見つけない条件は、いつも1文字ずつに切る
        letters = True
    cfg = cfg or config.load()
    model = model or default_model()
    mp = seg_model.model_path(model)
    rp = result_path(cond, model, video)
    newest = max(mp.stat().st_mtime, video.stat().st_mtime)
    base_cond, _, fs_cond = cond.partition('@')                   # s_fsmodel3class@<指文字モデルの条件>
    if base_cond == 's_fsmodel3class':                             # 指文字モデルを学習し直したら作り直す
        import fs_model as FM
        fm = fs_cond or FM.default_fs()
        if fm is None:
            raise RuntimeError('指文字／それ以外のモデルがありません（python train_fs.py で学習してください）')
        newest = max(newest, FM.fs_model_path(fm).stat().st_mtime)
    if rp.exists() and not force and rp.stat().st_mtime > newest:
        out = json.loads(rp.read_text(encoding='utf-8'))
        stage = out.get('stage', 'letters')                       # stage が無い前の結果は1文字ずつまで切ってある
        same_margin = base_cond != 's_fsmodel3class' or not out.get('margin')   # 指文字モデルで広げていた前の結果は作り直す
        if out.get('version') == VERSION and same_margin and (stage == 'letters' or not letters):
            return SG.add_recognition(out, video, cfg, rp) if stage == 'letters' else out
    if not letters:
        return find_regions(video, cond, model, cfg, rp)
    key = (str(video.resolve()), model, mp.stat().st_mtime)
    if key not in _SEG_CACHE:                                      # 同じ動画・モデルは条件が違っても1回だけ予測する
        _SEG_CACHE.clear()
        _SEG_CACHE[key] = seg_model.segment_video(video, model, cfg)
    r = _SEG_CACHE[key]                                            # 文章全体の3クラスの確率と、全体を切った結果
    probs = np.asarray(r['probs'])
    out = {'version': VERSION, 'video': str(video), 'condition': cond, 'title': cond_title(cond), 'model': model,
           'model_title': seg_model.title_of(model), 'frames': r['frames'], 'fps': r['fps'],
           'letter_prob': np.round(probs[:, 1] + probs[:, 2], 3).tolist() if len(probs) else []}
    if cond == 's_3class':
        segs = r['segments']
        regions = []
    elif base_cond == 's_fsmodel3class':
        import fs_model as FM
        prob, is_fs, info = FM.detect(video, fs_cond or None, cfg=cfg)
        pack = seg_model.load(model)
        found = D.runs(is_fs) if len(is_fs) else []
        margin = margin_of(pack, cfg, cond)
        regions = widen(found, margin, len(is_fs))
        segs = []
        for a, b in regions:
            s_, _ = D.decode(probs[a:b], pack['durations'])
            segs += [[a + x, a + y] for x, y in s_]
        out.update({'regions_found': [[int(a), int(b)] for a, b in found], 'margin': margin,
                    'fs_prob': np.round(prob, 3).tolist(), 'hmm': info})
    else:
        gmm, gmm_from = location_gmm(model)
        raw = LM.load(video, cfg)
        X, n = SF.compute(raw, cfg, ['B4'], key=LM.video_key(video, cfg))['B4']
        Z = X[:, [n.index('loc_x'), n.index('loc_y')]]
        ok = np.isfinite(Z).all(1)
        like = np.full(len(Z), np.nan)
        if ok.any():
            like[ok] = gmm.score_samples(Z[ok])
        if cond == 's_lh_loc3class':
            left = left_features(raw, cfg)
            post, is_fs, info, G = lh_regions(like, left)
            out['two_hand_prob'] = np.round(G[:, 1], 3).tolist()
            out['left_height'] = [None if not np.isfinite(v) else round(float(v), 3) for v in left[:, 0]]
        else:
            post, is_fs, info = fs_hmm(like)
        pack = seg_model.load(model)
        found = D.runs(is_fs) if len(is_fs) else []
        margin = margin_of(pack, cfg, cond)
        regions = widen(found, margin, len(is_fs))                 # 前後に1文字分ずつ広げる
        out.update({'regions_found': [[int(a), int(b)] for a, b in found], 'margin': margin})
        segs = []
        for a, b in regions:                                       # 指文字の部分ごとに1文字ずつに切る
            s, _ = D.decode(probs[a:b], pack['durations'])
            segs += [[a + x, a + y] for x, y in s]
        out.update({'likeness': [None if not np.isfinite(v) else round(float(v), 3) for v in like],
                    'fs_prob': np.round(post, 3).tolist(), 'hmm': info, 'gmm_from': gmm_from})
    out['regions'] = [[int(a), int(b)] for a, b in regions]
    out['segments'] = [[int(a), int(b)] for a, b in segs]
    out['stage'] = 'letters'
    clips = SG.cut_clips(video, out['segments'], r['fps'], SG.CLIP_DIR / 'sentence' / cond / model / LM.file_key(video))
    out['clips'] = [str(p) for p in clips]
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return SG.add_recognition(out, video, cfg, rp)


def find_regions(video, cond, model, cfg, rp):
    """指文字の部分だけを見つける（3クラスで文章全体を予測しないので速い）"""
    T, fps = video_meta(video)
    base_cond, _, fs_cond = cond.partition('@')
    pack = seg_model.load(model)
    out = {'version': VERSION, 'stage': 'regions', 'video': str(video), 'condition': cond, 'title': cond_title(cond),
           'model': model, 'model_title': seg_model.title_of(model), 'frames': T, 'fps': fps, 'letter_prob': []}
    if base_cond == 's_fsmodel3class':
        import fs_model as FM
        prob, is_fs, info = FM.detect(video, fs_cond or None, cfg=cfg)
        out.update({'fs_prob': np.round(prob, 3).tolist(), 'hmm': info})
    else:
        gmm, gmm_from = location_gmm(model)
        raw = LM.load(video, cfg)
        X, n = SF.compute(raw, cfg, ['B4'], key=LM.video_key(video, cfg))['B4']
        Z = X[:, [n.index('loc_x'), n.index('loc_y')]]
        ok = np.isfinite(Z).all(1)
        like = np.full(len(Z), np.nan)
        if ok.any():
            like[ok] = gmm.score_samples(Z[ok])
        if cond == 's_lh_loc3class':
            left = left_features(raw, cfg)
            post, is_fs, info, G = lh_regions(like, left)
            out['two_hand_prob'] = np.round(G[:, 1], 3).tolist()
            out['left_height'] = [None if not np.isfinite(v) else round(float(v), 3) for v in left[:, 0]]
        else:
            post, is_fs, info = fs_hmm(like)
        out.update({'likeness': [None if not np.isfinite(v) else round(float(v), 3) for v in like],
                    'fs_prob': np.round(post, 3).tolist(), 'hmm': info, 'gmm_from': gmm_from})
    found = D.runs(is_fs) if len(is_fs) else []
    margin = margin_of(pack, cfg, cond)
    regions = widen(found, margin, len(is_fs))
    out.update({'frames': T or len(is_fs), 'regions_found': [[int(a), int(b)] for a, b in found], 'margin': margin,
                'regions': [[int(a), int(b)] for a, b in regions], 'segments': [], 'clips': [], 'recognized': None})
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return out


# ---------------------------------------------------------------- 正解の単語（文章に複数）で自動判定
def split_words(text):
    import re
    return [CR.norm_word(w) for w in re.split(r'[\s、，,・/／]+', str(text or '')) if CR.norm_word(w)]


def auto_judge(res, words):
    """
    文章の正解の単語（複数）ごとに、認識した並びの中に続けて読めるか（小さい文字は普通の文字として扱う）
      統一モデル : 区間ごとの文字
      既存       : 区間ごとに 静止状態SVM か 動作指文字 のどちらかの文字を選べるとして
    → {'words', 'letters'（正解の文字数の合計）, 'clips', models: {m: {'found': [位置 or None], 'n_found', 'extra'（単語に使われなかった区間の数）}}}
    """
    words = split_words(words) if isinstance(words, str) else words
    if not words:
        return None
    rec = res.get('recognized') or {}
    n = len(res.get('segments', []))
    out = {'words': words, 'letters': sum(len(w) for w in words), 'clips': n, 'models': {}}
    cands = {}
    if 'unified' in rec:
        cands['unified'] = [{CR.norm_word(x[0])} for x in rec['unified']]
    if 'static' in rec and 'dynamic' in rec:
        cands['existing'] = [{CR.norm_word(s[0]), CR.norm_word(d[0])} for s, d in zip(rec['static'], rec['dynamic'])]
    for m, cs in cands.items():
        used = [False] * len(cs)
        found = []
        for w in words:
            pos = None
            for i in range(len(cs) - len(w) + 1):       # まだ使っていない区間で探す（同じ単語が2回あるとき）
                if not any(used[i:i + len(w)]) and all(w[j] in cs[i + j] for j in range(len(w))):
                    pos = i
                    break
            if pos is not None:
                for j in range(len(w)):
                    used[pos + j] = True
            found.append(pos)
        out['models'][m] = {'found': found, 'n_found': sum(p is not None for p in found), 'extra': used.count(False)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='*')
    ap.add_argument('--dir', default='')
    ap.add_argument('--conditions', default=','.join(CONDITIONS))
    ap.add_argument('--model', default='', help='3クラスのモデル（既定は c2_B か、学習済みのもの）')
    ap.add_argument('--models', default='', help='比べる3クラスのモデル（カンマ区切り。all＝学習済みのすべて）')
    ap.add_argument('--config', default=None)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--regions-only', action='store_true', help='指文字の部分を見つけるだけ（1文字ずつに切らない）')
    ap.add_argument('--json', action='store_true', help='結果を JSON で標準出力に出す（ログは標準エラー）')
    ap.add_argument('--list-models', action='store_true')
    args = ap.parse_args()
    if args.list_models:
        print(json.dumps({'models': [{'key': c, 'title': seg_model.title_of(c)} for c in seg_model.available()],
                          'conditions': CONDITIONS, 'fs_models': fs_models()}, ensure_ascii=False))
        return
    cfg = config.load(args.config)
    videos = [Path(v) for v in args.videos]
    if args.dir:
        videos += sorted(p for p in Path(args.dir).expanduser().rglob('*') if p.suffix.lower() in config.VIDEO_EXTS
                         and not p.name.startswith('.'))
    conds = [c.strip() for c in args.conditions.split(',') if c.strip()]
    if args.models == 'all':
        models = seg_model.available()
    else:
        models = [m.strip() for m in args.models.split(',') if m.strip()] or [args.model or default_model()]
    log = sys.stderr if args.json else sys.stdout
    results = []
    for v in videos:
        item = {'video': str(v), 'runs': {}, 'errors': {}}          # runs のキーは「条件|モデル」
        for m in models:
            for c in conds:
                k = f'{c}|{m}'
                try:
                    r = item['runs'][k] = run(v, c, m, cfg, args.force, letters=not args.regions_only)
                    rec = r.get('recognized') or {}
                    print(f'{v.name} [{cond_title(c)} / {m}] 部分 {len(r["regions"])} / 文字 {len(r["segments"])} / 統一 '
                          + ''.join(x[0] for x in rec.get('unified', [])), file=log)
                except Exception as e:                              # 1本の失敗で止めない
                    item['errors'][k] = f'{type(e).__name__}: {e}'
                    print(f'{v.name} [{k}] {item["errors"][k]}', file=log)
        results.append(item)
    if args.json:
        print(json.dumps(results, ensure_ascii=False))


if __name__ == '__main__':
    main()
