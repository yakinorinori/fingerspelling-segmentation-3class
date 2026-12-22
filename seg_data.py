# -*- coding: utf-8 -*-
"""ラベル（training_data.csv）・入力の作り方（標準化・位置のガウス分布）・Transformer・学習"""
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import landmarks as LM
import seg_features as SF

CROP = 512          # 学習で切り出す長さ（長い動画の予測もこの長さの窓で行う）

LABEL_NAMES = {0: '遷移', 1: '静止', 2: '動作'}


def compute_groups(groups):
    """特徴量を計算するグループ（B5 は B4 から作るので、B5 があれば B4 を計算する）"""
    need = {g for g in groups if g != 'B5'} | ({'B4'} if 'B5' in groups else set())
    return [g for g in SF.GROUPS if g in need]


# ================================================================ ラベル
def load_labels(csv_path):
    """training_data.csv → {動画名: ラベル (T,)}（0 遷移 / 1 静止 / 2 動作 / -1 未設定）"""
    df = pd.read_csv(Path(csv_path).expanduser(), usecols=['video_name', 'frame_number', 'state_label'])
    out = {}
    for name, g in df.groupby('video_name', sort=True):
        lab = np.full(int(g['frame_number'].max()) + 1, -1, np.int64)
        lab[g['frame_number'].to_numpy(int)] = g['state_label'].fillna(-1).to_numpy(int)
        if (lab >= 0).any():
            out[LM.norm(name)] = lab
    return out


def runs(mask):
    """True が続く区間 [[開始, 終了(含まない)], ...]"""
    segs, start = [], None
    for i, v in enumerate(list(mask) + [False]):
        if v and start is None:
            start = i
        elif not v and start is not None:
            segs.append([start, i])
            start = None
    return segs


def letter_segments(labels):
    """文字区間 = 静止（1）・動作（2）が続く区間"""
    lab = np.asarray(labels)
    return runs((lab == 1) | (lab == 2))


def median_letter_length(labels_dict):
    lens = [b - a for lab in labels_dict.values() for a, b in letter_segments(lab)]
    return int(np.median(lens)) if lens else 15


def load_dataset(cfg, groups, refresh=False, log=print):
    """ラベルのある動画 → [{name, path, labels, feats, fps}]"""
    labels = load_labels(cfg['annotation_csv'])
    cfg['char_window'] = median_letter_length(labels)          # 単体認識モデルの窓（文字区間の長さの中央値）
    vids = LM.index_videos(cfg['video_dirs'])
    items, missing = [], []
    for i, (name, lab) in enumerate(sorted(labels.items())):
        path = LM.find_video(vids, name)
        if path is None:
            missing.append(name)
            continue
        log(f'  [{i + 1}/{len(labels)}] {name}')
        raw = LM.load(path, cfg, refresh=refresh)
        f = SF.compute(raw, cfg, compute_groups(groups), key=LM.video_key(path, cfg), refresh=refresh)
        T = min(len(lab), len(raw['lm']))
        items.append({'name': name, 'path': str(path), 'labels': lab[:T], 'fps': raw['fps'],
                      'feats': {g: (X[:T], n) for g, (X, n) in f.items()}})
    if missing:
        log(f'  動画が見つからないラベル: {len(missing)} 本（例: {", ".join(missing[:5])}）')
    return items


# ================================================================ 入力（標準化・位置のガウス分布）
def fit_gmm(X, kmax=8, seed=0):
    """混合ガウス分布。成分数は 1〜kmax から BIC が最小のもの（データから決める）"""
    from sklearn.mixture import GaussianMixture
    best = None
    for k in range(1, kmax + 1):
        if len(X) < 10 * k:
            break
        g = GaussianMixture(k, covariance_type='full', n_init=2, reg_covar=1e-4, random_state=seed).fit(X)
        b = g.bic(X)
        if best is not None and b >= best[0]:
            break
        best = (b, g)
    return best[1] if best else None


class Featurizer:
    """
    グループの列を横につなげ、学習データの平均・標準偏差で標準化する（求まらない値は 0 = 平均）。
    B5 を使うときは、学習データの静止・動作フレームの手首の位置（B4 の loc_x, loc_y）に混合ガウス分布を当てはめ、
    その対数尤度を1列足す（学習に使わない動画は分布にも使わない）
    """

    def __init__(self, groups):
        self.groups = list(groups)
        self.feat_groups = [g for g in SF.GROUPS if g in groups or (g == 'B4' and 'B5' in groups)]
        self.gmm = None
        self.names = self.mean = self.std = None

    def _loc(self, item):
        X, n = item['feats']['B4']
        return X[:, [n.index('loc_x'), n.index('loc_y')]]

    def raw(self, item):
        parts, names = [], []
        for g in self.feat_groups:
            if g == 'B4' and 'B4' not in self.groups:
                continue
            X, n = item['feats'][g]
            parts.append(X)
            names += n
        if 'B5' in self.groups:
            Z = self._loc(item)
            ok = np.isfinite(Z).all(1)
            s = np.full((len(Z), 1), np.nan, np.float32)
            if self.gmm is not None and ok.any():
                s[ok, 0] = self.gmm.score_samples(Z[ok])
            parts.append(s)
            names.append('loc_gmm')
        return np.concatenate(parts, 1).astype(np.float32), names

    def fit(self, items):
        if 'B5' in self.groups:
            Z = np.concatenate([self._loc(it)[np.isin(it['labels'], [1, 2])] for it in items])
            self.gmm = fit_gmm(Z[np.isfinite(Z).all(1)])
        A = [self.raw(it) for it in items]
        self.names = A[0][1]
        X = np.concatenate([a[0] for a in A])
        self.mean = np.nan_to_num(np.nanmean(X, 0))
        sd = np.nanstd(X, 0)
        self.std = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
        return self

    def transform(self, item):
        X, names = self.raw(item)
        if names != self.names:
            raise RuntimeError(f'特徴量の列が学習したときと違います（学習 {len(self.names)} 列 / 今 {len(names)} 列）')
        return np.clip(np.nan_to_num((X - self.mean) / self.std), -10, 10).astype(np.float32)

    def state(self):
        return {'groups': self.groups, 'names': self.names, 'mean': self.mean, 'std': self.std,
                'gmm': pickle.dumps(self.gmm) if self.gmm is not None else None}

    @classmethod
    def from_state(cls, s):
        f = cls(s['groups'])
        f.names, f.mean, f.std = s['names'], s['mean'], s['std']
        f.gmm = pickle.loads(s['gmm']) if s['gmm'] is not None else None
        return f


# ================================================================ Transformer（フレームごとに 遷移/静止/動作）
class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=4096):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class FrameTransformer(nn.Module):
    """動画（の切り出し）全体を見て、フレームごとに3クラスのロジットを出す"""

    def __init__(self, in_dim, d=128, heads=4, layers=4, drop=0.2, n_classes=3):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d), nn.LayerNorm(d))
        self.pos = PositionalEncoding(d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.head = nn.Linear(d, n_classes)

    def forward(self, x, pad=None):          # x (B,T,D)、pad (B,T) True = 詰め物
        return self.head(self.enc(self.pos(self.inp(x)), src_key_padding_mask=pad))


def device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def _batch(Xs, ys, idx, crop, rng):
    L = min(crop, max(len(Xs[j]) for j in idx))
    xb = np.zeros((len(idx), L, Xs[0].shape[1]), np.float32)
    yb = np.full((len(idx), L), -1, np.int64)
    pad = np.ones((len(idx), L), bool)
    for r, j in enumerate(idx):
        T = len(Xs[j])
        s = rng.integers(0, T - L + 1) if T > L else 0
        n = min(L, T)
        xb[r, :n], pad[r, :n] = Xs[j][s:s + n], False
        if ys is not None:
            yb[r, :n] = ys[j][s:s + n]
    return torch.from_numpy(xb), torch.from_numpy(yb), torch.from_numpy(pad)


def train_model(Xs, ys, Xv=None, yv=None, epochs=60, lr=3e-4, batch=16, crop=CROP, seed=0, log=None, n_classes=3):
    """
    学習 → (モデル, エポック数)。Xv/yv（検証の動画）があれば、検証の損失が一番小さかったエポックのモデルとその数を返す
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = device()
    net = FrameTransformer(Xs[0].shape[1], n_classes=n_classes).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * math.ceil(len(Xs) / batch))
    y = np.concatenate(ys)
    cnt = np.bincount(y[y >= 0], minlength=n_classes).astype(float)
    w = torch.tensor(cnt.sum() / (n_classes * np.maximum(cnt, 1)), dtype=torch.float32, device=dev)   # クラスの数の違いを補う
    lossf = nn.CrossEntropyLoss(weight=w, ignore_index=-1)
    best, best_state, best_ep = None, None, epochs
    for ep in range(epochs):
        net.train()
        order = rng.permutation(len(Xs))
        tl, tn = 0.0, 0
        for i in range(0, len(order), batch):
            xb, yb, pad = _batch(Xs, ys, order[i:i + batch], crop, rng)
            out = net(xb.to(dev), pad.to(dev))
            loss = lossf(out.reshape(-1, n_classes), yb.to(dev).reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item() * len(xb)
            tn += len(xb)
        if Xv is None and log and (ep + 1) % 5 == 0:
            log(f'      epoch {ep + 1}/{epochs}  学習の損失 {tl / max(1, tn):.3f}')
        if Xv is not None:
            vl = 0.0
            net.eval()
            with torch.no_grad():
                for x, yy in zip(Xv, yv):
                    o = net(torch.from_numpy(x[None]).to(dev))[0]
                    vl += float(lossf(o, torch.from_numpy(yy).to(dev))) * len(x)
            vl /= sum(len(x) for x in Xv)
            if best is None or vl < best:
                best, best_ep = vl, ep + 1
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            if log and (ep + 1) % 10 == 0:
                log(f'      epoch {ep + 1}/{epochs}  検証の損失 {vl:.3f}（最小 {best:.3f}）')
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.cpu().eval(), best_ep


def predict(net, X, win=CROP):
    """
    → (T,3) の確率。
    学習は最大 CROP フレームの切り出しで行うので、それより長い動画（文章動画など）は CROP フレームの窓を半分ずつずらして
    予測し、窓の中央ほど重くした重み（三角形）で平均する（学習と同じ長さで見る・長い動画でも位置符号が足りる）
    """
    T = len(X)
    net.eval()
    with torch.no_grad():
        if T <= win:
            return torch.softmax(net(torch.from_numpy(X[None])), -1)[0].numpy()
        out = None
        wsum = np.zeros(T, np.float64)
        w = np.minimum(np.arange(1, win + 1), np.arange(win, 0, -1)).astype(np.float64)   # 三角形の重み
        starts = list(range(0, T - win + 1, win // 2))
        if starts[-1] != T - win:
            starts.append(T - win)
        for a in starts:
            p = torch.softmax(net(torch.from_numpy(X[None, a:a + win])), -1)[0].numpy()
            if out is None:
                out = np.zeros((T, p.shape[1]), np.float64)
            out[a:a + win] += p * w[:, None]
            wsum[a:a + win] += w
        return (out / wsum[:, None]).astype(np.float32)