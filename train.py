# -*- coding: utf-8 -*-
"""
遷移／静止／動作 の3クラス分類（Transformer）を、比較実験の条件ごとに学習する

ラベル: アノテーションツールの training_data.csv（フレームごとに 0 遷移 / 1 静止 / 2 動作）
分け方: 既定はすべての動画で学習する（--val 0。評価は評価ツールで動画を見て行う）。
        スコアは学習に使った動画そのもので出す（学習データでのスコア。初めて見る動画より高めに出る）。
        エポック数は --epochs（既定 20：2割を検証に分けた学習で、検証の損失が一番小さかったのが 15〜20 エポックだったため）
        --val 0.2 などにすると、動画をランダムに学習と検証に分け、検証の損失が一番小さかったエポックのモデルを使う
保存  : models/<条件>.pt（評価ツール・segment.py が使う）。長さの分布（文字区間の切り方）も学習データから求めて一緒に保存
検証の動画での指標（results/<日時>/summary.csv は平均と標準偏差、runs.csv は1回ずつ）:
  frame_acc / macro_f1 / f1_遷移・静止・動作   フレームごとの3クラス
  count_ok_hsmm / count_ok_argmax              文字区間の数がアノテーションと同じ動画の割合
                                               （長さの分布で切った場合 / 一番大きいクラスで切った場合）
  split_ok_hsmm / split_ok_argmax              数が同じで、すべての文字区間がアノテーションと半分以上重なった動画の割合

使い方:
  python train.py                       # すべての条件（conditions.py）。すべての動画で学習し、学習データでのスコアを出す
  python train.py --conditions c1,c3,c4  # 一部の条件
  python train.py --val 0.2 --final     # 検証で決めたエポック数で、全データで学習し直して保存
  python train.py --val 0.2 --repeats 5 # 2割を検証に分け、分け方を変えて5回（平均 ± 標準偏差）
"""
import argparse
import json
import time
from datetime import datetime

import numpy as np
import pandas as pd

import config
import conditions as C
import seg_decode as D
import seg_model
from seg_data import Featurizer, letter_segments, load_dataset, predict, train_model

SHOW = ['frame_acc', 'macro_f1', 'count_ok_hsmm', 'split_ok_hsmm', 'count_ok_argmax', 'split_ok_argmax']


def iou(a, b):
    return max(0, min(a[1], b[1]) - max(a[0], b[0])) / (max(a[1], b[1]) - min(a[0], b[0]))


def split_ok(pred, gt):
    if len(pred) != len(gt):
        return 0
    return int(all(iou(p, g) >= 0.5 for p, g in zip(pred, gt)))


def evaluate(items, probs_list, dur):
    conf = np.zeros((3, 3), int)
    rows = []
    for it, p in zip(items, probs_list):
        y = it['labels']
        m = y >= 0
        np.add.at(conf, (y[m], p.argmax(1)[m]), 1)
        gt = letter_segments(y)
        h, _ = D.decode(p, dur)
        a = D.argmax_segments(p)
        rows.append({'video': it['name'], 'letters': len(gt), 'hsmm': len(h), 'argmax': len(a),
                     'count_ok_hsmm': int(len(h) == len(gt)), 'split_ok_hsmm': split_ok(h, gt),
                     'count_ok_argmax': int(len(a) == len(gt)), 'split_ok_argmax': split_ok(a, gt)})
    f1 = []
    for c in range(3):
        tp, pp, tt = conf[c, c], conf[:, c].sum(), conf[c].sum()
        pr, rc = (tp / pp if pp else 0), (tp / tt if tt else 0)
        f1.append(2 * pr * rc / (pr + rc) if pr + rc else 0)
    df = pd.DataFrame(rows)
    s = {'frame_acc': np.trace(conf) / max(1, conf.sum()), 'macro_f1': float(np.mean(f1)),
         'f1_遷移': f1[0], 'f1_静止': f1[1], 'f1_動作': f1[2]}
    for k in ('count_ok_hsmm', 'split_ok_hsmm', 'count_ok_argmax', 'split_ok_argmax'):
        s[k] = float(df[k].mean())
    return s, df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', default=None)
    ap.add_argument('--conditions', default='all')
    ap.add_argument('--val', type=float, default=0.0, help='検証に使う動画の割合（既定 0 = すべて学習に使う）')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--repeats', type=int, default=1,
                    help='学習・検証の分け方を変えて何回くり返すか（平均とばらつきを出す。モデルは1回目のものを保存）')
    ap.add_argument('--final', action='store_true', help='（--val を使うとき）検証で決めたエポック数で全データで学習し直して保存')
    ap.add_argument('--refresh', action='store_true', help='骨格と特徴量を計算し直す')
    args = ap.parse_args()

    cfg = config.load(args.config)
    conds = C.resolve(args.conditions)
    groups = sorted({g for c in conds for g in C.CONDITIONS[c]['groups']})
    print(config.show(cfg))
    print(f'\n条件: {", ".join(conds)}')
    print('骨格と特徴量を計算します（cache/ に保存し、2回目からは使い回す）')
    items = load_dataset(cfg, groups, refresh=args.refresh)
    if len(items) < 5:
        raise SystemExit('ラベルのある動画が少なすぎます（annotation_csv と video_dirs を確かめてください）')
    print(f'動画 {len(items)} 本 / 単体認識モデルの窓 {cfg["char_window"]} フレーム（文字区間の長さの中央値）')

    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    out = config.RESULT_DIR / stamp
    out.mkdir(parents=True, exist_ok=True)
    rows, per_video, splits = [], [], []
    n_val = int(round(len(items) * args.val)) if args.val > 0 else 0
    all_train = n_val == 0
    if all_train and args.repeats > 1:
        print('すべて学習に使うとき（--val 0）は分け方が無いので、--repeats は 1 回にします')
        args.repeats = 1
    for rep in range(args.repeats):
        seed = args.seed + rep
        order = np.random.default_rng(seed).permutation(len(items))
        va = [items[i] for i in order[:n_val]]
        tr = [items[i] for i in order[n_val:]]
        splits.append({'seed': seed, 'val': [it['name'] for it in va]})
        dur_tr = D.fit_durations([it['labels'] for it in tr])
        head = f'【{rep + 1}/{args.repeats} 回目（seed {seed}）】' if args.repeats > 1 else ''
        print(f'{head}学習 {len(tr)} 本 / ' + ('検証なし（スコアは学習に使った動画で出す）' if all_train else f'検証 {len(va)} 本') + '\n')
        for cond in conds:
            title = C.CONDITIONS[cond]['title']
            print(f'■ {title}（{cond}）')
            t0 = time.time()
            feat = Featurizer(C.CONDITIONS[cond]['groups']).fit(tr)
            Xtr, Xva = [feat.transform(it) for it in tr], [feat.transform(it) for it in va]
            if all_train:
                net, best_ep = train_model(Xtr, [it['labels'] for it in tr], epochs=args.epochs, lr=args.lr,
                                           seed=seed, log=print)
                sm, df = evaluate(tr, [predict(net, x) for x in Xtr], dur_tr)      # 学習データでのスコア
            else:
                net, best_ep = train_model(Xtr, [it['labels'] for it in tr], Xva, [it['labels'] for it in va],
                                           epochs=args.epochs, lr=args.lr, seed=seed, log=print)
                sm, df = evaluate(va, [predict(net, x) for x in Xva], dur_tr)
            r = {'repeat': rep + 1, 'seed': seed, 'condition': cond, 'title': title, 'dims': len(feat.names),
                 'best_epoch': best_ep, **sm, 'sec': round(time.time() - t0, 1)}
            rows.append(r)
            df.insert(0, 'condition', cond)
            df.insert(0, 'repeat', rep + 1)
            per_video.append(df)
            print('   ' + '  '.join(f'{k} {r[k]:.3f}' for k in SHOW))
            if rep > 0:
                print()
                continue
            dur, model_items = dur_tr, tr
            if args.final and not all_train:
                feat = Featurizer(C.CONDITIONS[cond]['groups']).fit(items)
                net, _ = train_model([feat.transform(it) for it in items], [it['labels'] for it in items],
                                     epochs=best_ep, lr=args.lr, seed=seed)
                dur, model_items = D.fit_durations([it['labels'] for it in items]), items
            p = seg_model.save(cond, net, feat, dur, cfg, {'trained_at': stamp, 'videos': len(model_items),
                                                           'val': {k: r[k] for k in SHOW}, 'score_on': 'train' if all_train else 'val',
                                                           'title': title})
            print(f'   保存: {p}\n')

    df = pd.DataFrame(rows)
    df.to_csv(out / 'runs.csv', index=False, encoding='utf-8-sig')
    pd.concat(per_video).to_csv(out / 'per_video.csv', index=False, encoding='utf-8-sig')
    metrics = SHOW + ['f1_遷移', 'f1_静止', 'f1_動作']
    agg = df.groupby('condition', sort=False)[metrics].agg(['mean', 'std'])
    agg.columns = [f'{m}_{s}' for m, s in agg.columns]
    agg.insert(0, 'dims', df.groupby('condition', sort=False)['dims'].first())
    agg.to_csv(out / 'summary.csv', encoding='utf-8-sig')
    (out / 'settings.json').write_text(json.dumps({'args': vars(args), 'splits': splits}, ensure_ascii=False, indent=1))
    many = args.repeats > 1
    where = '学習に使った動画（学習データでのスコア）' if all_train else '検証の動画'
    print(f'=== {where}での結果（{args.repeats} 回の平均' + (' ± 標準偏差' if many else '') + '）===')
    show = pd.DataFrame({'dims': agg['dims']})
    for m in SHOW:
        show[m] = [f'{a:.3f}' + (f'±{b:.3f}' if many else '') for a, b in zip(agg[f'{m}_mean'], agg[f'{m}_std'].fillna(0))]
    print(show.to_string())
    print(f'\n保存: {out}')


if __name__ == '__main__':
    main()
