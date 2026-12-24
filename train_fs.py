# -*- coding: utf-8 -*-
"""
文章の中の「指文字／それ以外」を見分けるモデル（fs_model.py）を学習する

既定（--folds 0）：すべてを学習に使う。検証は 手話指文字動画実験001 を実験記録アプリの /sentence で動画を見て行う。
  出すスコアは学習に使った動画でのもので、学習が進んでいるかの確認（実験の結果ではない）。
交差検証（--folds 5 など）：文章映像を --folds 個の組に分け、1組ずつ「その組を学習に使わないモデル」で
      見分けて比べる（交差検証。指文字の単語の動画・単体文字などはどの組でも学習に使う）。
      評価に使うのは自分で付けた文章映像だけ（自動で「指文字なし」にした映像は学習には使うが評価には使わない）。
      比べるもの：学習したモデル（条件ごと）と、学習なしの「左手＋指文字らしさ」（sentence.py の3状態HMM）
指標（文章映像ごと → 全体）
  frame_p / frame_r / frame_f1   フレームごとの指文字の 適合率・再現率・F1
  word_recall                    正解の指文字の区間のうち、見つけた区間と重なったものの割合（見落としの少なさ）
  region_precision               見つけた区間のうち、正解の区間と重なったものの割合（普通の手話を指文字としない度合い）
最後に、すべての文章映像で学習し直したモデルを models/fs/<条件>.pt に保存する（sentence.py の条件 s_fsmodel3class が使う）

使い方
  python train_fs.py                         # f1_BML・f2_BMLP・f3_BMLP_LH
  python train_fs.py --conditions f2_BMLP --folds 5 --epochs 20
  python train_fs.py --no-auto               # 自動で「指文字なし」にした映像を学習に使わない
"""
import argparse
import json
import math
from datetime import datetime

import numpy as np
import pandas as pd

import config
import fs_model as F
import landmarks as LM
import seg_features as SF
from seg_data import predict, runs, train_model


def overlaps(a, b):
    return a[0] < b[1] and b[0] < a[1]


def scores(y, pred):
    m = y >= 0
    y, pred = y[m], pred[m]
    tp = int(((y == 1) & pred).sum())
    p = tp / max(1, int(pred.sum()))
    r = tp / max(1, int((y == 1).sum()))
    gt, pr = runs(y == 1), runs(pred)
    return {'tp': tp, 'n_pred': int(pred.sum()), 'n_true': int((y == 1).sum()),
            'gt_regions': len(gt), 'gt_found': sum(any(overlaps(g, q) for q in pr) for g in gt),
            'pred_regions': len(pr), 'pred_hit': sum(any(overlaps(q, g) for g in gt) for q in pr),
            'frame_p': p, 'frame_r': r, 'frame_f1': 2 * p * r / max(EPS, p + r)}


EPS = 1e-9


def total(rows):
    """文章映像ごとの数を足して全体の指標にする"""
    tp, npred, ntrue = sum(r['tp'] for r in rows), sum(r['n_pred'] for r in rows), sum(r['n_true'] for r in rows)
    p, r = tp / max(1, npred), tp / max(1, ntrue)
    g, gf = sum(x['gt_regions'] for x in rows), sum(x['gt_found'] for x in rows)
    q, qh = sum(x['pred_regions'] for x in rows), sum(x['pred_hit'] for x in rows)
    return {'videos': len(rows), 'frame_p': round(p, 3), 'frame_r': round(r, 3), 'frame_f1': round(2 * p * r / max(EPS, p + r), 3),
            'word_recall': round(gf / g, 3) if g else None, 'region_precision': round(qh / q, 3) if q else None,
            'gt_regions': g, 'pred_regions': q}


def baseline(item, cfg, seg_cond):
    """学習なし：左手＋指文字らしさの3状態HMM（sentence.py と同じ）"""
    import sentence as S
    gmm, _ = S.location_gmm(seg_cond)
    raw = LM.load(item['path'], cfg)
    X, n = SF.compute(raw, cfg, ['B4'], key=LM.video_key(item['path'], cfg))['B4']
    Z = X[:, [n.index('loc_x'), n.index('loc_y')]]
    ok = np.isfinite(Z).all(1)
    like = np.full(len(Z), np.nan)
    if ok.any():
        like[ok] = gmm.score_samples(Z[ok])
    _, is_fs, _, _ = S.lh_regions(like, S.left_features(raw, cfg))
    return is_fs[:len(item['y'])]


def show(cfg, include_auto=True):
    """学習に使う動画のフォルダ・正解のファイルと、見つかった本数"""
    from collections import Counter
    from pathlib import Path
    ok = lambda p: '✓' if p and Path(p).expanduser().exists() else '✗ 見つかりません'
    print('■ 文章映像（付けた指文字の区間＝指文字、それ以外はすべて「それ以外」）')
    ap = F.sentence_annotation_path(cfg)
    print(f'  区間のファイル: {ap or "（見つかりません：config.json の sentence_annotation）"}')
    if ap:
        dirs = F.sentence_dirs(ap)
        for name, path in dirs.items():
            print(f'  映像のフォルダ: {path}  {ok(path)}（呼び名 {name}）')
        if not dirs:
            print('  映像のフォルダ: （見つかりません：アノテーションの画面の ⚙設定で保存してください）')
        data = json.loads(ap.read_text(encoding='utf-8'))
        names = Counter(v.partition('/')[0] for v, d in data.items() if d.get('done'))
        for name, n in names.items():
            if name not in dirs:
                print(f'  ✗ 呼び名「{name}」の映像 {n} 本：フォルダが分かりません（アノテーションの ⚙設定と合っていない）')
        items = F.sentence_items(cfg, include_auto)
        all_items = F.all_sentence_items(cfg, include_auto)
        held = [i for i in all_items if i['split'] == 'eval']
        ev_items = [i for i in all_items if F.in_eval_dirs(i['path'], cfg)]
        if ev_items:                                             # 検証用のフォルダの映像の 学習／検証 の一覧
            import csv
            out = Path(__file__).resolve().parent / 'results' / 'fs_split.csv'
            out.parent.mkdir(exist_ok=True)
            with open(out, 'w', encoding='utf-8-sig', newline='') as f:
                w = csv.writer(f)
                w.writerow(['split', 'name', 'path', '自動で指文字なし'])
                for i in sorted(ev_items, key=lambda i: (i['split'] != 'eval', str(i['path']))):
                    w.writerow(['検証に残す' if i['split'] == 'eval' else '学習に回す', i['name'], i['path'], 'はい' if i['auto'] else ''])
            print(f'  検証用のフォルダの映像の 学習／検証 の一覧: {out}')
        done = [v for v, d in data.items() if d.get('done')]
        miss = len(done) - len(items) - len(held)
        print(f'  完了 {len(done)} 本 → 学習に使う {len(items)} 本'
              f'（自分で付けた {sum(1 for i in items if not i["auto"])} 本・自動で指文字なし {sum(1 for i in items if i["auto"])} 本）'
              f'・検証に残す {len(held)} 本'
              + (f'　映像が見つからない {miss} 本' if miss > 0 and include_auto else ''))
        for name, n in Counter(i['name'].partition('/')[0] for i in items).items():
            print(f'    {name}: {n} 本')
        al = F.all_sentence_items(cfg, include_auto)
        ev = [i for i in al if F.in_eval_dirs(i['path'], cfg)]
        if ev:
            print(f'  検証用のフォルダの映像 {len(ev)} 本：学習に回す {sum(1 for i in ev if i["split"] == "train")} 本・'
                  f'検証に残す {sum(1 for i in ev if i["split"] == "eval")} 本（fs_eval_train_ratio {cfg.get("fs_eval_train_ratio", 0.3)}）')
        for d in cfg.get('fs_eval_sentence_dirs') or []:
            print(f'  検証用のフォルダ: {d}  {ok(d)}')
    print('■ 指文字の単語の動画（3クラスの正解）')
    print(f'  正解のファイル: {cfg.get("annotation_csv")}  {ok(cfg.get("annotation_csv"))}')
    for d in cfg.get('video_dirs') or []:
        print(f'  動画のフォルダ: {d}  {ok(d)}')
    if cfg.get('annotation_csv') and Path(cfg['annotation_csv']).expanduser().exists():
        un = F.unlabeled_word_videos(cfg)
        print(f'  3クラスの正解がある {len(F.word_items(cfg))} 本を使う')
        print(f'  正解が無い {len(un)} 本' + ('も、3クラスのモデルで仮の正解を作って使う（fs_word_pseudo）' if cfg.get('fs_word_pseudo', True) and un else
                                          '' if not un else 'は使わない（fs_word_pseudo: false）'))
    print('■ 指文字の単語の動画（正解なし。3クラスのモデルで仮の正解を作る。config.json の fs_word_dirs）')
    if not cfg.get('fs_word_dirs'):
        print('  （未設定）')
    for d in cfg.get('fs_word_dirs') or []:
        n = sum(1 for p in Path(d).expanduser().rglob('*') if p.suffix.lower() in config.VIDEO_EXTS) if Path(d).expanduser().is_dir() else 0
        print(f'  動画のフォルダ: {d}  {ok(d)}  {n} 本')
    print('■ 単体指文字の学習の動画（正解なし。3クラスのモデルで仮の正解を作る。config.json の fs_extra_dirs）')
    extra = cfg.get('fs_extra_dirs') or []
    if not extra:
        print('  （未設定）')
    for d in extra:
        n = sum(1 for p in Path(d).expanduser().rglob('*') if p.suffix.lower() in config.VIDEO_EXTS) if Path(d).expanduser().is_dir() else 0
        print(f'  動画のフォルダ: {d}  {ok(d)}  {n} 本')
    print('■ 学習に使わないフォルダ（評価用）')
    for d in cfg.get('eval_dirs') or []:
        print(f'  {d.get("path") if isinstance(d, dict) else d}')


def augment(Xs, ys, sents, feat, reps, groups, seed=0):
    """
    文章映像を reps 回ぶん学習に入れる（長くて本数が少ないので多めに見る）。
    左手の特徴量を使う条件では、足した分の約3割を「左手が見えない」状態にする（左手が無い＝指文字 と覚えないように）
    """
    rng = np.random.default_rng(seed)
    use_left = bool(set(groups) & SF.LEFT_GROUPS)
    for _ in range(reps - 1):
        for s in sents:
            it = F.blank_left(s) if use_left and rng.random() < 0.3 else s
            Xs.append(feat.transform(it))
            ys.append(s['y'])
    return Xs, ys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conditions', default='suite', help='suite（既定）＝基本＋1つずつ足す＋全部 の組み合わせ（k_*・x_*）。カンマ区切りで指定も')
    ap.add_argument('--no-speed', action='store_true', help='ゆっくりな単語を速くした写しを足さない')
    ap.add_argument('--folds', type=int, default=0, help='0（既定）＝交差検証をしないで全部学習に使う。2以上で交差検証')
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--no-auto', action='store_true', help='自動で「指文字なし」にした映像を学習に使わない')
    ap.add_argument('--no-final', action='store_true', help='すべての文章映像で学習し直して保存するのをやめる')
    ap.add_argument('--config', default=None)
    ap.add_argument('--show', action='store_true', help='学習に使うフォルダ・ファイルと本数を出すだけ（学習しない）')
    args = ap.parse_args()
    cfg = config.load(args.config)
    if args.show:
        show(cfg, not args.no_auto)
        return
    seg_cond = F.seg_model_for_p(cfg)
    conds = F.SUITE if args.conditions == 'suite' else [c.strip() for c in args.conditions.split(',') if c.strip()]
    unknown = [c for c in conds if c not in F.FS_CONDITIONS]
    if unknown:
        raise SystemExit(f'知らない条件: {unknown}（{list(F.FS_CONDITIONS)}）')
    print(f'3クラスのモデル（P と仮の正解に使う）: {seg_cond}')

    sent = F.sentence_items(cfg, include_auto=not args.no_auto)
    words = F.word_items(cfg)
    extra = F.extra_items(cfg, seg_cond)
    print(f'文章映像 {len(sent)} 本（うち自動で指文字なし {sum(1 for s in sent if s["auto"])} 本）/ 指文字の単語 {len(words)} 本'
          f' / 仮の正解：単体指文字 {sum(1 for e in extra if e["source"] == "single")} 本・正解の無い単語 {sum(1 for e in extra if e["source"] == "word_pseudo")} 本'
          f'・高速など {sum(1 for e in extra if e["source"] == "word_fast")} 本')
    if not sent:
        ap_ = F.sentence_annotation_path(cfg)
        raise SystemExit('文章のアノテーションのファイルが見つかりません（config.json の sentence_annotation に sentence_fs.json の場所を書く）'
                         if ap_ is None else f'{ap_} に完了した映像が無いか、映像のフォルダが見つかりません（python train_fs.py --show で確かめる）')

    out_dir = config.RESULT_DIR / f'fs_{datetime.now():%Y%m%d_%H%M%S}'
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    manual = [i for i, s in enumerate(sent) if not s['auto']]
    nf = max(1, args.folds)                                           # 0＝交差検証なし（組に分けない）
    fold_of = {i: k % nf for k, i in enumerate(rng.permutation(manual))}
    auto_idx = [i for i, s in enumerate(sent) if s['auto']]
    for k, i in enumerate(rng.permutation(auto_idx)):
        fold_of[i] = k % nf                                   # 自動の映像も組に分ける（学習の量をそろえる）

    summary, per_video = [], []
    base_rows = []
    failed = []
    for cond in conds:
        try:
            groups = F.FS_CONDITIONS[cond]['groups']
            print(f'\n■ {F.FS_CONDITIONS[cond]["title"]}（{cond}）  特徴量を用意しています')
            S_ = F.attach_feats([dict(s) for s in sent], cfg, groups, seg_cond)
            W_ = F.attach_feats([dict(w) for w in words], cfg, groups, seg_cond)
            E_ = F.attach_feats([dict(e) for e in extra], cfg, groups, seg_cond)
            if not args.no_speed:
                E_ = E_ + F.speed_augment(W_, cfg, groups, seg_cond)
            name_to_fold = {sent[i]['name']: f for i, f in fold_of.items()}
            rows = []
            for f in range(args.folds if args.folds >= 2 else 0):
                test = [s for s in S_ if name_to_fold.get(s['name']) == f and not s['auto']]
                if not test:
                    continue
                train_s = [s for s in S_ if name_to_fold.get(s['name']) != f]
                items = train_s + W_ + E_
                reps = max(1, math.ceil(len(W_ + E_) / max(1, 2 * len(train_s))))   # 文章映像（長い）を多めに見る
                feat = F.FSFeaturizer(groups).fit(items)
                Xs, ys = [feat.transform(it) for it in items], [it['y'] for it in items]
                Xs, ys = augment(Xs, ys, train_s, feat, reps, groups)
                print(f'  組 {f + 1}/{args.folds}: 学習 文章 {len(train_s)}×{reps} ＋ 単語など {len(W_ + E_)} / 評価 文章 {len(test)}')
                net, _ = train_model(Xs, ys, epochs=args.epochs, n_classes=2, log=print)
                params = F.hmm_params(items)
                for s in test:
                    prob = predict(net, feat.transform(s))
                    pred = F.decode(prob, params)
                    sc = scores(s['y'], pred)
                    rows.append(sc)
                    per_video.append({'condition': cond, 'video': s['name'], 'fold': f + 1,
                                      **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc.items()}})
                    if cond == conds[0]:                                   # 学習なしの比べる相手（1回だけ）
                        try:
                            b = scores(s['y'], baseline(s, cfg, seg_cond))
                            base_rows.append(b)
                            per_video.append({'condition': 'baseline_lh', 'video': s['name'], 'fold': f + 1,
                                              **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items()}})
                        except Exception as e:
                            print(f'    学習なしの比較に失敗: {s["name"]}: {e}')
            t = total(rows) if rows else {}
            if rows:
                summary.append({'condition': cond, 'title': F.FS_CONDITIONS[cond]['title'], 'data': '交差検証', **t})
                print(f'  → 交差検証  F1 {t["frame_f1"]}（適合率 {t["frame_p"]}・再現率 {t["frame_r"]}）'
                      f'  区間の再現率 {t["word_recall"]}  区間の適合率 {t["region_precision"]}')
            if not args.no_final:
                items = S_ + W_ + E_
                reps = max(1, math.ceil(len(W_ + E_) / max(1, 2 * len(S_))))
                feat = F.FSFeaturizer(groups).fit(items)
                Xs, ys = [feat.transform(it) for it in items], [it['y'] for it in items]
                Xs, ys = augment(Xs, ys, S_, feat, reps, groups)
                print(f'  学習 文章 {len(S_)}×{reps} ＋ 単語など {len(W_ + E_)}（すべて学習に使う。検証は 手話指文字動画実験001 を動画で見て行う）')
                net, _ = train_model(Xs, ys, epochs=args.epochs, n_classes=2, log=print)
                params = F.hmm_params(items)
                # 学習が進んでいるかの確認：学習に使った動画でのスコア（実験の結果ではない）
                for label, its in (('学習データ：自分で区間を付けた文章映像', [x for x in S_ if not x['auto']]),
                                   ('学習データ：自動で指文字なしの文章映像', [x for x in S_ if x['auto']]),
                                   ('学習データ：指文字の単語（3クラスの正解）', W_)):
                    if not its:
                        continue
                    rs = []
                    for it in its:
                        sc = scores(it['y'], F.decode(predict(net, feat.transform(it)), params))
                        rs.append(sc)
                        if it['kind'] == 'sentence':
                            per_video.append({'condition': cond, 'video': it['name'], 'data': label,
                                              **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in sc.items()}})
                    tt = total(rs)
                    fs_frames = sum(r['n_pred'] for r in rs)
                    summary.append({'condition': cond, 'title': F.FS_CONDITIONS[cond]['title'], 'data': label, **tt,
                                    'pred_fs_frames': fs_frames})
                    print(f'  {label} {len(its)} 本：F1 {tt["frame_f1"]}（適合率 {tt["frame_p"]}・再現率 {tt["frame_r"]}）'
                          f'  区間の再現率 {tt["word_recall"]}  区間の適合率 {tt["region_precision"]}  指文字と判定したフレーム {fs_frames}')
                p = F.save(cond, net, feat, params, cfg, seg_cond,
                           {'sentences': len(S_), 'words': len(W_), 'extra': len(E_), 'epochs': args.epochs, 'cv': t},
                           train_videos=[x['path'] for x in S_])
                print(f'  保存: {p}')
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f'  ✗ {cond} は失敗したので次の条件へ進みます: {e}')
            failed.append(cond)
    if failed:
        print(f'\n失敗した条件: {failed}')

    if base_rows:
        t = total(base_rows)
        summary.append({'condition': 'baseline_lh', 'title': '学習なし：左手＋指文字らしさ（3状態HMM）', 'data': '交差検証', **t})
        print(f'\n■ 学習なし（左手＋指文字らしさ）  F1 {t["frame_f1"]}  区間の再現率 {t["word_recall"]}  区間の適合率 {t["region_precision"]}')
    pd.DataFrame(summary).to_csv(out_dir / 'summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(per_video).to_csv(out_dir / 'per_video.csv', index=False, encoding='utf-8-sig')
    (out_dir / 'settings.json').write_text(json.dumps({**vars(args), 'seg_cond': seg_cond}, ensure_ascii=False, indent=2))
    print(f'\n結果: {out_dir}')
    if summary:
        print(pd.DataFrame(summary)[['condition', 'data', 'frame_p', 'frame_r', 'frame_f1', 'word_recall', 'region_precision', 'videos']].to_string(index=False))


if __name__ == '__main__':
    main()
