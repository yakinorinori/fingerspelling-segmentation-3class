# -*- coding: utf-8 -*-
"""
評価用の動画を、条件ごとのモデルで文字区間に分け、遷移区間で切って1文字ずつの動画にする

使い方:
  python segment.py --dir 評価用のフォルダ                 # 学習済みのすべての条件（models/*.pt）と既存手法（legacy.py）
  python segment.py --dir 評価用のフォルダ --conditions c1,c5
  （評価ツール app.py からも、開いた動画を同じ関数で切る）

出力: results/segments/<条件>/<動画名>.json（文字区間・速さ・フレームごとの確率）
      results/clips/<条件>/<動画名>/01.mp4, 02.mp4, …（ブラウザで再生できる H.264）
"""
import argparse
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

import char_recognize as CR
import config
import landmarks as LM
import legacy
import seg_model

SEG_DIR = config.RESULT_DIR / 'segments'
CLIP_DIR = config.RESULT_DIR / 'clips'


def ffmpeg_exe():
    exe = shutil.which('ffmpeg')
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def cut_clips(video, segs, fps, out_dir):
    """文字区間 [開始, 終了) ごとに動画を書き出す（ffmpeg があれば H.264、無ければ OpenCV の mp4v）"""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob('*.mp4'):
        old.unlink()
    exe = ffmpeg_exe()
    paths = []
    for i, (a, b) in enumerate(segs):
        p = out_dir / f'{i + 1:02d}.mp4'
        if exe:
            # フレーム番号で選ぶ（秒で切るより正確）
            subprocess.run([exe, '-v', 'error', '-y', '-i', str(video), '-vf',
                            f'select=between(n\\,{a}\\,{b - 1}),setpts=N/FRAME_RATE/TB,scale=trunc(iw/2)*2:trunc(ih/2)*2',
                            '-an', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                            '-movflags', '+faststart', str(p)], check=True)
        else:
            cap = cv2.VideoCapture(str(video))
            size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, a)
            wr = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), fps, size)
            for _ in range(b - a):
                ok, f = cap.read()
                if not ok:
                    break
                wr.write(f)
            wr.release()
            cap.release()
        paths.append(p)
    return paths


def seg_path(cond, video):
    return SEG_DIR / cond / f'{LM.file_key(video)}.json'           # フォルダが違う同じ名前の動画を分ける


def run(video, cond, cfg=None, force=False):
    """1本 × 1条件。結果は保存して使い回す（モデルか動画が新しくなったら作り直す）"""
    video = Path(video)
    cfg = cfg or config.load()
    sp = seg_path(cond, video)
    old = cond in legacy.LEGACY
    mp = legacy.model_file(cond, cfg) if old else seg_model.model_path(cond)
    if sp.exists() and not force and sp.stat().st_mtime > max(mp.stat().st_mtime, video.stat().st_mtime):
        out = json.loads(sp.read_text(encoding='utf-8'))
        return add_recognition(out, video, cfg, sp)
    if old:                                   # 既存手法：遷移らしさを probs の1列目に入れる（タイムラインの線）
        r = legacy.segment_video(video, cond, cfg)
        # 列は新しい手法とそろえる（0 遷移らしさ・1 静止・2 動作）。既存3クラスのラベルは 0 静止 / 1 動作 / 2 遷移
        lab = np.asarray(r.get('labels', [2] * len(r['gap'])))
        r['probs'] = np.stack([np.asarray(r['gap'], float), lab == 0, lab == 1], 1).astype(float)
        r['scale'] = None
    else:
        r = seg_model.segment_video(video, cond, cfg)
    clips = cut_clips(video, r['segments'], r['fps'], CLIP_DIR / cond / LM.file_key(video))
    out = {'video': str(video), 'condition': cond, 'frames': r['frames'], 'fps': r['fps'], 'segments': r['segments'],
           'scale': r['scale'], 'clips': [p.name for p in clips], 'probs': np.round(r['probs'], 3).tolist()}
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return add_recognition(out, video, cfg, sp)


def _rec_tag(cfg):
    tags = []
    for k, _ in CR.MODELS.values():
        p = Path(cfg.get(k) or '').expanduser()
        tags.append(f'{p}|{p.stat().st_mtime}' if cfg.get(k) and p.exists() else 'none')
    return '|'.join(tags)


def is_done(video, cond, cfg=None):
    """切った結果が保存してあり、モデル・動画より新しく、認識も今のモデルで済んでいるか（run を呼ばずに確かめる）"""
    video = Path(video)
    cfg = cfg or config.load()
    sp = seg_path(cond, video)
    if not sp.exists():
        return False
    try:
        mp = legacy.model_file(cond, cfg) if cond in legacy.LEGACY else seg_model.model_path(cond)
        if sp.stat().st_mtime <= max(mp.stat().st_mtime, video.stat().st_mtime):
            return False
    except (OSError, RuntimeError, KeyError):
        return False
    if not CR.available(cfg):
        return True
    try:
        out = json.loads(sp.read_text(encoding='utf-8'))
    except ValueError:
        return False
    return bool(out.get('recognized')) and out.get('recognized_tag') == _rec_tag(cfg)


def add_recognition(out, video, cfg, sp):
    """切った区間ごとに単体指文字の3モデルで認識して保存する（モデルが変わったら認識し直す）"""
    if not CR.available(cfg):
        out.setdefault('recognized', None)
        return out
    tag = _rec_tag(cfg)
    if out.get('recognized') and out.get('recognized_tag') == tag:
        return out
    raw = LM.load(video, cfg)
    cfg = dict(cfg)
    cfg.setdefault('char_window', 15)
    out['recognized'] = CR.recognize_segments(raw, cfg, out['segments'])
    out['recognized_tag'] = tag
    sp.write_text(json.dumps(out, ensure_ascii=False), encoding='utf-8')
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('videos', nargs='*')
    ap.add_argument('--dir', default='')
    ap.add_argument('--conditions', default='', help='既定は学習済みのすべての条件')
    ap.add_argument('--config', default=None)
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    cfg = config.load(args.config)
    videos = [Path(v) for v in args.videos]
    dirs = [args.dir] if args.dir else ([] if videos else cfg['eval_dirs'])
    videos += sorted(LM.index_videos(dirs).values())
    if not videos:
        raise SystemExit('動画を指定してください（--dir か、config.json の eval_dirs）')
    conds = [c.strip() for c in args.conditions.split(',') if c.strip()] or seg_model.all_conditions(cfg)
    for v in videos:
        for c in conds:
            r = run(v, c, cfg, args.force)
            rec = r.get('recognized') or {}
            words = '  '.join(f'{CR.MODELS[m][1]}「{"".join(x[0] for x in rec[m])}」' for m in CR.MODELS if m in rec)
            print(f'{v.name} [{c}]: {len(r["segments"])} 本に切った  {r["segments"]}  {words}')


if __name__ == '__main__':
    main()
