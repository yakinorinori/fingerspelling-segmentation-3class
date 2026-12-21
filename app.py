# -*- coding: utf-8 -*-
"""
評価ツール：評価用の動画を条件ごとのモデルで切り、切り出した動画を見て「正しく切れたか」を判定して記録する

  python app.py            → http://localhost:5010
  python app.py --password パスワードを決める（外から使うとき。決めると、ログインしないと開けない）
  ./remote.sh              外出先の iPhone から使う：評価ツール＋Cloudflare Tunnel を起動して URL を出す

判定（条件ごと・動画ごと）
  1 正しく切れた    切り出した動画のそれぞれに、指文字が1文字ずつ入っている
  2 多く切れた      1文字が2本以上に分かれた（切れ目が多い）
  3 切れていない    2文字以上が1本に入っている（切れ目が足りない）
  4 ずれた          本数は合っているが、切れ目の位置がずれて文字が欠けたり隣の文字が入ったりしている
記録: results/eval/judgments.csv（動画・条件ごとに1行。判定し直すと上書き）
"""
import csv
import unicodedata
import hashlib
import json
import subprocess
import threading
from datetime import datetime
from pathlib import Path

import cv2
from flask import Flask, jsonify, render_template, request, send_file

import char_recognize as CR
import config
import landmarks as LM
import seg_model
import legacy
import segment as SG

app = Flask(__name__)


# ---------------------------------------------------------------- パスワード（外から使うとき）
def _secret_key():
    p = config.RESULT_DIR / '.secret_key'
    if not p.exists():
        import secrets
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(secrets.token_hex(32))
    return p.read_text().strip()


app.secret_key = _secret_key()
app.config.update(PERMANENT_SESSION_LIFETIME=60 * 60 * 24 * 30, SESSION_COOKIE_SAMESITE='Lax')
_fails = {}                      # IP → 失敗した時刻のリスト（続けて間違えたら少し待たせる）


def _client_ip():
    return request.headers.get('CF-Connecting-IP') or request.remote_addr or ''


@app.before_request
def _require_login():
    from flask import redirect, session
    if not config.load().get('password_hash') or request.endpoint in ('login', 'static'):
        return None
    if session.get('ok'):
        return None
    if request.path.startswith('/api/'):
        return jsonify({'error': 'ログインしてください'}), 401
    return redirect('/login?next=' + request.full_path)


@app.route('/login', methods=['GET', 'POST'])
def login():
    import time
    from flask import redirect, session
    from werkzeug.security import check_password_hash
    msg = ''
    ip = _client_ip()
    now = time.time()
    _fails[ip] = [t for t in _fails.get(ip, []) if now - t < 600]
    if request.method == 'POST':
        if len(_fails[ip]) >= 5:
            msg = '続けて間違えたので、10分ほど待ってから入れてください'
        elif check_password_hash(config.load().get('password_hash', ''), request.form.get('password', '')):
            session.permanent = True
            session['ok'] = True
            nxt = request.args.get('next', '/')
            return redirect(nxt if nxt.startswith('/') and not nxt.startswith('//') else '/')
        else:
            _fails[ip].append(now)
            time.sleep(1)
            msg = 'パスワードが違います'
    return f'''<!DOCTYPE html><html lang="ja"><head><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>ログイン</title>
<style>body{{font-family:-apple-system,'Hiragino Sans',sans-serif;background:#f4f5f7;display:flex;justify-content:center;padding-top:18vh}}
form{{background:#fff;padding:24px;border-radius:12px;box-shadow:0 1px 4px rgba(0,0,0,.1);width:min(340px,90vw)}}
input,button{{font-size:17px;width:100%;padding:10px;margin-top:10px;border-radius:8px;border:1px solid #c9ced6;box-sizing:border-box}}
button{{background:#3d7be0;color:#fff;border-color:#3d7be0}}p{{color:#e53935;font-size:14px}}</style></head>
<body><form method="post"><b>✂️ 単語分割の評価</b><input type="password" name="password" placeholder="パスワード" autofocus
autocomplete="current-password"><button>ログイン</button><p>{msg}</p></form></body></html>'''


@app.route('/logout')
def logout():
    from flask import redirect, session
    session.clear()
    return redirect('/login')
EVAL_DIR = config.RESULT_DIR / 'eval'
JUDGE_CSV = EVAL_DIR / 'judgments.csv'
WORDS_CSV = EVAL_DIR / 'words.csv'
PLAYBACK_DIR = config.CACHE_DIR / 'playback'
JUDGMENTS = {'ok': '正しく切れた', 'over': '多く切れた', 'under': '切れていない', 'shift': 'ずれた'}
BROWSER_CODECS = {'avc1', 'h264', 'x264', 'hev1', 'hvc1', 'vp09', 'av01'}
run_lock = threading.Lock()
csv_lock = threading.Lock()


# ---------------------------------------------------------------- 評価用のフォルダ
def eval_dirs():
    """[{name, path}]（config.json の eval_dirs。文字列だけのときは名前をフォルダ名にする）"""
    out, used = [], set()
    for d in config.load().get('eval_dirs', []):
        if isinstance(d, str):
            d = {'name': Path(d).name, 'path': d}
        name = d.get('name') or Path(d['path']).name
        while name in used:
            name += '_'
        used.add(name)
        out.append({'name': name, 'path': d['path']})
    return out


def list_videos():
    out = []
    for d in eval_dirs():
        root = Path(d['path']).expanduser()
        if not root.is_dir():
            continue
        for p in sorted(root.rglob('*')):
            if p.suffix.lower() in config.VIDEO_EXTS and not p.name.startswith('.') and '_labeled' not in p.stem:
                out.append((f"{d['name']}/{p.relative_to(root).as_posix()}", p, d['name']))
    return out


def resolve(video_id):
    name, _, rel = str(video_id).partition('/')
    for d in eval_dirs():
        if d['name'] == name:
            root = Path(d['path']).expanduser().resolve()
            p = (root / rel).resolve()
            if p.is_file() and root in p.parents:
                return p
    return None


# ---------------------------------------------------------------- 判定の記録
def read_judgments():
    if not JUDGE_CSV.exists():
        return {}
    with open(JUDGE_CSV, encoding='utf-8-sig') as f:
        return {(r['video'], r['condition']): r for r in csv.DictReader(f)}


def write_judgment(row):
    with csv_lock:
        rows = read_judgments()
        rows[(row['video'], row['condition'])] = row
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        cols = ['video', 'condition', 'judgment', 'judgment_name', 'clips', 'note', 'judged_at', 'auto']
        with open(JUDGE_CSV, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in sorted(rows.values(), key=lambda r: (r['video'], r['condition'])):
                w.writerow({k: r.get(k, '') for k in cols})


def delete_judgment(video, cond):
    with csv_lock:
        rows = read_judgments()
    if rows.pop((video, cond), None) is not None:
        with csv_lock:
            cols = ['video', 'condition', 'judgment', 'judgment_name', 'clips', 'note', 'judged_at', 'auto']
            with open(JUDGE_CSV, 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in sorted(rows.values(), key=lambda r: (r['video'], r['condition'])):
                    w.writerow({k: r.get(k, '') for k in cols})


def word_read(auto):
    """正解の単語と同じ単語が読み取れているか（統一モデルか既存のどちらかで、検出した文字が全て正しい＝全文字 ○）"""
    return bool(auto) and any(m and m.get('all_ok') for m in auto['models'].values())


def auto_cut_judgment(vid, cond, auto, n_clips, current=None):
    """
    正解の単語と同じ単語が読み取れていれば、切り方を自動で「正しく切れた」にする（自分で判定したものは変えない）。
    自動で付けた判定は、正解の単語を直して読み取れなくなったら消す。→ その動画・条件の判定
    """
    if current is not None and current.get('auto') != '1':
        return current                                   # 自分で付けた判定はそのまま
    if word_read(auto):
        if current is None:
            current = {'video': vid, 'condition': cond, 'judgment': 'ok', 'judgment_name': JUDGMENTS['ok'],
                       'clips': n_clips, 'note': '自動：正解の単語と同じ単語が読み取れた',
                       'judged_at': datetime.now().isoformat(timespec='seconds'), 'auto': '1'}
            write_judgment(current)
        return current
    if current is not None:                              # 自動の判定だったが、読み取れなくなった
        delete_judgment(vid, cond)
    return None


# ---------------------------------------------------------------- 正解の単語（動画ごとに1つ。繰り返す動画でも1つ）
def read_words():
    if not WORDS_CSV.exists():
        return {}
    with open(WORDS_CSV, encoding='utf-8-sig') as f:
        return {r['video']: r['word'] for r in csv.DictReader(f) if r.get('word')}


def write_word(video, word):
    with csv_lock:
        words = read_words()
        if word:
            words[video] = word
        else:
            words.pop(video, None)
        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        with open(WORDS_CSV, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(['video', 'word'])
            for k in sorted(words):
                w.writerow([k, words[k]])


# ---------------------------------------------------------------- 再生用の変換
def playable(path):
    cap = cv2.VideoCapture(str(path))
    code = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, 'little').decode('ascii', 'replace').strip('\x00 ').lower()
    cap.release()
    if code in BROWSER_CODECS:
        return path
    st = path.stat()
    out = PLAYBACK_DIR / (hashlib.md5(f'{path}|{st.st_size}|{st.st_mtime}'.encode()).hexdigest() + '.mp4')
    if out.exists():
        return out
    exe = SG.ffmpeg_exe()
    if exe is None:
        return path
    PLAYBACK_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp.mp4')
    r = subprocess.run([exe, '-v', 'error', '-y', '-i', str(path), '-an', '-c:v', 'libx264', '-preset', 'veryfast',
                        '-crf', '20', '-pix_fmt', 'yuv420p', '-vf', 'scale=trunc(iw/2)*2:trunc(ih/2)*2',
                        '-movflags', '+faststart', str(tmp)])
    if r.returncode == 0:
        tmp.replace(out)
        return out
    return path


# ---------------------------------------------------------------- 画面と API
@app.route('/')
def index():
    return render_template('index.html', judgments=JUDGMENTS, judgment_keys=list(JUDGMENTS),
                           models=CR.COMPARE, all_models={m: v[1] for m, v in CR.MODELS.items()})


@app.route('/api/settings', methods=['GET', 'PUT'])
def api_settings():
    if request.method == 'PUT':
        dirs = [{'name': d.get('name', '').strip() or Path(d['path']).name, 'path': d['path'].strip()}
                for d in (request.json or {}).get('eval_dirs', []) if d.get('path', '').strip()]
        upd = {'eval_dirs': dirs}
        if 'tracker_db' in (request.json or {}):
            upd['tracker_db'] = str(request.json['tracker_db']).strip()
        config.save(upd)
        prefetch.poke()                          # フォルダが変わったら見直す
    dirs = eval_dirs()
    db = config.load().get('tracker_db', '')
    return jsonify({'eval_dirs': dirs, 'ok': [Path(d['path']).expanduser().is_dir() for d in dirs],
                    'tracker_db': db, 'tracker_ok': bool(db) and Path(db).expanduser().is_file()})


@app.route('/api/conditions')
def api_conditions():
    out = []
    for c in seg_model.all_conditions():
        info = {} if c.startswith('old_') else seg_model.load(c)['info']
        out.append({'key': c, 'title': seg_model.title_of(c), 'val': info.get('val'), 'trained_at': info.get('trained_at')})
    return jsonify(out)


@app.route('/api/videos')
def api_videos():
    j = read_judgments()
    words = read_words()
    conds = seg_model.all_conditions()
    out = []
    for vid, p, folder in list_videos():
        done = [c for c in conds if (vid, c) in j]
        out.append({'id': vid, 'name': p.name, 'folder': folder, 'judged': len(done), 'conditions': len(conds),
                    'word': words.get(vid, ''), 'candidate': CR.candidate_word(vid)})
    return jsonify({'videos': out, 'folders': [d['name'] for d in eval_dirs()]})


@app.route('/api/segment', methods=['POST'])
def api_segment():
    """動画1本 × 条件1つを切る（保存してあればすぐ返す）"""
    vid, cond = request.json.get('video'), request.json.get('condition')
    path = resolve(vid)
    if path is None or cond not in seg_model.all_conditions():
        return jsonify({'error': '動画か条件が見つかりません'}), 404
    try:
        with run_lock:
            r = SG.run(path, cond)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'{type(e).__name__}: {e}'}), 500
    stem = LM.file_key(path)                     # 切った動画のフォルダ名（フォルダが違う同じ名前の動画を分ける）
    auto = CR.auto_judge(r, read_words().get(vid, ''))
    j = auto_cut_judgment(vid, cond, auto, len(r['clips']), read_judgments().get((vid, cond)))
    rec = r.get('recognized')
    return jsonify({'condition': cond, 'frames': r['frames'], 'fps': r['fps'], 'segments': r['segments'],
                    'scale': r['scale'], 'clips': [f'/clip/{cond}/{stem}/{c}' for c in r['clips']],
                    'p_gap': [p[0] for p in r['probs']], 'judgment': j,
                    'recognized': {m: rec[m] for m in CR.MODELS if m in rec} if rec else None,
                    'top3': rec.get('top3') if rec else None,
                    'auto': auto})


# ---------------------------------------------------------------- 先に処理しておく（評価用のフォルダの動画を全条件で切り続ける）
class Prefetch:
    """
    評価用のフォルダの動画を、学習済みの全条件で先に切って・認識しておく（バックグラウンドで続ける）。
    いま開いている動画のすぐ後ろから順に処理する。1件（動画1本×条件1つ）ずつ run_lock を取るので、
    画面で開いた動画の処理は、待っても今の1件が終わるまで。全部終わったら少し待って、新しい動画・モデルが無いか見直す
    """
    def __init__(self):
        self.focus = None            # いま開いている動画
        self.paused = False
        self.state = {'running': False, 'done': 0, 'total': 0, 'current': '', 'errors': 0, 'last_error': ''}
        self.failed = {}             # 失敗した（動画・条件・モデルの目印）。同じ目印では繰り返さない
        self._thread = None
        self._wake = threading.Event()

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def poke(self):
        self._wake.set()

    def _order(self, vids):
        ids = [v for v, _, _ in vids]
        if self.focus in ids:                         # 開いている動画から後ろ → 前の順
            i = ids.index(self.focus)
            return vids[i:] + vids[:i]
        return vids

    def _sig(self, p, c, cfg, mtimes, tag):
        """済んだかどうかを覚えておく目印（動画・モデル・単体認識のモデルが変われば変わる）"""
        return (str(p), c, p.stat().st_mtime, mtimes[c], tag)

    def _loop(self):
        import time
        done_sigs = set()
        while True:
            if self.paused:
                self.state['running'] = False
                self._wake.wait(5)
                self._wake.clear()
                continue
            try:
                cfg = config.load()
                conds = seg_model.all_conditions(cfg)
                def mt(c):
                    try:
                        return (legacy.model_file(c, cfg) if c in legacy.LEGACY else seg_model.model_path(c)).stat().st_mtime
                    except (OSError, RuntimeError, KeyError):
                        return 0
                mtimes = {c: mt(c) for c in conds}
                tag = SG._rec_tag(cfg) if CR.available(cfg) else None
                focus = self.focus
                jobs = [(vid, p, c) for vid, p, _ in self._order(list_videos()) for c in conds]
                pending = []
                for vid, p, c in jobs:
                    sig = self._sig(p, c, cfg, mtimes, tag)
                    if sig in done_sigs:
                        continue
                    if SG.is_done(p, c, cfg):              # 前に処理したもの（ファイルを1回だけ見る）
                        done_sigs.add(sig)
                    elif self.failed.get(sig) is None:
                        pending.append((vid, p, c, sig))
                self.state.update(total=len(jobs), done=len(jobs) - len(pending) - len(self.failed), running=bool(pending))
                if not pending:                            # 全部済んだ → 少し待って、新しい動画・モデルが無いか見直す
                    self.state['current'] = ''
                    self._wake.wait(30)
                    self._wake.clear()
                    continue
                for vid, p, c, sig in pending:
                    if self.paused or self.focus != focus:  # 止めた・別の動画を開いた → 順番を作り直す
                        break
                    self.state['current'] = f'{vid} [{c}]'
                    try:
                        with run_lock:
                            SG.run(p, c, cfg)
                        done_sigs.add(sig)
                        self.state['done'] += 1
                    except Exception as e:                 # 1件の失敗で止めない（同じ動画・モデルでは繰り返さない）
                        self.failed[sig] = True
                        self.state['errors'] = len(self.failed)
                        self.state['last_error'] = f'{vid} [{c}] {type(e).__name__}: {e}'
                        print('先に処理: ' + self.state['last_error'])
                    if self._wake.is_set():                # 設定が変わった → 作り直す
                        self._wake.clear()
                        break
            except Exception as e:
                self.state['last_error'] = f'{type(e).__name__}: {e}'
                time.sleep(10)


prefetch = Prefetch()


@app.route('/api/prefetch', methods=['GET', 'POST'])
def api_prefetch():
    """先に処理する状況（POST で {focus: 開いた動画, paused: true/false}）"""
    if request.method == 'POST':
        d = request.json or {}
        if 'focus' in d:
            prefetch.focus = d['focus']
        if 'paused' in d:
            prefetch.paused = bool(d['paused'])
        prefetch.poke()
    prefetch.start()
    return jsonify({**prefetch.state, 'paused': prefetch.paused})


@app.route('/api/word', methods=['PUT'])
def api_word():
    """正解の単語を保存（空なら消す）"""
    d = request.json or {}
    if resolve(d.get('video')) is None:
        return jsonify({'error': '動画が見つかりません'}), 404
    word = unicodedata.normalize('NFC', str(d.get('word', ''))).replace(' ', '').replace('　', '')  # 小さい文字は判定のときに普通の文字にする
    write_word(d['video'], word)
    return jsonify({'ok': True, 'word': word})


@app.route('/api/judge', methods=['POST'])
def api_judge():
    d = request.json
    if d.get('judgment') not in JUDGMENTS:
        return jsonify({'error': '判定がありません'}), 400
    write_judgment({'video': d['video'], 'condition': d['condition'], 'judgment': d['judgment'],
                    'judgment_name': JUDGMENTS[d['judgment']], 'clips': d.get('clips', ''), 'note': d.get('note', ''),
                    'judged_at': datetime.now().isoformat(timespec='seconds'), 'auto': ''})
    return jsonify({'ok': True})


@app.route('/api/summary')
def api_summary():
    return jsonify(summary(request.args.get('folder', '')))


def summary(folder=''):
    """条件ごとの判定の数と割合（judgments.csv から）"""
    words = read_words()
    vids = [(vid, p) for vid, p, f in list_videos() if not folder or f == folder]
    # まだ開いていない動画も、切った結果と正解の単語があれば、読み取れているものを自動で「正しく切れた」にする
    j0 = read_judgments()
    for c in seg_model.all_conditions():
        for vid, p in vids:
            sp = SG.seg_path(c, p)
            if words.get(vid) and sp.exists():
                r = json.loads(sp.read_text(encoding='utf-8'))
                auto_cut_judgment(vid, c, CR.auto_judge(r, words[vid]), len(r.get('clips', [])), j0.get((vid, c)))
    j = read_judgments()
    ids = {vid for vid, _ in vids}
    out = []
    for c in seg_model.all_conditions():
        rows = [r for (v, cc), r in j.items() if cc == c and v in ids]
        n = len(rows)
        cnt = {k: sum(r['judgment'] == k for r in rows) for k in JUDGMENTS}
        # 自動の判定（正解の単語があり、切った結果が保存してある動画）
        autos = []
        for vid, p in vids:
            sp = SG.seg_path(c, p)
            if words.get(vid) and sp.exists():
                autos.append(CR.auto_judge(json.loads(sp.read_text(encoding='utf-8')), words[vid]))
        a = {'auto_videos': len(autos),
             'cut_ok_rate': sum(x['cut_ok'] for x in autos) / len(autos) if autos else None}
        for m in CR.COMPARE:
            xs = [x['models'][m] for x in autos if x['models'].get(m)]
            a[f'{m}_word_rate'] = sum(x['ok'] for x in xs) / len(xs) if xs else None
            a[f'{m}_all_rate'] = sum(x.get('all_ok', x['ok']) for x in xs) / len(xs) if xs else None
            a[f'{m}_char_acc'] = float(sum(x['char_acc'] for x in xs) / len(xs)) if xs else None
        out.append({'condition': c, 'title': seg_model.title_of(c), 'judged': n, 'videos': len(ids),
                    **{k: cnt[k] for k in JUDGMENTS}, 'ok_rate': cnt['ok'] / n if n else None, **a})
    return out


# ---------------------------------------------------------------- 実験記録アプリの表に反映
TRACKER_TITLE = '指文字単語分割（3クラス: 静止/動作/遷移）'


def _write_row(cols, rows, label, values):
    """実験記録アプリの表の行 label に {列名: 値} を書く（列・行が無ければ足す。実験記録アプリの write_rows と同じ）"""
    names = [c['name'] for c in cols]
    for k in values:
        if k not in names:
            cols.append({'name': k, 'count': k in ('正認識', '誤認識', '未検出')})
            names.append(k)
            for r in rows:
                r['values'].append('')
    row = next((r for r in rows if r['label'] == label), None)
    if row is None:
        row = {'label': label, 'values': [''] * len(cols)}
        rows.append(row)
    while len(row['values']) < len(cols):
        row['values'].append('')
    for k, v in values.items():
        row['values'][names.index(k)] = '' if v is None else str(v)


def reflect(folder=''):
    """
    実験記録アプリの実験「指文字単語分割（3クラス）」の表に、条件（学習したモデル）ごとの行を書く
      目で見た判定：サンプル数（判定した動画）・正認識（正しく切れた）・誤認識（それ以外）・認識率・内訳
      自動：正解の単語がある動画の 切り方 ○・統一モデル／既存 の 単語 ○・全文字 ○・文字の正解率
    """
    import sqlite3
    db = config.load().get('tracker_db', '')
    if not db or not Path(db).is_file():
        raise RuntimeError(f'実験記録アプリのデータが見つかりません: {db or "（未設定）"}（config.json の tracker_db か ⚙設定）')
    pct = lambda x: None if x is None else round(100 * x, 1)
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        e = (con.execute('SELECT * FROM experiments WHERE title=?', (TRACKER_TITLE,)).fetchone()
             or con.execute("SELECT * FROM experiments WHERE title LIKE '%3クラス%' AND category LIKE '%単語分割%' ORDER BY id").fetchone())
        if e is None:
            raise RuntimeError(f'実験「{TRACKER_TITLE}」が実験記録アプリにありません')
        cols, rows = json.loads(e['columns']), json.loads(e['rows'])
        written = []
        for r in summary(folder):
            if not r['judged'] and not r['auto_videos']:
                continue
            v = {'サンプル数': r['judged'], '正認識': r['ok'], '誤認識': r['judged'] - r['ok'], '認識率': pct(r['ok_rate']),
                 **{f'内訳 {JUDGMENTS[k]}': r[k] for k in ('over', 'under', 'shift')},
                 '自動 動画': r['auto_videos'], '自動 切り方 ○(%)': pct(r['cut_ok_rate'])}
            for m, name in CR.COMPARE.items():
                short = '統一' if m == 'unified' else '既存'
                v[f'自動 {short} 単語 ○(%)'] = pct(r[f'{m}_word_rate'])
                v[f'自動 {short} 全文字 ○(%)'] = pct(r[f'{m}_all_rate'])
                v[f'自動 {short} 文字(%)'] = pct(r[f'{m}_char_acc'])
            _write_row(cols, rows, f"{r['title']}（{r['condition']}）", v)
            written.append(r['condition'])
        if not written:
            raise RuntimeError('まだ判定した動画がありません')
        now = datetime.now()
        note = (e['notes'] or '').rstrip()
        stamp = (f"[3class の評価ツールで集計 {now.isoformat(timespec='minutes')}] フォルダ {folder or 'すべて'}、条件 {len(written)} 個。"
                 "正認識＝正しく切れた（目で見た判定。正解の単語と同じ単語が読み取れた動画は自動で正しく切れた）。"
                 "自動：切り方 ○＝切った本数が単語の文字数の整数倍、単語 ○＝認識した並びの中に正解の単語がある、全文字 ○＝検出した文字が全て正しい")
        con.execute('UPDATE experiments SET columns=?, rows=?, status=?, notes=?, updated_at=? WHERE id=?',
                    (json.dumps(cols, ensure_ascii=False), json.dumps(rows, ensure_ascii=False),
                     '実施中' if e['status'] == '予定' else e['status'], (note + '\n' if note else '') + stamp,
                     now.isoformat(timespec='seconds'), e['id']))
        con.commit()
        return {'experiment': e['title'], 'conditions': written}
    finally:
        con.close()


@app.route('/api/reflect', methods=['POST'])
def api_reflect():
    try:
        return jsonify(reflect((request.json or {}).get('folder', '')))
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 400


@app.route('/video/<path:vid>')
def serve_video(vid):
    p = resolve(vid)
    return send_file(playable(p), conditional=True) if p else ('not found', 404)


@app.route('/clip/<cond>/<stem>/<name>')
def serve_clip(cond, stem, name):
    p = (SG.CLIP_DIR / cond / stem / name).resolve()
    if SG.CLIP_DIR.resolve() not in p.parents or not p.is_file():
        return 'not found', 404
    return send_file(p, conditional=True)


if __name__ == '__main__':
    import argparse
    import getpass
    ap = argparse.ArgumentParser(description='単語分割の評価ツール')
    ap.add_argument('--password', action='store_true', help='パスワードを決める（外から使うとき）')
    ap.add_argument('--no-password', action='store_true', help='パスワードをやめる')
    ap.add_argument('--require-password', action='store_true', help='パスワードが無ければ起動しない（remote.sh から）')
    args = ap.parse_args()
    if args.password:
        from werkzeug.security import generate_password_hash
        pw = getpass.getpass('パスワード: ')
        if not pw or pw != getpass.getpass('もう一度: '):
            raise SystemExit('パスワードが空か、2回が違います')
        config.save({'password_hash': generate_password_hash(pw)})
        raise SystemExit('パスワードを決めました（config.json に暗号化して保存）。python app.py で起動してください')
    if args.no_password:
        config.save({'password_hash': ''})
        raise SystemExit('パスワードをやめました')
    if args.require_password and not config.load().get('password_hash'):
        raise SystemExit('外から使うときはパスワードが要ります：python app.py --password')
    print(config.show(config.load()))
    print('評価用のフォルダ: ' + (', '.join(f"{d['name']}={d['path']}" for d in eval_dirs()) or 'まだありません（画面の ⚙設定 で登録）'))
    print(f'学習済みの条件: {", ".join(seg_model.available()) or "まだありません（python train.py）"}')
    import legacy
    print(f'既存手法: {", ".join(legacy.available(config.load())) or "見つかりません（config.json の word_division_repo・old3_model・old2_model）"}')
    prefetch.start()                             # 評価用のフォルダの動画を先に切っておく（ずっと続ける）
    app.run(host='127.0.0.1', port=5010, debug=False, threaded=True)
