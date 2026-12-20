# -*- coding: utf-8 -*-
"""
比較実験の条件（使う特徴量のグループ）。足すときはここに1行書く

  A      既存の3クラスの特徴量（125）
  B      新しい特徴量 B1〜B7（手の形・指ごとの動き・手の向き・体に対する位置・位置のガウス分布・手全体の動き・右手の有無）
  M      動きの形 B8〜B12（移動の向きの変化・まっすぐさ・手首と指の形の変化の比・手から見た移動の向き・腕の動き）
         濁点・半濁点・ー の移動と遷移を見分けるため
  C1     手型7クラスSVM の確信度
  C2t    動き5クラス（Transformer）の確信度
  C2c    動き5クラス（1D-CNN）の確信度
  C3     単体認識の3モデル（静止状態SVM・動作指文字・統一）の確信度
  C3top  単体認識の3モデルの 1〜5位の確率
"""
B = ['B1', 'B2', 'B3', 'B4', 'B5', 'B6', 'B7']
M = ['B8', 'B9', 'B10', 'B11', 'B12']

CONDITIONS = {
    'c1_A':            {'groups': ['A'], 'title': '1 既存の特徴量（125）'},
    'c2_B':            {'groups': B, 'title': '2 新しい特徴量（B1〜B7）'},
    'c3_B_C1_C2t':     {'groups': B + ['C1', 'C2t'], 'title': '3 B＋手型＋動き（Transformer）'},
    'c4_B_C1_C2c':     {'groups': B + ['C1', 'C2c'], 'title': '4 B＋手型＋動き（1D-CNN）'},
    'c5_B_C1_C2t_C3':  {'groups': B + ['C1', 'C2t', 'C3'], 'title': '5 3＋単体認識の確信度'},
    'c5b_top5':        {'groups': B + ['C1', 'C2t', 'C3', 'C3top'], 'title': '5b 5＋単体認識の1〜5位'},
    'c6_no_location':  {'groups': [g for g in B if g not in ('B4', 'B5')] + ['C1', 'C2t', 'C3'], 'title': '6 5から位置とガウス分布を外す'},
    'c7_no_direction': {'groups': [g for g in B if g != 'B3'] + ['C1', 'C2t', 'C3'], 'title': '7 5から手の向きを外す'},
    'c8_B_angle':      {'groups': B + ['B8'], 'title': '8 2＋移動の向きの変化'},
    'c9_B_M':          {'groups': B + M, 'title': '9 2＋動きの形（B8〜B12）'},
    'c10_B_M_C':       {'groups': B + M + ['C1', 'C2t', 'C3'], 'title': '10 5＋動きの形（B8〜B12）'},
}


def resolve(text):
    """'all' か カンマ区切りの条件名（先頭の番号だけでもよい：c1,c5b）"""
    if not text or text == 'all':
        return list(CONDITIONS)
    out = []
    for t in [x.strip() for x in text.split(',') if x.strip()]:
        hit = [k for k in CONDITIONS if k == t or k.split('_')[0] == t]
        if not hit:
            raise SystemExit(f'知らない条件: {t}（{", ".join(CONDITIONS)}）')
        out += [h for h in hit if h not in out]
    return out
