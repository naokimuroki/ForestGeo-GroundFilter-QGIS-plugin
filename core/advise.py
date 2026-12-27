# -*- coding: utf-8 -*-
"""点群から現場の条件(傾斜・植生)を見積もり、条件に応じた推奨パラメータを返す。"""
import numpy as np
from scipy import ndimage as ndi

from . import ground as gr
from .las import nop

SLOPE = ["平坦（10°未満）", "中庸（10〜30°）", "急（30°以上）"]
VEG = ["少ない（裸地・舗装）", "草・低木が多い", "樹林（下草を含む）"]
BUILDING = ["ない、または幅20m以下", "幅20mを超える建物がある"]
SHAPE = ["おおまかな地形でよい", "護岸・石・路肩など細かい形も残したい"]

MAX_POINTS = 1_500_000


def diagnose(x, y, z, last, progress=nop):
    """試行範囲の点から、条件の目安を測る。一度分類した結果から求める。"""
    n = len(x)
    if n > MAX_POINTS:
        k = np.random.default_rng(0).choice(n, MAX_POINTS, False)
        x, y, z, last = x[k], y[k], z[k], last[k]
    x, y = x - x.min(), y - y.min()
    ext = max(x.max() * y.max(), 1)
    cell = max(gr.auto_cell(len(x) / ext), .5)
    pts = gr.ArrayChunks(x, y, z, last, (0, 0, float(x.max()), float(y.max())))
    g = gr.classify(pts, (0, 0), cell, .3, .2, 60, progress)
    shape = (int(y.max() / cell) + 1, int(x.max() / cell) + 1)
    r, c = (y / cell).astype(int), (x / cell).astype(int)
    i = r * shape[1] + c
    m = shape[0] * shape[1]
    cnt = np.bincount(i, minlength=m)
    cg = np.bincount(i[g], minlength=m)
    with np.errstate(all="ignore"):
        dtm = gr.fill((np.bincount(i[g], z[g], m) / np.where(cg, cg, np.nan)).reshape(shape))
    smooth = ndi.gaussian_filter(dtm, 2 / cell)
    sl = np.degrees(np.arctan(np.hypot(*np.gradient(smooth, cell)))) if min(shape) > 1 else dtm * 0
    has = (cnt > 0).reshape(shape)
    h = z - gr.sample(dtm, y / cell - .5, x / cell - .5)

    tall = (np.bincount(i[(h > 2)], minlength=m) > 0).reshape(shape)
    low = (h > .1) & (h < 2)
    base = (np.abs(h) <= .1)
    return dict(slope=float(np.percentile(sl[has], 75)), tall=float(tall[has].mean()), low=float(low.sum() / max(low.sum() + base.sum(), 1)),
                ground=float(g.mean()))


def classes(d):
    """測った値を、画面の選択肢の番号にする。"""
    slope = 0 if d["slope"] < 10 else 1 if d["slope"] < 30 else 2
    veg = 2 if d["tall"] >= .3 else 1 if d["low"] >= .25 else 0
    return slope, veg


SPARSE = 30         # これより点密度(点/m²)が低いものを低密度とし、DEMの初期解像度を1mにする
SHARE = (.6, .4, .2)        # 試行範囲を測る前の、地面に届く点の割合の目安(植生の番号順)

# (地面に届く点の密度の上限 点/m², 段階の名前)
TIERS = [(.5, "少ない"), (2, "普通"), (8, "多い"), (float("inf"), "良い")]


CELLS = (.25, .5, 1.0)      # 画面で選ぶメッシュサイズ
MESH = [(.5, 2.0), (2, 1.0), (8, .5), (float("inf"), .25)]     # (地面に届く点の密度の上限, 推奨のメッシュ)


def partner(p):
    """4通りの試行で組み合わせる、もう一方の (起伏, 許容幅)。大きい値には小さい値を、小さい値には大きい値を返す。"""
    s, t = p["slope"], p["tol"]
    return (.15 if s > .22 else .3), (.2 if t <= .125 else .3 if t <= .175 else .1 if t < .25 else .15)


def tier(k):
    return next(name for top, name in TIERS if k < top)


def recommend(slope, veg, building, shape, density, share=None):
    """条件の番号と点密度から (推奨パラメータ, 理由) を返す。

    総点密度ではなく、地面に届く点の密度 k = 点密度 × 地面の点の割合 で決める。
    share は試行範囲で測った割合(diagnose の ground)。なければ植生から仮定する。
    """
    fine = shape == 1
    k = max(density * (SHARE[veg] if share is None else share), 1e-3)
    why = ["点密度 約%.3g点/m²、地面に届く点 約%.2g点/m²（%s） → 判定「%s」" % (
        density, k, "植生からの仮の値。範囲を指定すると測ります。" if share is None else "試行範囲で測定", tier(k))]

    cell = first = next(c for top, c in MESH if k < top)
    if fine:
        cell = max(first / 2, min(CELLS))
    why.append(f"メッシュ{cell:g}m：地面に届く点の密度に合う大きさです。" if cell == first else
               f"メッシュ{cell:g}m：細かい地形を残すため、当初提案（{first:g}m）の2分の1にしています。")

    if building:
        s = .15
        why.append("起伏量0.15：大きな屋根を地面と誤らないため、段差に厳しくします。ただし、崖や盛土の縁は欠けやすくなります。")
    elif k < 2 and not fine:
        s = .15
        why.append("起伏量0.15：地面の点が少ない所では、低木や幹を地面と誤りやすいため、段差に厳しくします。")
    else:
        s = .3
        why.append("起伏量0.3：地面の点が十分にあるため、段差や尾根を残しやすくします。" if k >= 2 else
                   "起伏量0.3：細かい段差を残します。ただし、下草や低木が混ざりやすくなります。")

    if k < 2:
        tol = .3
        why.append("許容幅0.3m：少ない地面の点を落とさないよう広めにします。")
    elif k < 8:
        tol = .2
        why.append("許容幅0.2m：地面の点の抜けと、低い草の混入のつり合いをとる標準の値です。")
    else:
        tol = .1
        why.append("許容幅0.1m：低い草が地面に混ざるのを抑えます。他方で、地面の点が抜けるなら広げます。")
    if building:
        why.append("最大地物幅40m：大きな建物を取り除きます。これ以上の大きさの建物では、屋根が残ることがあるので断面で確認してください。")
    if veg == 2 and slope == 2:
        why.append("急斜面の樹林帯では誤りが残りやすい条件です。低木が残るなら起伏量を小さく、尾根が削れるなら大きくします。")
    return dict(cell=cell, slope=s, tol=tol, max_object=40 if building else 20), why
