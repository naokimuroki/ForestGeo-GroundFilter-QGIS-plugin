# -*- coding: utf-8 -*-
"""グラウンド抽出。全域でも一部の範囲でも同じ計算を行う。

1. メッシュごとの最低点から大まかな地形を推定する
2. その傾斜を差し引き、突き出た部分(樹木・建物)を外す
3. 残った面を平均面に補正する
4. 面から一定の高さ以内の点をグラウンドとする
"""
import numpy as np
from scipy import ndimage as ndi

from .las import CHUNK, nop
from .limits import MAX_CELLS

DEFAULTS = dict(cell=0.5, slope=0.3, tol=0.2, max_object=20.0)


def auto_cell(density):
    """点密度(点/m2)から格子サイズを決める。1格子に数点入る大きさ、0.5〜2m。"""
    return float(np.round(np.clip(2 / np.sqrt(max(density, 1e-6)), .5, 2), 2))


def sample(g, r, c):
    return ndi.map_coordinates(g, [r, c], order=1, mode="nearest")


def fill(g):
    """NaNの穴を、粗い格子から順に滑らかに埋める。"""
    ok = np.isfinite(g)
    if not ok.any():
        return np.zeros(g.shape)
    if ok.all() or min(g.shape) < 2:
        return np.where(ok, g, np.nanmean(g))
    h, w = g.shape
    pad = ((0, h % 2), (0, w % 2))
    v = np.pad(np.where(ok, g, 0), pad)
    c = np.pad(ok.astype(np.float32), pad)

    def pool(a):
        return a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2]
    cs = pool(c)
    with np.errstate(all="ignore"):
        low = np.where(cs > 0, pool(v) / cs, np.nan)
    low = fill(low)
    yy = np.clip((np.arange(h) - .5) / 2, 0, low.shape[0] - 1)
    xx = np.clip((np.arange(w) - .5) / 2, 0, low.shape[1] - 1)
    return np.where(ok, g, sample(low, *np.meshgrid(yy, xx, indexing="ij")))


def drop_low_noise(g, cell):
    """周囲のどの点からも支えられない、極端に低い孤立点を除く。"""
    k = int(np.clip(round(5 / cell), 2, 12))
    a = np.pad(np.where(np.isfinite(g), g, np.inf), k, constant_values=np.inf)
    core = a[k:-k, k:-k]
    support = np.zeros(g.shape, np.uint16)
    around = np.zeros(g.shape, np.uint16)
    for i in range(-k, k + 1):
        for j in range(-k, k + 1):
            if i or j:
                nb = a[k + i:a.shape[0] - k + i, k + j:a.shape[1] - k + j]
                support += nb <= core + 1 + 1.5 * cell * np.hypot(i, j)
                around += np.isfinite(nb)
    out = g.copy()
    out[(support < 3) & (around >= 6)] = np.nan
    return out


def ground_cells(g, cell, slope, max_object):
    last = fill(g)
    obj = np.zeros(g.shape, bool)
    r, rmax = 1, max(1, int(np.ceil(max_object / cell / 2)))
    while True:
        size = 2 * r + 1
        op = ndi.maximum_filter(ndi.minimum_filter(last, size), size)
        obj |= last - op > slope * r * cell
        last = op
        if r >= rmax:
            break
        r = min(rmax, max(r + 1, int(r * 1.4)))
    return np.where(obj, np.nan, g)


def rough_trend(g, cell, slope, max_object):
    """差し引くための大まかな地形。低く広い建物を地形に取り込まないよう、全体の傾斜を先に引いてから推定する。"""
    f = fill(g)
    size = 2 * int(np.ceil(max_object / cell / 2)) + 1
    base = ndi.maximum_filter(ndi.minimum_filter(f, size), size)
    base = ndi.gaussian_filter(base, .5 * max_object / cell)
    steep = np.hypot(*np.gradient(base, cell)) if min(g.shape) > 1 else base * 0
    # 急な所ほど尾根や谷も大きいので、認める段差を広げる
    return base + fill(ground_cells(g - base, cell, np.clip(slope + steep, 0, 1), max_object))


def _update_min(grid, idx, v):
    o = np.argsort(-v, kind="stable")
    t = np.full(grid.size, np.inf)
    t[idx[o]] = v[o]
    np.minimum(grid, t, out=grid)


def usable(a):
    """最終リターンで、無効(withheld)でない点。"""
    return ((a["ret"] & 15) >= (a["ret"] >> 4)) & ((a["flag"] & 4) == 0)


class CloudChunks:
    """全域を順に読む。"""

    def __init__(self, cloud):
        self.cloud, self.n = cloud, cloud.n
        self.box = cloud.x0, cloud.y0, cloud.x1, cloud.y1

    def __iter__(self):
        rec = self.cloud.records()
        for s in range(0, self.n, CHUNK):
            a = np.array(rec[s:s + CHUNK])
            yield (s,) + self.cloud.xyz(a) + (usable(a),)


class ArrayChunks:
    """読み込み済みの配列(試行範囲)を使う。"""

    def __init__(self, x, y, z, last, box):
        self.d, self.n, self.box = (x, y, z, last), len(x), box

    def __iter__(self):
        for s in range(0, self.n, CHUNK):
            yield (s,) + tuple(v[s:s + CHUNK] for v in self.d)


def classify(points, origin, cell, slope, tol, max_object, progress=nop):
    """グラウンドなら True の配列を返す。origin は全域で共通の格子原点。"""
    x0, y0, x1, y1 = points.box
    lo = (origin[0] + np.floor((x0 - origin[0]) / cell) * cell,
          origin[1] + np.floor((y0 - origin[1]) / cell) * cell)
    shape = (int((y1 - lo[1]) / cell) + 1, int((x1 - lo[0]) / cell) + 1)
    n = shape[0] * shape[1]
    if n > 2 * MAX_CELLS:
        raise MemoryError("範囲に対してメッシュが細かすぎます。範囲を狭くするか、メッシュサイズを大きくしてください。")
    done = [0]
    steps = 4

    def pts(msg):
        base = done[0]
        for s, x, y, z, last in points:
            c, r = (x - lo[0]) / cell, (y - lo[1]) / cell
            ci = np.clip(c.astype(np.int64), 0, shape[1] - 1)
            ri = np.clip(r.astype(np.int64), 0, shape[0] - 1)
            yield s, r, c, z, last, ri * shape[1] + ci
            progress(100 * (base + min(1, (s + len(z)) / points.n)) / steps, msg)
        done[0] = base + 1

    def min_grid(trend, msg):
        g = np.full(n, np.inf)
        for _, r, c, z, last, i in pts(msg):
            if trend is not None:
                z = z - sample(trend, r - .5, c - .5)
            _update_min(g, i[last], z[last])
        g[np.isinf(g)] = np.nan
        return g.reshape(shape)

    g = drop_low_noise(min_grid(None, "1/4 大まかな地形を推定"), cell)
    trend = rough_trend(g, cell, slope, max_object)
    trend = ndi.gaussian_filter(trend, 3 / cell)
    g = drop_low_noise(min_grid(trend, "2/4 樹木・建物を分離"), cell)
    dtm = fill(ground_cells(g, cell, slope, max_object))

    sw, sz = np.zeros(n), np.zeros(n)
    for _, r, c, z, last, i in pts("3/4 地表面を補正"):
        d = z - sample(trend, r - .5, c - .5)
        k = last & (np.abs(d - sample(dtm, r - .5, c - .5)) <= tol)
        sw += np.bincount(i[k], minlength=n)
        sz += np.bincount(i[k], d[k], minlength=n)
    with np.errstate(all="ignore"):
        dtm = fill(np.where(sw > 0, sz / sw, np.nan).reshape(shape))
    rough = np.hypot(*np.gradient(dtm + trend, cell)) if min(shape) > 1 else dtm * 0
    limit = tol * (1 + .5 * np.clip(rough, 0, 2))

    ground = np.zeros(points.n, bool)
    for s, r, c, z, last, _ in pts("4/4 全点を分類"):
        rc = r - .5, c - .5
        d = z - sample(trend, *rc) - sample(dtm, *rc)
        ground[s:s + len(z)] = last & (np.abs(d) <= sample(limit, *rc))
    return ground


class WindowChunks:
    """全域のうち、範囲 box にかかる部分だけを順に読む。範囲の外の点は計算に使わない。"""

    def __init__(self, cloud, box):
        self.cloud, self.box = cloud, box
        self.parts = []
        for a, b in cloud.ranges(*box):
            if self.parts and self.parts[-1][1] == a:
                self.parts[-1][1] = b
            elif b > a:
                self.parts.append([a, b])
        self.n = sum(b - a for a, b in self.parts)

    def groups(self):
        """(まとまりの先頭の位置, 点の番号の範囲の一覧)。細切れの範囲は、まとめて読む。"""
        now, size, s = [], 0, 0
        for a, b in self.parts:
            while a < b:
                e = min(b, a + CHUNK - size)
                now.append((a, e))
                size += e - a
                a = e
                if size >= CHUNK:
                    yield s, now
                    s, now, size = s + size, [], 0
        if now:
            yield s, now

    def __iter__(self):
        rec = self.cloud.records()
        x0, y0, x1, y1 = self.box
        for s, g in self.groups():
            a = np.concatenate([np.array(rec[i:j]) for i, j in g])
            x, y, z = self.cloud.xyz(a)
            yield s, x, y, z, usable(a) & (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)


def classify_all(cloud, cell, slope, tol, max_object, progress=nop, limit=MAX_CELLS):
    """全域を分類する。格子の数が多いときは、区画に分けて計算する(周囲を重ねて読み、つなぎ目を合わせる)。"""
    p, o = (cell, slope, tol, max_object), (cloud.x0, cloud.y0)
    w, h = int((cloud.x1 - o[0]) / cell) + 1, int((cloud.y1 - o[1]) / cell) + 1
    if w * h <= limit:
        return classify(CloudChunks(cloud), o, *p, progress=progress)
    # 区画の境目は、穴埋めで使う粗い格子(2のべき乗)にそろえる
    unit = 64
    m = int(np.ceil(max(100, 4 * max_object) / cell / unit)) * unit
    side = max(unit, int((np.sqrt(limit) - 2 * m) // unit) * unit)
    blocks = [(r, c) for r in range(0, h, side) for c in range(0, w, side)]
    out = np.zeros(cloud.n, bool)
    for k, (r, c) in enumerate(blocks):
        a, b = o[0] + c * cell, o[1] + r * cell             # この区画が受け持つ範囲の左下
        box = (o[0] + max(c - m, 0) * cell, o[1] + max(r - m, 0) * cell,
               min(a + (side + m) * cell, cloud.x1), min(b + (side + m) * cell, cloud.y1))
        pts = WindowChunks(cloud, box)
        if not cloud.count(a, b, min(a + side * cell, cloud.x1), min(b + side * cell, cloud.y1)):
            continue
        g = classify(pts, o, *p, progress=lambda v, t=None, k=k: progress(
            (100 * k + v) / len(blocks), f"{t}（区画 {k + 1}/{len(blocks)}）" if t else None))
        rec = cloud.records()
        for s, grp in pts.groups():
            for i, j in grp:
                q = np.array(rec[i:j])
                x, y, _ = cloud.xyz(q)
                mine = (np.floor((x - o[0]) / cell / side) == c // side) & (np.floor((y - o[1]) / cell / side) == r // side)
                out[i:j][mine] = g[s:s + j - i][mine]
                s += j - i
    return out


class Region:
    """試行範囲。端の影響を避けるため、周囲を広めに読み込んで計算する。"""

    def __init__(self, cloud, polygon, margin=30.0):
        self.cloud = cloud
        self.polygon = np.asarray(polygon, float)
        a, b = self.polygon.min(0), self.polygon.max(0)
        self.margin = margin
        self.box = (max(a[0] - margin, cloud.x0), max(a[1] - margin, cloud.y0),
                    min(b[0] + margin, cloud.x1), min(b[1] + margin, cloud.y1))
        self.idx, self.rec = cloud.index(*self.box)
        self.x, self.y, self.z = cloud.xyz(self.rec)
        self.last = usable(self.rec)
        self.inside = in_polygon(self.x, self.y, self.polygon)

    def run(self, cell, slope, tol, max_object, progress=nop):
        p = ArrayChunks(self.x, self.y, self.z, self.last, self.box)
        g = classify(p, (self.cloud.x0, self.cloud.y0), cell, slope, tol, max_object, progress)
        return g[self.inside]

    def empty_share(self, g, res=1.0):
        """点がある1m格子のうち、グラウンド点が1つも無い格子の割合。"""
        x, y = self.x[self.inside], self.y[self.inside]
        c = ((x - x.min()) / res).astype(np.int64)
        i = ((y - y.min()) / res).astype(np.int64) * (int(c.max()) + 1) + c
        a = np.bincount(i)
        b = np.bincount(i[g], minlength=len(a))
        return float(((a > 0) & (b == 0)).sum() / max((a > 0).sum(), 1))


def in_polygon(x, y, poly):
    out = np.zeros(len(x), bool)
    k = np.flatnonzero((x >= poly[:, 0].min()) & (x <= poly[:, 0].max())
                       & (y >= poly[:, 1].min()) & (y <= poly[:, 1].max()))
    px, py = x[k], y[k]
    r = np.zeros(len(k), bool)
    j = len(poly) - 1
    for i in range(len(poly)):
        (xi, yi), (xj, yj) = poly[i], poly[j]
        if yi != yj:
            r ^= ((yi > py) != (yj > py)) & (px < (xj - xi) * (py - yi) / (yj - yi) + xi)
        j = i
    out[k] = r
    return out
