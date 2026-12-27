# -*- coding: utf-8 -*-
"""色のない点群に、オルソ画像のある範囲だけ色を付ける。変換データ(タイル順のLAS)を直接書き換える。"""
import os

import numpy as np
from osgeo import gdal

from .las import GridTransform, LasError, nop

BLOCK = 200.0           # 画像を一度に読む幅(m)
MAX_PIXELS = 30_000_000


class Ortho:
    """GeoTIFFなどの画像。回転のない、色(3バンド以上)・白黒・カラーパレットの画像に対応。"""

    def __init__(self, path):
        self.path, self.name = path, os.path.basename(path)
        try:
            self.ds = gdal.Open(path)
        except RuntimeError:
            self.ds = None
        d = self.ds
        if d is None or not d.RasterCount:
            raise LasError("オルソ画像を開けません: " + self.name)
        g = d.GetGeoTransform(can_return_null=True)
        if g is None or abs(g[2]) > 1e-9 * abs(g[1]) or abs(g[4]) > 1e-9 * abs(g[1]) or g[1] <= 0 or g[5] >= 0:
            raise LasError("オルソ画像に位置の情報がないか、傾いています。GeoTIFFを指定してください: " + self.name)
        self.x0, self.y1, self.rx, self.ry = g[0], g[3], g[1], -g[5]
        self.w, self.h = d.RasterXSize, d.RasterYSize
        self.box = self.x0, self.y1 - self.h * self.ry, self.x0 + self.w * self.rx, self.y1
        self.wkt = d.GetProjection()
        b = d.GetRasterBand(1)
        n = sum(d.GetRasterBand(i + 1).GetColorInterpretation() != gdal.GCI_AlphaBand for i in range(d.RasterCount))
        self.bands = [1, 2, 3] if n >= 3 else [1]
        t = b.GetColorTable() if n < 3 else None
        self.table = None if t is None else np.array([t.GetColorEntry(i)[:3] for i in range(t.GetCount())], np.uint8)
        self.masked = b.GetMaskFlags() != gdal.GMF_ALL_VALID
        self.stretch = None
        if b.DataType != gdal.GDT_Byte:         # 16ビットなどは、明るさの範囲を8ビットにそろえる
            k = max(1, int(max(self.w, self.h) / 1000))
            a = self._read(0, 0, self.w, self.h, max(1, self.w // k), max(1, self.h // k))
            v = a[0].astype(float)[:, a[1]]
            v = v[np.isfinite(v)]
            if len(v):
                lo, hi = (0, 255) if b.DataType == gdal.GDT_UInt16 and v.max() <= 255 else np.percentile(v, [1, 99])
                self.stretch = float(lo), max(float(hi - lo), 1e-9)

    def _read(self, i, j, w, h, bw, bh):
        a = np.stack([self.ds.GetRasterBand(b).ReadAsArray(
            i, j, w, h, bw, bh, resample_alg=gdal.GRIORA_NearestNeighbour if self.table is not None else gdal.GRIORA_Average)
            for b in self.bands])
        if self.masked:
            ok = self.ds.GetRasterBand(1).GetMaskBand().ReadAsArray(i, j, w, h, bw, bh) > 0
        else:
            ok = (a != 0).any(0)                # 画像の外側の黒い余白
        return a, ok

    def sample(self, x, y, pixel):
        """(色 n×3 の0〜255, 色を付けられる点)。pixel: 読むときの画素の大きさの下限(画像の座標の単位)"""
        rgb, hit = np.zeros((len(x), 3), np.uint8), np.zeros(len(x), bool)
        u, v = (x - self.x0) / self.rx, (self.y1 - y) / self.ry
        k = np.flatnonzero((u >= 0) & (v >= 0) & (u < self.w) & (v < self.h))
        if not len(k):
            return rgb, hit
        i, j = u[k].astype(np.int64), v[k].astype(np.int64)
        i0, j0 = int(i.min()), int(j.min())
        w, h = int(i.max()) - i0 + 1, int(j.max()) - j0 + 1
        s = max(1.0, pixel / self.rx, np.sqrt(w * h / MAX_PIXELS))
        bw, bh = max(1, int(w / s)), max(1, int(h / s))
        a, ok = self._read(i0, j0, w, h, bw, bh)
        c, r = np.minimum((i - i0) * bw // w, bw - 1), np.minimum((j - j0) * bh // h, bh - 1)
        p, ok = a[:, r, c], ok[r, c]
        if self.table is not None:
            p = self.table[np.clip(p[0].astype(int), 0, len(self.table) - 1)].T
        elif self.stretch:
            lo, span = self.stretch
            p = np.nan_to_num(np.clip((p - lo) / span * 255, 0, 255))
        rgb[k] = (p if len(p) == 3 else np.repeat(p, 3, 0)).T.astype(np.uint8)
        hit[k] = ok
        return rgb, hit


def colorize(cloud, orthos, progress=nop):
    """orthos: (Ortho, 点群の座標 → 画像の座標 の関数 または None) の一覧。先のものを優先する。

    画像のない所は、反射強度の明るさを灰色で入れる。色が付いた点の割合を返す。
    """
    c = cloud
    todo = []
    for o, exact in orthos:
        g = None if exact is None else GridTransform(exact, (c.x0, c.y0), (c.x1, c.y1))
        # 画像の座標の単位で、1mがいくつになるか(緯度経度の画像では度)
        per_m = 1.0 if g is None else float(np.hypot(g.a[0, 1] - g.a[0, 0], g.b[0, 1] - g.b[0, 0]) / g.step)
        todo.append((o, g, per_m))
    spacing = 1 / np.sqrt(max(c.density(), 1e-6))
    rec = np.memmap(c.path, c.dtype, "r+", c.data_at, (c.n,))
    t = np.array(rec["inten"][::max(1, c.n // 200_000)], float)
    lo, hi = np.percentile(t, [1, 99])
    step = max(1, int(BLOCK / c.tile))
    done = colored = 0
    for r in range(c.ny):
        for k in range(0, c.nx, step):
            s, e = int(c.start[r * c.nx + k]), int(c.start[r * c.nx + min(k + step, c.nx)])
            if e <= s:
                continue
            a = np.array(rec[s:e])
            x, y, _ = c.xyz(a)
            rgb, hit = np.zeros((e - s, 3), np.uint8), np.zeros(e - s, bool)
            for o, g, per_m in todo:
                m = np.flatnonzero(~hit)
                if not len(m):
                    break
                p, ok = o.sample(*(g(x[m], y[m]) if g else (x[m], y[m])), spacing / 2 * per_m)
                rgb[m[ok]], hit[m[ok]] = p[ok], True
            gray = np.clip((a["inten"] - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
            rgb[~hit] = gray[~hit, None]
            for i, n in enumerate("rgb"):
                a[n] = rgb[:, i].astype(np.uint16) * 257
            rec[s:e] = a
            colored += int(hit.sum())
            done += e - s
            progress(100 * done / c.n, "オルソ画像から色を付けています")
    rec.flush()
    del rec
    return colored / c.n
