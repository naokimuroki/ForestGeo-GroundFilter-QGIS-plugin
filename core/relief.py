# -*- coding: utf-8 -*-
"""MPI赤色立体地図。DEMの傾斜を赤の濃さ、MPI(周囲の地形に囲まれている度合い)を暗さで表す。
"""
import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi

from .las import LasError, nop

VALLEY = (18., 112., 121.)
DIRS = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]


def steps(radius):
    """(平滑化の幅, 距離) の一覧。遠くは幅を広げて歩数を減らす(近い所は1画素ずつ)。"""
    out, w, r = [(1, i) for i in range(1, min(radius, 32) + 1)], 2, 32
    while r < radius:
        end = min(radius, r * 2)
        out += [(w, i) for i in range(r + w, end + 1, w)]
        r, w = end, w * 2
    return out


def mpi(z, res, radius):
    """MPI(ラジアン)。8方向それぞれの地平線の仰角の平均。周囲より高い所では負になる。"""
    ok = np.isfinite(z)
    base = np.where(ok, z, 0).astype(np.float32)
    zc = np.where(ok, z, np.nan).astype(np.float32)
    plan = steps(radius)
    smooth = {}
    for w in {w for w, _ in plan}:
        if w == 1:
            s, k = base, ok
        else:
            c = ndi.uniform_filter(ok.astype(np.float32), w)
            s = ndi.uniform_filter(base, w) / np.maximum(c, 1e-6)
            k = c > .5
        smooth[w] = np.where(k, s, -1e9).astype(np.float32)
    h, wd = z.shape
    total = np.zeros(z.shape, np.float32)
    for dy, dx in DIRS:
        best = np.full(z.shape, -1e9, np.float32)
        u = res * np.hypot(dy, dx)
        for w, r in plan:
            y, x = dy * r, dx * r
            if abs(y) >= h or abs(x) >= wd:
                break
            a = (slice(max(0, -y), min(h, h - y)), slice(max(0, -x), min(wd, wd - x)))
            b = (slice(max(0, y), min(h, h + y)), slice(max(0, x), min(wd, wd + x)))
            t = (smooth[w][b] - zc[a]) / np.float32(u * r)
            np.fmax(best[a], t, out=best[a])
        best[best < -1e5] = 0                       # 見通せる範囲にデータがない方向
        total += np.arctan(best)
    total /= 8
    total[~ok] = np.nan
    return total


def slope_deg(z, res):
    """傾斜(度)。NoDataに接する画素も、有効な側の差分だけで求める。"""
    g = []
    for ax in (0, 1):
        f = np.full(z.shape, np.nan, np.float32)
        s1 = [slice(None)] * 2
        s0 = [slice(None)] * 2
        s0[ax], s1[ax] = slice(None, -1), slice(1, None)
        d = (z[tuple(s1)] - z[tuple(s0)]) / res
        fw, bw = f.copy(), f.copy()
        fw[tuple(s0)], bw[tuple(s1)] = d, d
        n = np.isfinite(fw).astype(np.float32) + np.isfinite(bw)
        g.append((np.nan_to_num(fw) + np.nan_to_num(bw)) / np.maximum(n, 1))
    return np.degrees(np.arctan(np.hypot(*g)))


def compose(slope, m, gamma=1.0, gamma_slope=0.8):
    """傾斜とMPIをRGB(0-255)にする。"""
    v = np.clip(slope / 90, 0, 1) ** gamma_slope
    k = np.clip(v * 1.3, 0, 1)
    p = np.clip(np.clip(m, 0, 1) ** gamma * 1.5, 0, 1)
    out = []
    for a, c in zip((1 - v * .1, 1 - k, 1 - k), VALLEY):
        out.append(np.clip(a * (255 * (1 - p) + c * p), 0, 255))
    return np.stack(out).astype(np.uint8)


def rrim(dem_path, path, radius_m=50.0, gamma=1.0, progress=nop, tags=None):
    """DEM(GeoTIFF) → MPI赤色立体地図(RGBA GeoTIFF)。"""
    from .raster import _create, _overviews
    src = gdal.Open(dem_path)
    if src is None:
        raise LasError("DEMを開けません: " + dem_path)
    gt = src.GetGeoTransform()
    if abs(gt[2]) > 1e-9 or abs(gt[4]) > 1e-9 or abs(abs(gt[1]) - abs(gt[5])) > 1e-6 * abs(gt[1]):
        raise LasError("回転したDEMや、縦横の解像度が異なるDEMには対応していません。")
    srs = src.GetSpatialRef()
    if srs is not None and srs.IsGeographic():
        raise LasError("緯度経度のDEMでは傾斜を正しく計算できません。平面直角座標系などに変換してください。")
    res, w, h = abs(gt[1]), src.RasterXSize, src.RasterYSize
    band = src.GetRasterBand(1)
    nd = band.GetNoDataValue()
    radius = int(np.clip(round(radius_m / res), 2, 2000))
    size = max(1024, radius)
    ds = _create(path, w, h, 4, gdal.GDT_Byte, gt[0], gt[3], res, src.GetProjection(),
                 ["PREDICTOR=2", "PHOTOMETRIC=RGB", "ALPHA=YES"])
    if tags:
        ds.SetMetadata(tags)
    total = ((h - 1) // size + 1) * ((w - 1) // size + 1)
    done = 0
    try:
        for r0 in range(0, h, size):
            for c0 in range(0, w, size):
                nr, nc = min(size, h - r0), min(size, w - c0)
                a, b = max(0, r0 - radius), max(0, c0 - radius)
                e, f = min(h, r0 + nr + radius), min(w, c0 + nc + radius)
                z = band.ReadAsArray(b, a, f - b, e - a).astype(np.float32)
                if nd is not None:
                    z[z == np.float32(nd)] = np.nan
                s = (slice(r0 - a, r0 - a + nr), slice(c0 - b, c0 - b + nc))
                ok = np.isfinite(z[s])
                if ok.any():
                    m = mpi(z, res, radius)[s]
                    g = slope_deg(z, res)[s]
                    img = compose(g, np.nan_to_num(m), gamma)
                    img[:, ~ok] = 0
                else:
                    img = np.zeros((3, nr, nc), np.uint8)
                for i in range(3):
                    ds.GetRasterBand(i + 1).WriteArray(img[i], c0, r0)
                ds.GetRasterBand(4).WriteArray(np.where(ok, 255, 0).astype(np.uint8), c0, r0)
                done += 1
                progress(95 * done / total, "MPI赤色立体地図を作っています")
        ds.FlushCache()
        _overviews(ds, w, h, "AVERAGE")
    finally:
        ds = None
    progress(100, "MPI赤色立体地図ができました")
    return dict(width=w, height=h)


def surface(dem_path, rrim_path, limit):
    """3D表示用に、DEMの高さと赤色立体地図の色を読む。画素が多いときは間引く。

    戻り値: 高さ(行, 列。空白はNaN), 色(行, 列, 3), 左上のx, 左上のy, 画素の幅
    """
    a, b = gdal.Open(dem_path), gdal.Open(rrim_path)
    if a is None or b is None:
        raise LasError("DEMまたはMPI赤色立体地図を開けません。")
    w, h, gt = a.RasterXSize, a.RasterYSize, a.GetGeoTransform()
    if (b.RasterXSize, b.RasterYSize) != (w, h) or b.RasterCount < 3:
        raise LasError("DEMとMPI赤色立体地図の大きさが合いません。")
    k = max(1, int(np.ceil(np.sqrt(w * h / limit))))
    # 間引くときも、画素の中心の位置がずれないように k の倍数だけを使う
    cols, rows = max(1, w // k), max(1, h // k)
    win = dict(win_xsize=cols * k, win_ysize=rows * k, buf_xsize=cols, buf_ysize=rows) if min(w, h) >= k else {}
    z = a.GetRasterBand(1).ReadAsArray(resample_alg=gdal.GRA_NearestNeighbour, **win).astype(np.float32)
    nd = a.GetRasterBand(1).GetNoDataValue()
    if nd is not None:
        z[z == np.float32(nd)] = np.nan
    c = np.stack([b.GetRasterBand(i).ReadAsArray(resample_alg=gdal.GRA_Average, **win)
                  for i in (1, 2, 3)], axis=-1).astype(np.uint8)
    return z, c, gt[0], gt[3], gt[1] * k
