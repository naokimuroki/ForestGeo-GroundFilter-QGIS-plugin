# -*- coding: utf-8 -*-
"""TIN内挿によるDEMと、点群の色によるオルソ画像の作成。"""
import numpy as np
from osgeo import gdal
from scipy import ndimage as ndi
from scipy.spatial import Delaunay, QhullError

from .las import LasError, nop
from .limits import MAX_POINTS, threads

NODATA = -9999.0


def _grid(cloud, res):
    x0 = np.floor(cloud.x0 / res + 1e-6) * res
    y1 = np.ceil(cloud.y1 / res - 1e-6) * res
    w = int(np.ceil((cloud.x1 - x0) / res - 1e-6)) or 1
    h = int(np.ceil((y1 - cloud.y0) / res - 1e-6)) or 1
    if w * h > 4_000_000_000:
        raise LasError("解像度が細かすぎます。値を大きくしてください。")
    return x0, y1, w, h


def _create(path, w, h, bands, kind, x0, y1, res, wkt, opts):
    ds = gdal.GetDriverByName("GTiff").Create(
        path, w, h, bands, kind,
        ["TILED=YES", "COMPRESS=DEFLATE", "BIGTIFF=IF_SAFER", "NUM_THREADS=" + threads()] + opts)
    if ds is None:
        raise LasError("GeoTIFFを作成できません(保存先を確認してください): " + path)
    ds.SetGeoTransform((x0, res, 0, y1, 0, -res))
    if wkt:
        ds.SetProjection(wkt)
    return ds


def _block(cloud, res, size, buf):
    """一度に作る画像の一辺(画素)。点が密なときは小さくして、読む点の数を抑える。"""
    side = np.sqrt(MAX_POINTS / max(cloud.density(), 1e-6)) - 2 * buf
    while size > 32 and size * res > side:
        size //= 2
    return size


def _overviews(ds, w, h, how):
    lv, k = [], 2
    while max(w, h) / k > 256:
        lv.append(k)
        k *= 2
    if lv:
        ds.BuildOverviews(how, lv)


def tin(px, py, pz, gx, gy, max_edge):
    """点からTINを作り、(gx, gy) の高さを返す。長い辺の三角形は使わない。"""
    out = np.full(len(gx), np.nan)
    if len(px) < 3:
        return out
    cx, cy = px.mean(), py.mean()
    p = np.column_stack([px - cx, py - cy])
    try:
        t = Delaunay(p)
    except (QhullError, ValueError):
        return out
    q = np.column_stack([gx - cx, gy - cy])
    s = t.find_simplex(q)
    v = p[t.simplices]
    e = np.max([np.hypot(*(v[:, a] - v[:, b]).T) for a, b in ((0, 1), (1, 2), (2, 0))], axis=0)
    ok = s >= 0
    ok[ok] = e[s[ok]] <= max_edge
    s, q = s[ok], q[ok]
    m = t.transform[s]
    b = np.einsum("nij,nj->ni", m[:, :2], q - m[:, 2])
    b = np.column_stack([b, 1 - b.sum(1)])
    out[ok] = (pz[t.simplices[s]] * b).sum(1)
    return out


def dem(cloud, ground, path, res=0.5, max_edge=20.0, method="mean", progress=nop, tags=None):
    """グラウンド点 → TIN → DEM(GeoTIFF, Float32)。"""
    x0, y1, w, h = _grid(cloud, res)
    ds = _create(path, w, h, 1, gdal.GDT_Float32, x0, y1, res, cloud.wkt, ["PREDICTOR=3"])
    band = ds.GetRasterBand(1)
    band.SetNoDataValue(NODATA)
    band.SetDescription("elevation")
    band.SetUnitType("m")
    if tags:
        ds.SetMetadata(tags)
    size = int(np.clip(100 / res, 128, 1024))
    buf = max(max_edge, 5 * res)
    size = _block(cloud, res, size, buf)
    total = ((h - 1) // size + 1) * ((w - 1) // size + 1)
    done = filled = direct = 0
    try:
        for r0 in range(0, h, size):
            for c0 in range(0, w, size):
                nr, nc = min(size, h - r0), min(size, w - c0)
                bx0, by1 = x0 + c0 * res, y1 - r0 * res
                i, a = cloud.index(bx0 - buf, by1 - nr * res - buf, bx0 + nc * res + buf, by1 + buf)
                out = np.full(nr * nc, np.nan)
                if len(i):
                    a = a[np.asarray(ground[i])] if len(i) < 50_000 else a[_take(ground, i)]
                if len(a) >= 3:
                    x, y, z = cloud.xyz(a)
                    # DEMの1画素につき1点に間引く(平均または最低)
                    ci = np.floor((x - x0) / res).astype(np.int64)
                    ri = np.floor((y1 - y) / res).astype(np.int64)
                    ci -= ci.min()
                    ri -= ri.min()
                    key = ri * (ci.max() + 1) + ci
                    if method == "min":
                        o = np.lexsort((z, key))
                        k = np.concatenate([[True], np.diff(key[o]) > 0])
                        px, py, pz = x[o][k], y[o][k], z[o][k]
                    else:
                        _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
                        inv = inv.ravel()
                        ox, oy = x.min(), y.min()
                        px = np.bincount(inv, x - ox) / cnt + ox
                        py = np.bincount(inv, y - oy) / cnt + oy
                        pz = np.bincount(inv, z) / cnt
                    gx, gy = np.meshgrid(bx0 + (np.arange(nc) + .5) * res,
                                         by1 - (np.arange(nr) + .5) * res)
                    out = tin(px, py, pz, gx.ravel(), gy.ravel(), max_edge)
                    ci = np.floor((x - bx0) / res).astype(np.int64)
                    ri = np.floor((by1 - y) / res).astype(np.int64)
                    k = (ci >= 0) & (ci < nc) & (ri >= 0) & (ri < nr)
                    hit = np.zeros(nr * nc, bool)
                    hit[ri[k] * nc + ci[k]] = True
                    direct += int((hit & np.isfinite(out)).sum())
                filled += int(np.isfinite(out).sum())
                out = np.where(np.isfinite(out), out, NODATA).astype(np.float32).reshape(nr, nc)
                band.WriteArray(out, c0, r0)
                done += 1
                progress(98 * done / total, "TINを作り、DEMに変換しています")
        if not filled:
            raise LasError("DEMを作れるグラウンドポイントがありません。")
        ds.FlushCache()
        band.ComputeStatistics(False)
        _overviews(ds, w, h, "AVERAGE")
    finally:
        band = None
        ds = None
    progress(100, "DEMができました")
    return dict(width=w, height=h, filled=filled, interpolated=1 - direct / filled)


def _take(ground, i):
    lo, hi = int(i[0]), int(i[-1]) + 1
    if hi - lo < 40_000_000:
        return np.asarray(ground[lo:hi])[i - lo]
    return np.asarray(ground[i])


def auto_ortho_res(density):
    """点の間隔から、穴が目立たない解像度を決める。"""
    s = 1.3 / np.sqrt(max(density, 1e-6))
    for v in (.02, .03, .05, .1, .15, .2, .25, .5, 1, 2):
        if s <= v:
            return v
    return 5.0


def ortho(cloud, path, res=0.1, fill_px=3, top=0.3, progress=nop, tags=None):
    """真上から見える点の色で画像を作る(RGB+アルファ)。色が無い点群は反射強度の白黒。"""
    x0, y1, w, h = _grid(cloud, res)
    ds = _create(path, w, h, 4, gdal.GDT_Byte, x0, y1, res, cloud.wkt,
                 ["PREDICTOR=2", "PHOTOMETRIC=RGB", "ALPHA=YES"])
    if tags:
        ds.SetMetadata(tags)
    if cloud.rgb:
        names, lo, hi = "rgb", 0, 65535
    else:
        names = ("inten",) * 3
        s = cloud.sample(500_000)[1]["inten"]
        lo, hi = np.percentile(s, [1, 99])
        hi = max(hi, lo + 1)
    m = fill_px + 1
    size = _block(cloud, res, 1024, m * res)
    total = ((h - 1) // size + 1) * ((w - 1) // size + 1)
    done = 0
    try:
        for r0 in range(0, h, size):
            for c0 in range(0, w, size):
                nr, nc = min(size, h - r0), min(size, w - c0)
                R, C = nr + 2 * m, nc + 2 * m
                bx, by = x0 + (c0 - m) * res, y1 - (r0 - m) * res
                _, a = cloud.index(bx, by - R * res, bx + C * res, by)
                a = a[(a["flag"] & 4) == 0]
                img = np.zeros((4, nr, nc), np.uint8)
                if len(a):
                    x, y, z = cloud.xyz(a)
                    k = np.clip(((by - y) / res).astype(np.int64), 0, R - 1) * C \
                        + np.clip(((x - bx) / res).astype(np.int64), 0, C - 1)
                    zt = np.full(R * C, -np.inf)
                    np.maximum.at(zt, k, z)
                    t = z >= zt[k] - top              # 一番上の面だけを使う
                    k, a = k[t], a[t]
                    cnt = np.bincount(k, minlength=R * C)
                    has = (cnt > 0).reshape(R, C)
                    d, (ir, ic) = ndi.distance_transform_edt(~has, return_indices=True)
                    ok = d <= fill_px
                    # 外周や大きな空白へはみ出さないよう、穴だけを埋める
                    if fill_px:
                        st = ndi.generate_binary_structure(2, 1)
                        p = np.pad(has, fill_px)
                        ok &= ndi.binary_closing(p, st, fill_px)[fill_px:-fill_px, fill_px:-fill_px] | has
                    for b, nm in enumerate(names):
                        v = np.bincount(k, a[nm].astype(np.float64), minlength=R * C)
                        v = (v / np.maximum(cnt, 1)).reshape(R, C)
                        v = np.clip((v - lo) / (hi - lo) * 255, 0, 255)[ir, ic]
                        img[b] = np.where(ok, v + .5, 0).astype(np.uint8)[m:-m, m:-m]
                    img[3] = np.where(ok, 255, 0)[m:-m, m:-m]
                for b in range(4):
                    ds.GetRasterBand(b + 1).WriteArray(img[b], c0, r0)
                done += 1
                progress(92 * done / total, "疑似オルソ画像を作っています")
        ds.FlushCache()
        progress(95, "縮小表示用の画像を作っています")
        _overviews(ds, w, h, "AVERAGE")
    finally:
        ds = None
    progress(100, "疑似オルソ画像ができました")
    return dict(width=w, height=h)


def ground_spacing(cloud, ground):
    """グラウンド点の平均間隔(m)。点がある10m四方ごとの中央値。"""
    c = np.add.reduceat(np.append(ground, False).astype(np.int64), np.minimum(cloud.start[:-1], len(ground)))
    c[np.diff(cloud.start) == 0] = 0
    c = c[c > 0]
    return float(1 / np.sqrt(np.median(c) / cloud.tile ** 2)) if len(c) else np.inf
