# -*- coding: utf-8 -*-
"""LASの読み込み・正規化(エラーの原因を取り除く)と、タイル順に並べた作業用LASの管理。

作業用データは、どの入力でも必ず LAS 1.4 / 点フォーマット 7(色あり) または 6(色なし)、
追加属性(Extra Bytes)なし、に統一する。QGISに依存しない。
"""
import json
import os
import struct

import numpy as np

CHUNK = 2_000_000
BASE_LEN = {0: 20, 1: 28, 2: 26, 3: 34, 4: 57, 5: 63, 6: 30, 7: 36, 8: 38, 9: 59, 10: 67}
RGB_AT = {2: 20, 3: 28, 5: 28, 7: 30, 8: 30, 10: 30}
GPS_AT = {1: 20, 3: 20, 4: 20, 5: 20}

_F6 = [("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("inten", "<u2"), ("ret", "u1"),
       ("flag", "u1"), ("cls", "u1"), ("user", "u1"), ("ang", "<i2"), ("src", "<u2"),
       ("gps", "<f8")]
DT6 = np.dtype(_F6)
DT7 = np.dtype(_F6 + [("r", "<u2"), ("g", "<u2"), ("b", "<u2")])


class LasError(Exception):
    """利用者にそのまま見せるエラー。"""


class Cancelled(Exception):
    pass


def nop(_pct, _msg=None):
    return None


# ------------------------------------------------------------------ 入力
class Source:
    """入力LAS 1ファイル(非圧縮)。壊れたヘッダは直せる範囲で直して読む。"""

    def __init__(self, path, header_only=False):
        self.path = path
        self.notes = []
        size = os.path.getsize(path)
        with open(path, "rb") as f:
            h = f.read(375)
            if len(h) < 227 or h[:4] != b"LASF":
                raise LasError("LASファイルではありません: " + os.path.basename(path))
            self.minor = h[25]
            self.genc, = struct.unpack_from("<H", h, 6)
            hsize, self.offset, nvlr = struct.unpack_from("<HII", h, 94)
            if header_only:
                self.wkt, self.epsg = self._crs(f, h, hsize, nvlr)
                b = struct.unpack_from("<4d", h, 179)
                self.bounds = b[1], b[3], b[0], b[2]          # xmin, ymin, xmax, ymax
                return
            if h[104] & 0xC0:
                raise LasError("圧縮形式(LAZ)です: " + os.path.basename(path))
            self.fmt = h[104]
            if self.fmt not in BASE_LEN:
                raise LasError(f"未対応の点フォーマット {self.fmt} です: " + os.path.basename(path))
            self.reclen, n = struct.unpack_from("<HI", h, 105)
            if self.minor >= 4 and len(h) >= 255:
                n = struct.unpack_from("<Q", h, 247)[0] or n
            self.scale = np.array(struct.unpack_from("<3d", h, 131))
            self.off = np.array(struct.unpack_from("<3d", h, 155))
            base = BASE_LEN[self.fmt]
            if self.reclen < base:
                raise LasError(f"1点の長さ({self.reclen}バイト)が点フォーマット{self.fmt}の"
                               f"最小値({base}バイト)より短く、壊れています。")
            if not (np.all(np.isfinite(self.scale)) and np.all(self.scale > 0)
                    and np.all(np.isfinite(self.off))):
                raise LasError("座標の縮尺（scale）または原点（offset）の記録が壊れているため、位置を計算できません。\nファイルをもう一度入手するか、CloudCompareなどで開いてLAS形式で保存し直してください。")
            if self.offset < 227 or self.offset > size:
                raise LasError("点データの開始位置の記録が壊れています。\nファイルをもう一度入手するか、CloudCompareなどで開いてLAS形式で保存し直してください。")
            room = (size - self.offset) // self.reclen
            if n > room:
                self.notes.append(f"点数の記録 {n:,} に対し実データは {room:,} 点でした。"
                                  "読める分だけを使います(ファイルが途中で切れている可能性)。")
                n = room
            elif n == 0 and room:
                self.notes.append("点数の記録が0でした。ファイルの長さから点数を求めました。")
                n = room
            if self.reclen > base:
                self.notes.append(f"追加属性 {self.reclen - base} バイト/点 を外しました"
                                  "(QGISの読み込みエラーの原因になるため)。")
            if self.fmt in (4, 5, 9, 10):
                self.notes.append("波形データを外しました。")
            if self.fmt in (8, 10):
                self.notes.append("近赤外(NIR)の値を外しました。")
            self.n = int(n)
            self.has_rgb = self.fmt in RGB_AT
            self.wkt, self.epsg = self._crs(f, h, hsize, nvlr)
        if not self.n:
            raise LasError("点がありません: " + os.path.basename(path))
        self.rgb_mul = 1

    def _crs(self, f, h, hsize, nvlr):
        """座標系を WKT か EPSG番号で返す。VLRが壊れていても落ちない。"""
        wkt, epsg = "", 0
        items = []
        try:
            f.seek(hsize)
            b = f.read(max(0, self.offset - hsize))
            p = 0
            for _ in range(min(nvlr, 1000)):
                if p + 54 > len(b):
                    self.notes.append("ヘッダの付加情報が壊れていたため、読める所まで使いました。")
                    break
                user = b[p + 2:p + 18].split(b"\0")[0]
                rid, ln = struct.unpack_from("<HH", b, p + 18)
                items.append((user, rid, b[p + 54:p + 54 + ln]))
                p += 54 + ln
            if self.minor >= 4 and len(h) >= 247:
                start, cnt = struct.unpack_from("<QI", h, 235)
                for _ in range(min(cnt, 100) if start else 0):
                    f.seek(start)
                    e = f.read(60)
                    if len(e) < 60:
                        break
                    rid, ln = struct.unpack_from("<HQ", e, 18)
                    if e[2:18].split(b"\0")[0] == b"LASF_Projection" and ln < 1_000_000:
                        items.append((b"LASF_Projection", rid, f.read(ln)))
                    start += 60 + ln
            for user, rid, d in items:
                if user != b"LASF_Projection":
                    continue
                if rid == 2112:
                    wkt = d.split(b"\0")[0].decode("utf-8", "replace").strip()
                elif rid == 34735 and len(d) >= 8:
                    k = np.frombuffer(d[:len(d) // 2 * 2], "<u2")
                    k = k[4:4 + 4 * min(int(k[3]), (len(k) - 4) // 4)].reshape(-1, 4)
                    for key, loc, _c, val in k.tolist():
                        if loc == 0 and key in (3072, 2048) and 1024 <= val < 32767:
                            if key == 3072 or not epsg:
                                epsg = val
        except (struct.error, ValueError, IndexError):
            self.notes.append("座標系の情報を読めませんでした。画面で指定してください。")
        return wkt, epsg

    def raw(self):
        return np.memmap(self.path, np.uint8, "r", self.offset, (self.n, self.reclen))

    def sample_xyz(self, m=200_000):
        step = max(1, self.n // m)
        r = np.array(self.raw()[::step, :12])
        return r.view("<i4") * self.scale + self.off

    def check_rgb(self):
        """16ビット欄に0〜255で色が入っているファイルを見分ける。"""
        if not self.has_rgb:
            return
        a = RGB_AT[self.fmt]
        step = max(1, self.n // 400_000)
        c = np.array(self.raw()[::step, a:a + 6]).view("<u2")
        if c.max() == 0:
            self.has_rgb = False
            self.notes.append("色の値がすべて0でした。色なしとして扱います。")
        elif c.max() <= 255:
            self.rgb_mul = 257
            self.notes.append("色が8ビット(0〜255)で記録されていたため、16ビットに直しました。")

    def chunks(self, dtype, scale, off, keep=None, xy=None, swap=False, dz=None):
        """正規化した構造化配列を順に返す。
        keep: 元の座標での (下限, 上限)。範囲外の点を除く。  xy: 平面座標の変換。  swap: XとYを入れ替える。
        dz: 変換後の平面座標から、高さに足す値を返す。"""
        raw = self.raw()
        same = np.array_equal(scale, self.scale) and np.array_equal(off, self.off)
        new = self.fmt >= 6
        for s in range(0, self.n, CHUNK):
            r = np.array(raw[s:s + CHUNK])
            o = np.zeros(len(r), dtype)
            p = np.ascontiguousarray(r[:, :12]).view("<i4")
            if keep is not None or xy is not None or swap or dz is not None or not same:
                q = p * self.scale + self.off
                if swap:
                    q = q[:, [1, 0, 2]]
                if keep is not None:
                    k = np.all((q >= keep[0]) & (q <= keep[1]), axis=1)
                    if not k.all():
                        r, p, q, o = r[k], p[k], q[k], o[k]
                if xy is not None:
                    q[:, 0], q[:, 1] = xy(q[:, 0], q[:, 1])
                if dz is not None:
                    q[:, 2] += dz(q[:, 0], q[:, 1])
                if xy is not None or swap or dz is not None or not same:
                    p = np.rint((q - off) / scale)
                    p = np.clip(p, -2147483648, 2147483647).astype(np.int32)
            o["X"], o["Y"], o["Z"] = p[:, 0], p[:, 1], p[:, 2]

            def u(a, t):
                k = np.dtype(t).itemsize
                return np.ascontiguousarray(r[:, a:a + k]).view(t)[:, 0]
            o["inten"] = u(12, "<u2")
            if new:
                for name, a, t in (("ret", 14, "u1"), ("flag", 15, "u1"), ("cls", 16, "u1"),
                                   ("user", 17, "u1"), ("ang", 18, "<i2"), ("src", 20, "<u2"),
                                   ("gps", 22, "<f8")):
                    o[name] = u(a, t)
            else:
                b, c = r[:, 14], r[:, 15]
                rn, nr = b & 7, (b >> 3) & 7
                o["ret"] = rn | (nr << 4)
                cls = c & 31
                # 旧形式の 12(重複) は新形式ではフラグ
                o["flag"] = ((c >> 5) & 7) | ((cls == 12) << 3) | ((b >> 6) << 6)
                o["cls"] = np.where(cls == 12, 1, cls)
                o["ang"] = np.rint(r[:, 16].view(np.int8) / 0.006)
                o["user"] = r[:, 17]
                o["src"] = u(18, "<u2")
                if self.fmt in GPS_AT:
                    o["gps"] = u(20, "<f8")
            z = o["ret"]
            z[(z & 15) == 0] |= 1                       # リターン番号0は1に
            z[(z >> 4) < (z & 15)] = (z[(z >> 4) < (z & 15)] & 15) * 17
            if "r" in dtype.names and self.has_rgb:
                a = RGB_AT[self.fmt]
                for k, name in enumerate("rgb"):
                    o[name] = u(a + 2 * k, "<u2") * np.uint16(self.rgb_mul)
            yield o


# ------------------------------------------------------------------ 書き出し
class Writer:
    """LAS 1.4 を書く。閉じるときに点数・範囲をヘッダへ記録する。"""

    def __init__(self, path, dtype, scale, off, wkt="", gps_adjusted=False):
        self.dtype, self.scale, self.off = dtype, np.asarray(scale), np.asarray(off)
        w = wkt.encode("utf-8") + b"\0" if wkt else b""
        if len(w) > 65535:
            w = b""
        vlr = b""
        if w:
            vlr = struct.pack("<H16sHH32s", 0, b"LASF_Projection", 2112, len(w), b"WKT") + w
        h = bytearray(375)
        h[:4] = b"LASF"
        struct.pack_into("<H", h, 6, 16 | (1 if gps_adjusted else 0))
        h[24], h[25] = 1, 4
        h[26:58] = b"ForestGeo Ground Filter".ljust(32, b"\0")
        h[58:90] = b"ForestGeo Ground Filter (QGIS)".ljust(32, b"\0")
        struct.pack_into("<HII", h, 94, 375, 375 + len(vlr), 1 if vlr else 0)
        h[104] = 7 if "r" in dtype.names else 6
        struct.pack_into("<H", h, 105, dtype.itemsize)
        struct.pack_into("<3d3d", h, 131, *self.scale, *self.off)
        self.h, self.data_at = h, 375 + len(vlr)
        self.n, self.ret = 0, np.zeros(16, np.int64)
        self.lo, self.hi = np.full(3, 2 ** 31), np.full(3, -2 ** 31)
        self.f = open(path, "wb")
        self.f.write(h + vlr)

    def stat(self, a):
        if len(a):
            for k, c in enumerate("XYZ"):
                self.lo[k] = min(self.lo[k], int(a[c].min()))
                self.hi[k] = max(self.hi[k], int(a[c].max()))
            self.ret += np.bincount(a["ret"] & 15, minlength=16)
            self.n += len(a)

    def write(self, a):
        self.stat(a)
        self.f.write(a.tobytes())

    def close(self):
        if self.n:
            lo, hi = self.lo * self.scale + self.off, self.hi * self.scale + self.off
            struct.pack_into("<6d", self.h, 179, hi[0], lo[0], hi[1], lo[1], hi[2], lo[2])
        struct.pack_into("<16Q", self.h, 247, self.n, *self.ret[1:16].tolist())
        self.f.seek(0)
        self.f.write(self.h)
        self.f.close()


# ------------------------------------------------------------------ 作業用データ
class GridTransform:
    """平面座標の変換。格子点だけを正確に変換し、間は双一次で補間する(数千万点でも速い)。

    格子の間隔が約100mのとき、補間の誤差は1mm未満。check() で実際の誤差を確かめる。
    """

    def __init__(self, exact, lo, hi, geographic=False):
        self.exact = exact
        step = 100.0 / (111_000 if geographic else 1)
        pad = step
        n = np.ceil((np.asarray(hi) - lo + 2 * pad) / step).astype(int) + 1
        while n[0] * n[1] > 1_000_000:
            step *= 2
            n = np.ceil((np.asarray(hi) - lo + 2 * pad) / step).astype(int) + 1
        self.lo, self.step, self.n = np.asarray(lo, float) - pad, step, n
        gx, gy = np.meshgrid(self.lo[0] + np.arange(n[0]) * step, self.lo[1] + np.arange(n[1]) * step)
        a, b = exact(gx.ravel(), gy.ravel())
        self.a, self.b = np.asarray(a).reshape(gx.shape), np.asarray(b).reshape(gx.shape)
        if not (np.isfinite(self.a).all() and np.isfinite(self.b).all()):
            raise LasError("座標変換ができない場所が含まれています。入力の座標系を確認してください。")

    def __call__(self, x, y):
        u, v = (x - self.lo[0]) / self.step, (y - self.lo[1]) / self.step
        i = np.clip(u.astype(np.int64), 0, self.n[0] - 2)
        j = np.clip(v.astype(np.int64), 0, self.n[1] - 2)
        u, v = u - i, v - j
        w = (1 - u) * (1 - v), u * (1 - v), (1 - u) * v, u * v
        out = []
        for g in (self.a, self.b):
            out.append(w[0] * g[j, i] + w[1] * g[j, i + 1] + w[2] * g[j + 1, i] + w[3] * g[j + 1, i + 1])
        return out

    def check(self, x, y):
        a, b = self(x, y)
        c, d = self.exact(x, y)
        return float(np.hypot(a - c, b - d).max())


def normalize(paths, folder, wkt="", drop_outliers=True, tile=10.0, progress=nop, name="",
              exact=None, geographic=False, swap=False, geoid=None, color=False):
    """入力LAS(複数可)を正規化し、folder に points.las / tiles.npz / project.json を作る。
    geoid: (xmin, ymin, xmax, ymax) を受け取り、(x, y) → ジオイド高 の関数を返す(楕円体高を標高に直すとき)。
    color: 後から色を付けるため、色のない点群にも色の欄を作る。"""
    src = [Source(p) for p in paths]
    for s in src:
        s.check_rgb()
    rgb = any(s.has_rgb for s in src)
    blank = color and not rgb               # 色の欄だけを作り、後で画像から色を入れる
    dtype = DT7 if rgb or blank else DT6
    notes = [f"{os.path.basename(s.path)}: {t}" for s in src for t in s.notes]

    if rgb and not all(s.has_rgb for s in src):
        notes.append("色のないファイルが混ざっています。その部分は黒く表示されます。")

    # 桁違いに離れた点(誤測点)を除くための範囲。元の座標で判定する
    smp = np.concatenate([s.sample_xyz(max(20_000, 400_000 // len(src))) for s in src])
    if swap:
        smp = smp[:, [1, 0, 2]]
    q0, q1 = np.percentile(smp, [0.5, 99.5], axis=0)
    m = 20 / 111_000 if geographic else 20
    span = np.maximum(q1 - q0, [m, m, 50])
    full = np.array([_bounds(s) for s in src]) if not drop_outliers else None
    if drop_outliers:
        keep = q0 - span * [1, 1, 3], q1 + span * [1, 1, 3]
        lo, hi = keep
    else:
        keep = None
        lo, hi = full[:, 0].min(0), full[:, 1].max(0)
        if swap:
            lo, hi = lo[[1, 0, 2]], hi[[1, 0, 2]]
    xy, err = None, 0.0
    if exact is not None:
        progress(0, "座標変換の準備をしています")
        xy = GridTransform(exact, lo[:2], hi[:2], geographic)
        k = np.all((smp[:, :2] >= lo[:2]) & (smp[:, :2] <= hi[:2]), axis=1)
        t = smp[k][::max(1, k.sum() // 2000)]
        err = xy.check(t[:, 0], t[:, 1])
        if err > 0.005:
            raise LasError(f"座標変換の精度が確保できません（補間の誤差 {err:.3f} m）。")
        lo, hi = lo.copy(), hi.copy()
        lo[:2] = xy.a.min(), xy.b.min()
        hi[:2] = xy.a.max(), xy.b.max()

    dz = None
    if geoid is not None:
        k = np.all((smp >= lo) & (smp <= hi), axis=1) if exact is None else \
            np.all((smp[:, :2] >= xy.lo) & (smp[:, :2] <= xy.lo + (xy.n - 1) * xy.step), axis=1)
        t = smp[k][:, :2]
        if xy is not None:
            t = np.column_stack(xy(t[:, 0], t[:, 1]))
        height = geoid(*(t.min(0) - 50), *(t.max(0) + 50))
        fix = GridTransform(lambda x, y: (height(x, y), np.zeros(len(x))), lo[:2], hi[:2])
        e = fix.check(*t[::max(1, len(t) // 2000)].T)
        if e > 0.002:
            raise LasError(f"ジオイド高の計算の精度が確保できません（補間の誤差 {e:.3f} m）。")
        lo, hi = lo.copy(), hi.copy()
        lo[2] -= 100
        hi[2] += 100

        def dz(x, y):
            return -fix(x, y)[0]

    if exact is None and not swap and len(src) == 1:
        scale, off = src[0].scale.copy(), src[0].off.copy()
    elif exact is None and not swap:
        scale = np.min([s.scale for s in src], axis=0)
        off = src[0].off.copy()
    else:
        scale = np.min([s.scale for s in src], axis=0)
        if geographic:
            scale[:2] = 0.001
        scale[:2] = np.clip(scale[:2], 1e-4, 1e-3)
        off = np.append(np.floor((lo + hi)[:2] / 2000) * 1000, src[0].off[2])
    if dz is not None:
        scale[2] = min(scale[2], 1e-3)
    # 整数の桁あふれを避ける
    if np.any(np.maximum(np.abs(lo - off), np.abs(hi - off)) / scale > 2.1e9):
        off = np.floor((lo + hi) / 2)
        scale = np.maximum(scale, np.maximum((hi - lo) / 4e9, 1e-4))

    total = sum(s.n for s in src)

    def chunks():
        for s in src:
            left = s.n
            for a in s.chunks(dtype, scale, off, keep, xy, swap, dz):
                n0 = min(CHUNK, left)
                left -= n0
                yield a, n0

    # 1回目: 範囲を求める
    done, n = 0, 0
    mn, mx = np.full(2, np.inf), np.full(2, -np.inf)
    zr = [np.inf, -np.inf]
    for a, n0 in chunks():
        if len(a):
            for i, c in enumerate("XY"):
                mn[i] = min(mn[i], a[c].min() * scale[i] + off[i])
                mx[i] = max(mx[i], a[c].max() * scale[i] + off[i])
            zr = [min(zr[0], a["Z"].min() * scale[2] + off[2]),
                  max(zr[1], a["Z"].max() * scale[2] + off[2])]
        n += len(a)
        done += n0
        progress(25 * done / total, "点群を検査しています")
    if n < 10:
        raise LasError("使える点がありません。")
    if n < total:
        notes.append(f"周囲から極端に離れた点を {total - n:,} 点 除きました。")
    ext = mx - mn
    while (ext[0] / tile + 1) * (ext[1] / tile + 1) > 1_000_000:
        tile *= 2
    nx, ny = int(ext[0] / tile) + 1, int(ext[1] / tile) + 1

    def tid(a):
        c = ((a["X"] * scale[0] + off[0] - mn[0]) / tile).astype(np.int64)
        r = ((a["Y"] * scale[1] + off[1] - mn[1]) / tile).astype(np.int64)
        return np.clip(r, 0, ny - 1) * nx + np.clip(c, 0, nx - 1)

    # 2回目: タイルごとの点数
    cnt = np.zeros(nx * ny, np.int64)
    done = 0
    for a, n0 in chunks():
        cnt += np.bincount(tid(a), minlength=nx * ny)
        done += n0
        progress(25 + 25 * done / total, "場所ごとに整理しています")
    start = np.concatenate([[0], np.cumsum(cnt)])

    # 3回目: タイル順に並べて書く。続くCOPCへの変換で使う分も含めて、空き容量を確かめる
    from .limits import check_disk
    os.makedirs(folder, exist_ok=True)
    check_disk(folder, 3.4 * n * dtype.itemsize)
    out = os.path.join(folder, "points.las")
    w = Writer(out, dtype, scale, off, wkt, bool(src[0].genc & 1))
    w.f.truncate(w.data_at + n * dtype.itemsize)
    w.f.flush()
    mm = np.memmap(out, dtype, "r+", w.data_at, (n,))
    pos = start[:-1].copy()
    done = 0
    for a, n0 in chunks():
        if len(a):
            t = tid(a)
            o = np.argsort(t, kind="stable")
            a, t = a[o], t[o]
            u, first, k = np.unique(t, return_index=True, return_counts=True)
            for ti, fi, ki in zip(u.tolist(), first.tolist(), k.tolist()):
                mm[pos[ti]:pos[ti] + ki] = a[fi:fi + ki]
                pos[ti] += ki
            w.stat(a)
        done += n0
        progress(50 + 45 * done / total, "変換データを書き込んでいます")
    mm.flush()
    del mm
    w.close()
    np.savez(os.path.join(folder, "tiles.npz"), start=start)
    meta = dict(version=1, name=name or os.path.splitext(os.path.basename(paths[0]))[0],
                sources=[os.path.abspath(p) for p in paths], n=int(n), rgb=bool(rgb or blank),
                bounds=[float(mn[0]), float(mn[1]), float(mx[0]), float(mx[1])],
                zrange=[float(zr[0]), float(zr[1])], tile=float(tile), nx=nx, ny=ny,
                wkt=wkt, notes=notes, swapped_xy=bool(swap), transform_error_m=round(err, 6),
                color_blank=bool(blank))
    save_meta(folder, meta)
    progress(100, "変換が終わりました")
    return meta


def _bounds(s):
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    raw = s.raw()
    for i in range(0, s.n, CHUNK):
        p = np.array(raw[i:i + CHUNK, :12]).view("<i4") * s.scale + s.off
        lo, hi = np.minimum(lo, p.min(0)), np.maximum(hi, p.max(0))
    return lo, hi


def save_meta(folder, meta):
    with open(os.path.join(folder, "project.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)


class Cloud:
    """変換済みの点群。範囲を指定した読み出しと、先頭からの逐次読み出しができる。"""

    def __init__(self, folder):
        self.folder = folder
        try:
            with open(os.path.join(folder, "project.json"), encoding="utf-8") as f:
                self.meta = json.load(f)
            self.start = np.load(os.path.join(folder, "tiles.npz"))["start"]
            self.path = os.path.join(folder, "points.las")
            with open(self.path, "rb") as f:
                h = f.read(375)
        except (OSError, ValueError, KeyError) as e:
            raise LasError("変換データを開けません。もう一度変換してください。\n" + str(e))
        self.data_at, = struct.unpack_from("<I", h, 96)
        self.dtype = DT7 if h[104] == 7 else DT6
        self.scale = np.array(struct.unpack_from("<3d", h, 131))
        self.off = np.array(struct.unpack_from("<3d", h, 155))
        self.gps_adjusted = bool(h[6] & 1)
        m = self.meta
        self.n, self.tile, self.nx, self.ny = m["n"], m["tile"], m["nx"], m["ny"]
        self.x0, self.y0, self.x1, self.y1 = m["bounds"]
        self.rgb, self.wkt = m["rgb"], m.get("wkt", "")

    @property
    def name(self):
        return self.meta["name"]

    def save(self):
        save_meta(self.folder, self.meta)

    def records(self):
        return np.memmap(self.path, self.dtype, "r", self.data_at, (self.n,))

    def density(self):
        """点がある場所だけで平均した点密度(点/m2)。"""
        c = np.diff(self.start)
        c = c[c > 0]
        return float(np.median(c) / self.tile ** 2)

    def xyz(self, a):
        return (a["X"] * self.scale[0] + self.off[0], a["Y"] * self.scale[1] + self.off[1],
                a["Z"] * self.scale[2] + self.off[2])

    def ranges(self, x0, y0, x1, y1):
        """範囲にかかるタイルの (開始, 終了) を、連続する分はまとめて返す。"""
        c0 = max(0, int((x0 - self.x0) // self.tile))
        c1 = min(self.nx - 1, int((x1 - self.x0) // self.tile))
        r0 = max(0, int((y0 - self.y0) // self.tile))
        r1 = min(self.ny - 1, int((y1 - self.y0) // self.tile))
        if c1 < c0 or r1 < r0:
            return []
        return [(int(self.start[r * self.nx + c0]), int(self.start[r * self.nx + c1 + 1]))
                for r in range(r0, r1 + 1)]

    def count(self, x0, y0, x1, y1):
        return sum(b - a for a, b in self.ranges(x0, y0, x1, y1))

    def index(self, x0, y0, x1, y1):
        """範囲内の点の番号と中身を返す。"""
        rec = self.records()
        idx, out = [], []
        for a, b in self.ranges(x0, y0, x1, y1):
            if b <= a:
                continue
            r = np.array(rec[a:b])
            x, y, _ = self.xyz(r)
            k = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
            idx.append(k + a)
            out.append(r[k])
        if not idx:
            return np.zeros(0, np.int64), np.zeros(0, self.dtype)
        return np.concatenate(idx), np.concatenate(out)

    def sample(self, m):
        """全域から均等に約m点を抜き出す(3D表示用)。"""
        rec = self.records()
        if self.n <= m:
            return np.arange(self.n), np.array(rec)
        rng = np.random.default_rng(1)
        # ディスクを飛び飛びに読まないよう、短い連続区間を多数拾う
        run = 64
        k = min(self.n // run, max(1, m // run))
        s = np.sort(rng.choice(self.n // run, k, replace=False)) * run
        i = (s[:, None] + np.arange(run)).ravel()
        return i, np.array(rec[i])

    # -- 分類結果 --
    def ground_path(self):
        return os.path.join(self.folder, "ground.npy")

    def ground(self):
        p = self.ground_path()
        if not os.path.exists(p):
            return None
        g = np.load(p)          # mmapだとWindowsで上書きできなくなるため、全部読む
        return g if len(g) == self.n else None

    def write_classified(self, ground, path, which=None, progress=nop):
        """which: None=全点, True=グラウンドのみ, False=それ以外のみ。"""
        rec = self.records()
        w = Writer(path, self.dtype, self.scale, self.off, self.wkt, self.gps_adjusted)
        try:
            for s in range(0, self.n, CHUNK):
                a = np.array(rec[s:s + CHUNK])
                g = np.asarray(ground[s:s + CHUNK])
                a["cls"] = np.where(g, 2, 1)
                w.write(a if which is None else a[g if which else ~g])
                progress(100 * min(1, (s + CHUNK) / self.n), "分類結果を書き込んでいます")
        finally:
            w.close()
        return w.n


def hide_extra_bytes(path):
    """LAZのまま、追加属性の定義だけを無効にする(PDALの読み込みエラーを避ける)。"""
    with open(path, "r+b") as f:
        h = f.read(375)
        if h[:4] != b"LASF":
            raise LasError("LAS/LAZファイルではありません: " + os.path.basename(path))
        hsize, off, nvlr = struct.unpack_from("<HII", h, 94)
        p = hsize
        for _ in range(min(nvlr, 1000)):
            f.seek(p)
            b = f.read(54)
            if len(b) < 54 or p + 54 > off:
                break
            rid, ln = struct.unpack_from("<HH", b, 18)
            if b[2:18].split(b"\0")[0] == b"LASF_Spec" and rid == 4:
                f.seek(p + 2)
                f.write(b"FG_IGNORED".ljust(16, b"\0"))
            p += 54 + ln
        if h[25] >= 4:
            start, cnt = struct.unpack_from("<QI", h, 235)
            for _ in range(min(cnt, 100) if start else 0):
                f.seek(start)
                e = f.read(60)
                if len(e) < 60:
                    break
                rid, ln = struct.unpack_from("<HQ", e, 18)
                if e[2:18].split(b"\0")[0] == b"LASF_Spec" and rid == 4:
                    f.seek(start + 2)
                    f.write(b"FG_IGNORED".ljust(16, b"\0"))
                start += 60 + ln


def is_laz(path):
    with open(path, "rb") as f:
        h = f.read(105)
    if h[:4] != b"LASF":
        raise LasError("LAS/LAZファイルではありません: " + os.path.basename(path))
    return bool(h[104] & 0xC0)
