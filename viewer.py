# -*- coding: utf-8 -*-
"""3Dビューと断面ビュー。OpenGLに頼らず、numpyで描いた画像を表示する。"""
import time

import numpy as np
from qgis.PyQt.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from qgis.PyQt.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF
from qgis.PyQt.QtWidgets import QSizePolicy, QWidget

BG = (30, 42, 37)
LINE = QColor("#FF3B30")
SLOW = 0.8                      # 1回の描画にかける時間の上限(秒)
GROUND = (201, 150, 88)
OTHER = (106, 188, 110)
ONLY_A = (64, 140, 255)
ONLY_B = (240, 84, 70)
BOTH = (190, 186, 172)
NONE = (84, 122, 92)
_RAMP = np.array([(38, 70, 140), (36, 140, 170), (67, 162, 140), (140, 200, 110),
                  (250, 225, 120), (235, 150, 70), (190, 60, 50)], float)


def ramp(v):
    """0〜1の値を色にする。"""
    p = np.clip(v, 0, 1) * (len(_RAMP) - 1)
    i = np.minimum(p.astype(int), len(_RAMP) - 2)
    f = (p - i)[:, None]
    return (_RAMP[i] * (1 - f) + _RAMP[i + 1] * f).astype(np.uint8)


def spread(z, d):
    """1画素の点を、直径 d 画素の丸に広げる。z は奥行き(点がない画素は inf)。

    (広げた奥行き, 各画素に見える点の元の画素番号)を返す。重なる所は手前の点が勝つ。
    2×2・3×3・十字の広がりを重ねて丸に近づけるので、点の数によらず画素数だけで速さが決まる。
    """
    h, w = z.shape
    idx = np.arange(h * w, dtype=np.int32).reshape(h, w)
    d = int(d)
    box = {1: 0, 2: 1, 3: 0, 4: 1, 5: 2}.get(d, 1 + round((d - 1) * .42) // 2 * 2 - d % 2)
    n = (d - 1 - box) // 2
    steps = [[(0, 1)], [(1, 0)]] * (box % 2) + [[(0, 1), (0, -1)], [(1, 0), (-1, 0)]] * (box // 2) \
        + [[(0, 1), (0, -1), (1, 0), (-1, 0)]] * n
    for step in steps:
        z0, i0 = z, idx
        z, idx = z.copy(), idx.copy()
        for dy, dx in step:
            to = slice(max(dy, 0), h + min(dy, 0)), slice(max(dx, 0), w + min(dx, 0))
            fr = slice(max(-dy, 0), h + min(-dy, 0)), slice(max(-dx, 0), w + min(-dx, 0))
            m = z0[fr] < z[to]
            np.copyto(z[to], z0[fr], where=m)
            np.copyto(idx[to], i0[fr], where=m)
    return z, idx


def colorize(mode, z, rgb, a, b):
    """点の色。mode: rgb / height / class / diff"""
    n = len(z)
    if mode == "diff" and a is not None and b is not None:
        c = np.empty((n, 3), np.uint8)
        c[:] = NONE
        c[a & b], c[a & ~b], c[~a & b] = BOTH, ONLY_A, ONLY_B
        return c
    if mode in ("class", "diff") and a is not None:
        return np.where(a[:, None], np.uint8(GROUND), np.uint8(OTHER))
    if mode == "rgb" and rgb is not None:
        return rgb
    if not n:
        return np.zeros((0, 3), np.uint8)
    lo, hi = np.percentile(z[::max(1, n // 200_000)], [1, 99])
    return ramp((z - lo) / max(hi - lo, 1e-6))


class CloudView(QWidget):
    """左ドラッグ=回転、右(中)ドラッグ=移動、ホイール=拡大縮小、ダブルクリック=全体表示。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 240)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.p = np.zeros((0, 3), np.float32)
        self.c = np.zeros((0, 3), np.uint8)
        self.keep = None
        self.img = None
        self.size_px, self.exag = 4, 1.0
        self.spacing = None         # 点が面の格子のときの間隔(m)。すき間なく塗り、影は付けない
        self.line = None            # 断面の位置(点の座標と同じ系の折れ線)
        self.limit = None           # 仕上げに描く点の上限。描画が遅いパソコンでは自動で減らす
        self.message = "①で点群を変換すると、ここに3D表示されます"
        self.last = None
        self.idle = QTimer(self)
        self.idle.setSingleShot(True)
        self.idle.timeout.connect(lambda: self.draw(False))
        self.home()

    def home(self):
        self.yaw, self.pitch = -0.4, 0.8
        self.target = np.zeros(3)
        r = 50.0
        if len(self.p):
            s = self.p[::max(1, len(self.p) // 50_000)]
            a, b = np.percentile(s, [1, 99], axis=0)
            self.target = (a + b) / 2
            r = float(np.hypot(*(b - a)[:2]) / 2) or 50.0
        self.dist = r * 1.75

    def set_line(self, line):
        self.line = line
        self.update()

    def _axes(self):
        """画面右, 画面上, 奥行き(カメラから遠ざかる向き)"""
        cy, sy, cp, sp = np.cos(self.yaw), np.sin(self.yaw), np.cos(self.pitch), np.sin(self.pitch)
        return np.float32([[cy, sy, 0], [-sy * sp, cy * sp, cp], [-sy * cp, cy * cp, -sp]])

    def _line_paths(self):
        """断面の線を画面の座標にする。カメラの後ろに回る所で切る。"""
        q = (np.asarray(self.line, np.float64) - self.target) * [1, 1, self.exag] @ self._axes().T
        d = q[:, 2] + self.dist
        ok = d > self.dist * .02
        f = 1.1 * self.height()
        out, now = [], []
        for x, y, e, k in zip(q[:, 0], q[:, 1], d, ok):
            if k:
                now.append(QPointF(float(np.clip(self.width() / 2 + f * x / e, -1e5, 1e5)),
                                   float(np.clip(self.height() / 2 - f * y / e, -1e5, 1e5))))
            elif now:
                out.append(now)
                now = []
        return [p for p in out + [now] if len(p) > 1]

    def set_points(self, p, c, keep=None, reset=True, spacing=None):
        self.p, self.c, self.keep, self.spacing = p, c, keep, spacing
        self.limit = None
        if reset:
            self.home()
        self.draw(False)

    def set_style(self, c, keep):
        self.c, self.keep = c, keep
        self.draw(False)

    def render_image(self, w, h, limit=None, scale=1.0):
        img = np.empty((h * w, 3), np.uint8)
        img[:] = BG
        n = len(self.p) if limit is None else min(limit, len(self.p))
        if n:
            q = (self.p[:n] - self.target.astype(np.float32))
            if self.exag != 1:
                q = q * np.float32([1, 1, self.exag])
            q = q @ self._axes().T
            d = q[:, 2] + np.float32(self.dist)
            f = np.float32(1.1 * h)
            ok = d > self.dist * 0.02
            if self.keep is not None:
                ok &= self.keep[:n]
            with np.errstate(all="ignore"):
                x = w / 2 + f * q[:, 0] / d
                y = h / 2 - f * q[:, 1] / d
            ok &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
            i = np.flatnonzero(ok)
            if len(i):
                d = d[i]
                k = y[i].astype(np.int64) * w + x[i].astype(np.int64)
                lo, hi = float(d.min()), float(d.max())
                o = np.argsort((65535 * (1 - (d - lo) / max(hi - lo, 1e-6))).astype(np.uint16),
                               kind="stable")         # 遠い順。近い点が後から上書きする
                z = np.full(h * w, np.inf, np.float32)
                z[k[o]] = d[o]
                img[k[o]] = self.c[i[o]]
                z, img = z.reshape(h, w), img.reshape(h, w, 3)
                if self.spacing:        # 近い点ほど大きく塗る。間引いて描くときは、その分も大きくする
                    near = 1.5 * f * self.spacing * np.sqrt(len(self.p) / n)
                    size = int(np.clip(np.ceil(near / d.min()), 2, 24))
                    for s in range(size - 1):
                        for dy, dx in (((0, 1), (1, 0)) if s % 2 == 0 else ((0, -1), (-1, 0))):
                            zs = np.roll(z, (dy, dx), (0, 1))
                            zs[0 if dy > 0 else -1 if dy < 0 else slice(None),
                               0 if dx > 0 else -1 if dx < 0 else slice(None)] = np.inf
                            m = (zs < z * 0.995) & (zs * max(s, 1) < near) & (~np.isfinite(z) | (zs < z * 0.97))
                            img[m] = np.roll(img, (dy, dx), (0, 1))[m]
                            z = np.where(m, zs, z)
                    return img
                z, j = spread(z, round(self.size_px * scale))
                img = img.reshape(-1, 3)[j.ravel()].reshape(h, w, 3)
                # 奥行きの段差に影を付け、形を見やすくする
                with np.errstate(all="ignore"):
                    lg = np.where(np.isfinite(z), np.log2(z), np.float32(np.log2(hi) + .05))
                sh = np.zeros((h, w), np.float32)
                for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                    sh += np.clip(lg - np.roll(lg, (dy, dx), (0, 1)), 0, .05)
                g = np.maximum(np.exp(-sh * 25), .45)
                g[~np.isfinite(z)] = 1
                img = (img * g[..., None]).astype(np.uint8)
        return img.reshape(h, w, 3)

    def draw(self, quick):
        scale = 1.0 if self.spacing else self.devicePixelRatioF()      # 拡大表示の画面でも、丸をくっきり描く
        w, h = (max(int(round(v * scale)), 32) for v in (self.width(), self.height()))
        t = time.perf_counter()
        a = np.ascontiguousarray(self.render_image(w, h, 200_000 if quick else self.limit, scale))
        t = time.perf_counter() - t
        n = min(len(self.p), self.limit or len(self.p))
        if not quick and t > SLOW and n > 300_000:
            self.limit = max(300_000, int(n * SLOW / t * .8))       # 点は無作為な順なので、先頭だけでも偏らない
        self.img = QImage(a.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888).copy()
        self.img.setDevicePixelRatio(scale)
        self.update()
        if quick:
            self.idle.start(160)

    def resizeEvent(self, _e):
        self.draw(len(self.p) > 300_000)

    def paintEvent(self, _e):
        g = QPainter(self)
        if self.img is not None:
            g.drawImage(0, 0, self.img)
        if self.line is not None and len(self.p):
            g.setRenderHint(QPainter.RenderHint.Antialiasing)
            for p in self._line_paths():
                for col, wd in ((QColor(255, 255, 255) if self.spacing else QColor(20, 26, 23, 170), 5.5), (LINE, 2.5)):
                    g.setPen(QPen(col, wd, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
                    g.drawPolyline(QPolygonF(p))
        g.setPen(QColor("#BEDFC2"))
        if not len(self.p):
            g.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.message)
        else:
            g.fillRect(0, self.height() - 28, self.width(), 28, QColor(30, 42, 37, 200))
            g.drawText(10, self.height() - 10, "左ドラッグ:回転  右ドラッグ:移動  ホイール:拡大  "
                       "ダブルクリック:全体    " + ("赤線:断面の位置  " if self.line is not None else "")
                       + f"表示 {min(len(self.p), self.limit or len(self.p)):,} {'画素' if self.spacing else '点'}")
            # 北の向き
            o = QPointF(self.width() - 34, 40)
            v = np.array([np.sin(self.yaw), np.cos(self.yaw) * max(np.sin(self.pitch), .15)])
            e = QPointF(o.x() + 24 * v[0], o.y() - 24 * v[1])
            g.setPen(QPen(QColor("#FFFCDA"), 2))
            g.drawLine(o, e)
            g.drawText(QRectF(e.x() - 10 + 9 * v[0], e.y() - 10 - 9 * v[1], 20, 20),
                       Qt.AlignmentFlag.AlignCenter, "N")

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        if self.last is None:
            return
        d = e.pos() - self.last
        self.last = e.pos()
        if e.buttons() & Qt.MouseButton.LeftButton and not e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.yaw -= d.x() * 0.008        # 手前側の点が、マウスと同じ向きに動く
            self.pitch = float(np.clip(self.pitch + d.y() * 0.008, 0.02, np.pi / 2))
        else:
            k = self.dist / (1.1 * max(self.height(), 1))
            r = np.array([np.cos(self.yaw), np.sin(self.yaw), 0])
            f = np.array([-np.sin(self.yaw), np.cos(self.yaw), 0])
            self.target = self.target - r * d.x() * k + f * d.y() * k / max(np.sin(self.pitch), .25)
        self.draw(True)

    def mouseReleaseEvent(self, _e):
        self.last = None

    def mouseDoubleClickEvent(self, _e):
        self.home()
        self.draw(False)

    def wheelEvent(self, e):
        self.dist = float(np.clip(self.dist * 0.999 ** e.angleDelta().y(), 0.5, 1e6))
        self.draw(True)
        e.accept()


class SectionView(QWidget):
    """断面。縦横の縮尺は初期状態で1:1。ホイール=拡大縮小、ドラッグ=移動。"""
    moved = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(320, 160)
        self.x = self.z = np.zeros(0)
        self.c = np.zeros((0, 3), np.uint8)
        self.exag, self.size_px = 1.0, 4
        self.dem = None                   # DEMの断面 (距離, 高さ)
        self.view = [0.0, 0.0, 10.0]      # 中心の距離, 中心の標高, 1m当たりの画素数
        self.last = None

    def set_points(self, x, z, c, reset=False, dem=None):
        self.x, self.z, self.c, self.dem = x, z, c, dem
        if reset:
            self.home()
        self.update()

    def home(self):
        if len(self.x):
            a, b = self.x.min(), self.x.max()
            u, v = np.percentile(self.z, [.5, 99.5])
            k = min((self.width() - 80) / max(b - a, 1), (self.height() - 60) / max((v - u) * self.exag, 1))
            self.view = [float((a + b) / 2), float((u + v) / 2), max(k, 0.05)]
        self.update()

    def resizeEvent(self, _e):
        self.home()

    def paintEvent(self, _e):
        w, h = self.width(), self.height()
        cx, cz, k = self.view
        kz = k * self.exag
        scale = self.devicePixelRatioF()
        W, H = max(int(round(w * scale)), 1), max(int(round(h * scale)), 1)
        img = np.full((H * W, 3), 255, np.uint8)
        if len(self.x):
            with np.errstate(all="ignore"):
                u, v = (w / 2 + (self.x - cx) * k) * scale, (h / 2 - (self.z - cz) * kz) * scale
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
            if ok.any():
                i = v[ok].astype(np.int64) * W + u[ok].astype(np.int64)
                img[i] = self.c[ok]
                z = np.full(H * W, np.inf, np.float32)
                z[i] = np.arange(len(i), 0, -1, dtype=np.float32)      # 後の点を手前にする
                img = img[spread(z.reshape(H, W), round(self.size_px * scale))[1].ravel()]
        q = QImage(img.tobytes(), W, H, 3 * W, QImage.Format.Format_RGB888)
        q.setDevicePixelRatio(scale)
        g = QPainter(self)
        g.drawImage(0, 0, q)
        f = QFont(self.font())
        f.setPixelSize(11)
        g.setFont(f)
        if not len(self.x):
            g.setPen(QColor("#4a7c65"))
            g.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                       "②で試行範囲を指定すると、断面を表示できます")
            return

        def step(px):
            t = 70 / px
            b = 10 ** np.floor(np.log10(t))
            return float(next(m * b for m in (1, 2, 5, 10) if m * b >= t))
        g.setPen(QPen(QColor(190, 223, 194, 150), 1))
        sx, sz = step(k), step(kz)
        lab = []
        t = np.ceil((cx - w / 2 / k) / sx) * sx
        while t < cx + w / 2 / k:
            X = int(w / 2 + (t - cx) * k)
            g.drawLine(X, 0, X, h)
            lab.append((X + 3, h - 6, f"{t + 0.0:g} m"))
            t += sx
        t = np.ceil((cz - h / 2 / kz) / sz) * sz
        while t < cz + h / 2 / kz:
            Y = int(h / 2 - (t - cz) * kz)
            g.drawLine(0, Y, w, Y)
            lab.append((4, Y - 3, f"{t:g}"))
            t += sz
        if self.dem is not None:
            g.setRenderHint(QPainter.RenderHint.Antialiasing)
            g.setPen(QPen(LINE, 1.6))
            run = []
            for x, z in list(zip(*self.dem)) + [(0, np.nan)]:
                if np.isfinite(z):
                    run.append(QPointF(w / 2 + (x - cx) * k, h / 2 - (z - cz) * kz))
                else:
                    if len(run) > 1:
                        g.drawPolyline(QPolygonF(run))
                    run = []
        g.setPen(QColor("#1e3a2f"))
        for X, Y, s in lab:
            g.drawText(X, Y, s)
        g.drawText(w - 250, 16, f"横軸:距離  縦軸:標高(m)  {len(self.x):,} 点")

    def mousePressEvent(self, e):
        self.last = e.pos()

    def mouseMoveEvent(self, e):
        if self.last is not None:
            d = e.pos() - self.last
            self.last = e.pos()
            self.view[0] -= d.x() / self.view[2]
            self.view[1] += d.y() / (self.view[2] * self.exag)
            self.update()

    def mouseReleaseEvent(self, _e):
        self.last = None

    def mouseDoubleClickEvent(self, _e):
        self.home()

    def wheelEvent(self, e):
        s = 1.0015 ** e.angleDelta().y()
        p = e.position() if hasattr(e, "position") else QPointF(e.pos())
        cx, cz, k = self.view
        kn = float(np.clip(k * s, 0.02, 2000))
        dx, dz = p.x() - self.width() / 2, self.height() / 2 - p.y()
        self.view = [cx + dx / k - dx / kn, cz + (dz / k - dz / kn) / self.exag, kn]
        self.update()
        e.accept()
