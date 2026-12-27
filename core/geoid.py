# -*- coding: utf-8 -*-
"""楕円体高を標高に直すための、ジオイド高（ジオイド2024日本とその周辺）の取得と補間。

国土地理院「ジオイド高計算」のAPIに、点群を囲む格子点の値だけを問い合わせる。
モデルの格子(緯度1分×経度1.5分)と同じ点を使い、間を双一次補間するので、APIの計算と一致する。
標高 = 楕円体高 − (ジオイド高 + 離島などの基準面補正量)
"""
import json
import time

import numpy as np

from .las import LasError, nop

URL = "https://vldb.gsi.go.jp/sokuchi/surveycalc/geoid/calcgh/cgi/geoidcalc.pl"
MODEL = "ジオイド2024日本とその周辺（国土地理院）"
WAIT = 1.2              # 問い合わせの間隔(秒)。APIの制限は10秒間に10回
RETRY = 6
MAX_NODES = 300


def _ask(get, lat, lon, progress, msg):
    """1地点の (ジオイド高, 基準面補正量)。混雑時は待って問い合わせ直す。"""
    err = ""
    for k in range(RETRY):
        t = time.time() + (WAIT if k == 0 else 3 * k)
        while time.time() < t:
            progress(-1, msg if k == 0 else msg + "（混雑のため待っています）")
            time.sleep(.1)
        try:
            r = json.loads(get(f"{URL}?outputType=json&latitude={lat:.8f}&longitude={lon:.8f}"))
        except OSError as e:
            err = str(e)
            if k:                       # 通信の失敗は1回だけやり直す
                break
            continue
        except ValueError:
            err = "返答を読み取れません"
            continue
        o = r.get("OutputData") or {}
        try:
            v = float(o["geoidHeight"]), float(o["HeightReferenceConversion"])
            if abs(v[0]) < 100 and abs(v[1]) < 10:
                return v
            err = "この場所のジオイド高がありません"
        except (KeyError, TypeError, ValueError):
            err = str((r.get("ExportData") or {}).get("ErrMsg", "返答の形式が違います"))
            if not err.startswith("001"):
                break
    raise LasError("国土地理院のサイトからジオイド高を取得できませんでした。\n" + err +
                   "\nインターネット接続を確認し、しばらくしてからもう一度変換してください。")


class Geoid:
    """範囲(経度・緯度)を囲む格子点のジオイド高。呼び出すと、補正量を含む値(m)を返す。"""

    def __init__(self, get, lon0, lat0, lon1, lat1, progress=nop):
        if not (120 <= lon0 <= lon1 <= 160 and 15 <= lat0 <= lat1 <= 50):
            raise LasError("ジオイド2024の範囲（日本とその周辺）の外です。入力の座標系を確認してください。")
        self.i0, self.j0 = int(np.floor(lon0 * 40)), int(np.floor(lat0 * 60))
        self.nx = max(int(np.ceil(lon1 * 40)), self.i0 + 1) - self.i0 + 1
        self.ny = max(int(np.ceil(lat1 * 60)), self.j0 + 1) - self.j0 + 1
        n = self.nx * self.ny
        if n > MAX_NODES:
            raise LasError(f"範囲が広すぎて、ジオイド高を取得できません（格子点 {n:,}、上限 {MAX_NODES}）。\n"
                           "点群を分けて変換してください。")
        self.g = np.zeros((self.ny, self.nx))
        for k in range(n):
            j, i = divmod(k, self.nx)
            self.g[j, i] = _ask(get, (self.j0 + j) / 60, (self.i0 + i) / 40, progress,
                                f"国土地理院からジオイド高を取得しています（{k + 1}/{n + 1}）")[0]
        # 中心でもAPIの値を求め、補間が合っているかを確かめる。補正量は島ごとの値なので中心の値を使う
        lon, lat = (lon0 + lon1) / 2, (lat0 + lat1) / 2
        v, self.shift = _ask(get, lat, lon, progress, f"国土地理院からジオイド高を取得しています（{n + 1}/{n + 1}）")
        self.center = v
        self.error = float(abs(self._geoid(np.array([lon]), np.array([lat]))[0] - v))
        if self.error > .002:
            raise LasError(f"ジオイド高の補間が、国土地理院の計算と {self.error:.3f} m 合いません。")

    def _geoid(self, lon, lat):
        u, v = lon * 40 - self.i0, lat * 60 - self.j0
        i = np.clip(np.floor(u).astype(int), 0, self.nx - 2)
        j = np.clip(np.floor(v).astype(int), 0, self.ny - 2)
        u, v, g = u - i, v - j, self.g
        return ((1 - u) * (1 - v) * g[j, i] + u * (1 - v) * g[j, i + 1]
                + (1 - u) * v * g[j + 1, i] + u * v * g[j + 1, i + 1])

    def __call__(self, lon, lat):
        return self._geoid(lon, lat) + self.shift

    def record(self):
        return dict(geoid=MODEL, geoid_source="国土地理院 ジオイド高計算API",
                    acquired=time.strftime("%Y-%m-%d"), geoid_nodes=int(self.g.size),
                    geoid_height_center_m=round(self.center, 4),
                    height_reference_conversion_m=round(self.shift, 4),
                    formula="標高 = 楕円体高 − (ジオイド高 + 基準面補正量)")
