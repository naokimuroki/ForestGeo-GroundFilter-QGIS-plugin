# -*- coding: utf-8 -*-
"""パソコンの空き(メモリ・保存先の容量)を調べ、動作が止まる前に知らせる。

計算の分け方は、どのパソコンでも同じ結果になるように、空きメモリでは変えない。
"""
import os
import shutil
import sys

from .las import LasError

# 一度に扱う量の上限。どの処理も、必要なメモリはおよそ3GB以下に収まる
MAX_CELLS = 24_000_000          # グラウンド抽出で一度に計算する格子の数(1格子 約90バイト)
MAX_POINTS = 12_000_000         # DEM・オルソで一度に読む点数の目安
POINT_BYTES = 110               # 試行範囲の1点あたり
WORK = 3.5e9                    # 全域の処理に見込む空きメモリ


def memory():
    """(使えるメモリ, 全体) をバイトで返す。分からないときは None。"""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                    (n, ctypes.c_ulonglong) for n in ("total", "avail", "a", "b", "c", "d", "e")]
            s = Status()
            s.length = ctypes.sizeof(s)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
                return None
            return s.avail, s.total
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                d = {k: int(v.split()[0]) * 1024 for k, v in (t.split(":", 1) for t in f)}
            return d["MemAvailable"], d["MemTotal"]
    except (OSError, ValueError, KeyError, AttributeError):
        pass
    return None


def trial_points(most):
    """試行範囲に読み込める点数の上限。空きメモリの半分までに収める。"""
    m = memory()
    return most if m is None else int(min(most, max(m[0] * .5 / POINT_BYTES, 1_000_000)))


def short_of_memory():
    """全域の処理に空きメモリが足りないおそれがあれば、空き(GB)を返す。"""
    m = memory()
    return m[0] / 1e9 if m and m[0] < WORK else None


def check_disk(folder, need):
    """保存先の空き容量を確かめる。足りなければ、始める前に止める。"""
    d = os.path.abspath(folder)
    while not os.path.isdir(d) and os.path.dirname(d) != d:
        d = os.path.dirname(d)
    try:
        free = shutil.disk_usage(d).free
    except OSError:
        return
    if free < need:
        raise LasError(f"保存先の空き容量が足りません（空き {free / 1e9:.1f} GB、必要な目安 {need / 1e9:.1f} GB）。\n"
                       "不要なファイルを片付けるか、別のドライブを指定してください。")


def threads():
    """画像の圧縮に使うCPUの数。画面の操作のために2つ残す。"""
    return str(max(1, (os.cpu_count() or 2) - 2))
