# -*- coding: utf-8 -*-
"""QGISに同梱されている変換ツール(untwine / pdal_wrench)の呼び出し。"""
import os
import shutil
import subprocess
import sys

from .las import Cancelled, LasError, hide_extra_bytes, nop
from .limits import check_disk


def find(name, extra=()):
    """QGISの実行フォルダから探す。環境変数の指定があれば優先する。"""
    env = {"untwine": "QGIS_UNTWINE_EXECUTABLE", "pdal_wrench": "QGIS_WRENCH_EXECUTABLE"}
    e = os.environ.get(env.get(name, ""), "")
    if e and os.path.isfile(e):
        return e
    exe = name + (".exe" if sys.platform == "win32" else "")
    dirs = list(extra)
    try:
        from qgis.core import QgsApplication
        dirs += [QgsApplication.libexecPath(), QgsApplication.prefixPath(),
                 os.path.join(QgsApplication.prefixPath(), "bin"),
                 os.path.join(QgsApplication.prefixPath(), "lib", "qgis")]
    except ImportError:
        pass
    root = os.environ.get("OSGEO4W_ROOT", "")
    if root:
        dirs += [os.path.join(root, "bin")]
    for d in dirs:
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            return p
    return shutil.which(name)


def run(args, cwd, check=nop):
    """日本語パスの問題を避けるため、作業フォルダに移動し相対パス(英数字)で実行する。"""
    kw = {}
    if sys.platform == "win32":
        # 黒い画面を出さない。ほかの操作が重くならないよう、優先度を「通常以下」にする
        kw["creationflags"] = 0x08000000 | 0x00004000
    log = os.path.join(cwd, "tool.log")
    with open(log, "wb") as f:
        p = subprocess.Popen(args, cwd=cwd, stdout=f, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, **kw)
        if sys.platform != "win32":
            try:
                os.setpriority(os.PRIO_PROCESS, p.pid, 10)
            except OSError:
                pass
        try:
            while True:
                try:
                    p.wait(0.3)
                    break
                except subprocess.TimeoutExpired:
                    check()
        except BaseException:
            p.kill()
            p.wait()
            raise
    with open(log, "rb") as f:
        text = f.read()[-3000:].decode("utf-8", "replace").strip()
    try:
        os.remove(log)
    except OSError:
        pass
    return p.returncode, text


def laz_to_las(src, folder, k, progress=nop):
    """LAZ(COPCを含む)を非圧縮LASに展開する。"""
    exe = find("pdal_wrench")
    if not exe:
        raise LasError("LAZの展開に使うQGISの標準機能（pdal_wrench）が見つかりません。\n"
                       "QGISをインストールし直すか、非圧縮の .las を指定してください。")
    a, b = f"in{k}.laz", f"in{k}.las"
    progress(0, "LAZを展開しています")
    shutil.copyfile(src, os.path.join(folder, a))
    os.chmod(os.path.join(folder, a), 0o644)
    hide_extra_bytes(os.path.join(folder, a))
    rc, text = run([exe, "translate", "--input=" + a, "--output=" + b], folder,
                   lambda: progress(0, "LAZを展開しています"))
    remove(os.path.join(folder, a))
    out = os.path.join(folder, b)
    if rc or not os.path.isfile(out):
        raise LasError("LAZを展開できませんでした: " + os.path.basename(src) + "\n" + text)
    return out


def to_copc(folder, las, copc, progress=nop):
    """作業フォルダ内の las を、QGISが直接開ける COPC(.copc.laz) に変換する。"""
    exe = find("untwine")
    if not exe:
        raise LasError("COPCへの変換に使うQGISの標準機能（untwine）が見つかりません。\n"
                       "QGISをインストールし直してください。")
    msg = "QGISで表示できる形式(COPC)に変換しています"
    tmp = os.path.join(folder, "untwine_tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    # 一時ファイルに元の約2倍を使う
    check_disk(folder, 2.4 * os.path.getsize(os.path.join(folder, las)))
    progress(-1, msg)
    try:
        rc, text = run([exe, "-i", las, "-o", copc, "--temp_dir", "untwine_tmp"], folder,
                       lambda: progress(-1, msg))
    except Cancelled:
        remove(os.path.join(folder, copc))
        raise
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if rc or not os.path.isfile(os.path.join(folder, copc)):
        raise LasError("COPCへの変換に失敗しました。\n" + text)


def remove(p):
    try:
        os.remove(p)
    except OSError:
        pass
