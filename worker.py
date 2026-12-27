# -*- coding: utf-8 -*-
"""時間のかかる処理を、画面を止めずに実行する。"""
import time
import traceback

from qgis.PyQt.QtCore import QThread, pyqtSignal

from .core.las import Cancelled, LasError


class Worker(QThread):
    progress = pyqtSignal(int, str)
    succeeded = pyqtSignal(object)
    failed = pyqtSignal(str, str)       # 利用者向けの文、詳細

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn, self.stop, self._t, self._m = fn, False, 0, ""

    def cancel(self):
        self.stop = True

    def _progress(self, pct, msg=None):
        if self.stop:
            raise Cancelled()
        t = time.monotonic()
        if t - self._t > .15 or (msg and msg != self._m):
            self._t, self._m = t, msg or self._m
            self.progress.emit(int(pct), self._m)

    def run(self):
        try:
            r = self.fn(self._progress)
        except Cancelled:
            self.failed.emit("", "")
        except LasError as e:
            self.failed.emit(str(e), "")
        except MemoryError as e:
            self.failed.emit("メモリが足りません。範囲を狭くするか、メッシュサイズや解像度の値を大きくしてください。"
                             + ("\n" + str(e) if str(e) else ""), "")
        except PermissionError as e:
            self.failed.emit("ファイルに書き込めません。別のソフトやQGISのレイヤで開いていないか"
                             "確認してください。\n" + str(e.filename or e), "")
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}", traceback.format_exc())
        else:
            self.succeeded.emit(r)
