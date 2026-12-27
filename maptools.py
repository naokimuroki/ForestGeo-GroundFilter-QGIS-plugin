# -*- coding: utf-8 -*-
"""地図上で試行範囲を描くツール。"""
from qgis.core import QgsGeometry, QgsPointXY, QgsRectangle, QgsWkbTypes
from qgis.gui import QgsMapTool, QgsRubberBand
from qgis.PyQt.QtCore import Qt, pyqtSignal
from qgis.PyQt.QtGui import QColor


def band(canvas, fill=True):
    b = QgsRubberBand(canvas, QgsWkbTypes.PolygonGeometry if fill else QgsWkbTypes.LineGeometry)
    b.setStrokeColor(QColor("#43A28C") if fill else QColor("#F05446"))
    b.setWidth(2 if fill else 3)
    if fill:
        b.setFillColor(QColor(106, 188, 110, 60))
    return b


class AreaTool(QgsMapTool):
    """rect=True: ドラッグで矩形。False: クリックで頂点、右クリックで確定。Escで中止。"""
    finished = pyqtSignal(object)      # 頂点(QgsPointXY)のリスト。中止なら None

    def __init__(self, canvas, rect):
        super().__init__(canvas)
        self.rect, self.pts, self.start = rect, [], None
        self.band = band(canvas)
        self.setCursor(Qt.CursorShape.CrossCursor)

    def _show(self, pts):
        self.band.setToGeometry(QgsGeometry.fromPolygonXY([pts]), None)

    def _box(self, a, b):
        r = QgsRectangle(a, b)
        return [QgsPointXY(r.xMinimum(), r.yMinimum()), QgsPointXY(r.xMaximum(), r.yMinimum()),
                QgsPointXY(r.xMaximum(), r.yMaximum()), QgsPointXY(r.xMinimum(), r.yMaximum())]

    def canvasPressEvent(self, e):
        p = self.toMapCoordinates(e.pos())
        if self.rect:
            if e.button() == Qt.MouseButton.LeftButton:
                self.start = p
            return
        if e.button() == Qt.MouseButton.RightButton:
            if len(self.pts) >= 3:
                self._done(self.pts)
            return
        self.pts.append(p)

    def canvasMoveEvent(self, e):
        p = self.toMapCoordinates(e.pos())
        if self.rect and self.start is not None:
            self._show(self._box(self.start, p))
        elif self.pts:
            self._show(self.pts + [p])

    def canvasReleaseEvent(self, e):
        if self.rect and self.start is not None:
            p = self.toMapCoordinates(e.pos())
            b = self._box(self.start, p)
            self.start = None
            if b[0].distance(b[2]) > 0 and b[0].x() != b[1].x() and b[0].y() != b[2].y():
                self._done(b)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Escape:
            self._done(None)

    def _done(self, pts):
        self.clear()
        self.finished.emit(pts)

    def clear(self):
        self.band.reset(QgsWkbTypes.PolygonGeometry)
        self.pts, self.start = [], None

    def deactivate(self):
        self.clear()
        super().deactivate()
