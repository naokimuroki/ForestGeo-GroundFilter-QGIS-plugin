# -*- coding: utf-8 -*-
import datetime
import json
import os
import re
import shutil
import time

import numpy as np
from qgis.core import (Qgis, QgsBlockingNetworkRequest, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsCsException,
                       QgsDatumTransform, QgsGeometry, QgsMapLayerProxyModel,
                       QgsPointCloudCategory,
                       QgsPointCloudClassifiedRenderer, QgsPointCloudLayer, QgsPointXY,
                       QgsProject, QgsRasterLayer, QgsRectangle, QgsWkbTypes)
from qgis.gui import QgsFileWidget, QgsMapLayerComboBox, QgsProjectionSelectionWidget
from qgis.PyQt.QtCore import QSize, Qt, QUrl
from qgis.PyQt.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter
from qgis.PyQt.QtNetwork import QNetworkRequest
from qgis.PyQt.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QDoubleSpinBox,
                                 QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                                 QHeaderView, QLabel, QListWidget, QMessageBox, QPlainTextEdit,
                                 QProgressBar, QPushButton, QScrollArea, QSlider, QSpinBox,
                                 QSplitter, QTabBar, QTableWidget, QTableWidgetItem, QTabWidget,
                                 QToolButton, QToolTip, QVBoxLayout, QWidget)

from . import maptools, viewer
from .core import ground as gr
from .core import advise, colorize, geoid, las, limits, raster, relief, tools, zones
from .worker import Worker

HERE = os.path.dirname(__file__)
MAX_VIEW = 2_500_000            # 3Dビューに出す最大点数
MAX_TRIAL = 25_000_000          # 試行で読み込む最大点数

VERTICAL = [("標高（変換しない）", "orthometric"), ("楕円体高（ジオイド2024で標高に変換）", "ellipsoidal")]
HELP = {
    "cell": "<b>メッシュサイズ</b><br>はじめに、大まかな地形を推定する際のメッシュの大きさです。"
            "最終的なDEM出力の解像度を念頭に置きながら設定してください。<br>"
            "値を小さくすると、護岸の天端や石など細かい形が残りやすくなりますが、下草などのノイズを地面と誤りやすくなります。<br>"
            "目安：UAVレーザ 0.25〜0.5m、航空レーザ 0.5〜1.0m",
    "slope": "<b>起伏量</b><br>全体の傾斜を差し引いたあとの疑似平面において、グラウンドポイントとして認める段差の大きさです。<br>"
             "値を大きくすると、崖・路肩・石の頂部が残りやすくなります。ただし、低木や建物の一部も残りやすくなります。<br>"
             "なお、解析範囲の傾斜が急斜面であっても、最初に全体の傾斜を差し引いて疑似平面を作るため、"
             "この値をとりわけ大きくする必要はありません。<br>"
             "目安：航空レーザ 0.15、UAVレーザ 0.3、護岸や石を残すなら 0.5 まで引き上げることも検討。",
    "tol": "<b>許容幅</b><br>推定した地表面から上下何mまでをグラウンドポイントとするかです。<br>"
           "試行結果を踏まえ、下草が残るなら小さく（0.1m）、地面の点が抜けるなら大きく（0.3m）します。",
    "max_object": "<b>除去する地物の最大幅</b><br>この幅までの建物などのかたまりを除去します。<br>"
                  "建物の屋根が地面として残るときは、建物の短辺より、この値を大きくします。"
                  "値を大きくしすぎると、尾根や盛土などの平らな地形が削られる場合が増えます。",
    "edge": "<b>TINの最大辺長</b><br>これより長い辺をもつ三角形は作らずに、DEMに空白（NoData）を残します。<br>"
            "建物跡など広い穴も内挿で埋めたいときは大きくします。値を大きくするほど処理時間がかかるほか、仕上がりに三角形が目立ちます。",
    "method": "<b>メッシュ内の代表値</b><br>DEMの1画素に複数のグラウンドポイントがあるときに、どの値でTINを作るかを決めます。<br>"
              "平均：ばらつきが小さくなります。<br>"
              "最低：下草の影響が残る場合は、最低点を使うことで、よりグラウンドに近い点を採用できるようになります。",
    "fill": "<b>穴を埋める幅</b><br>点が無い画素を、この画素数まで近くの色で埋めます。"
            "なお、データ内部のみの処理であり、データの外周は広げません。",
    "crs": "<b>座標系</b><br>入力の座標系は、点群に記録されている座標の種類です。ファイルに記録があれば自動で入ります。<br>"
           "記録がない場合は、提供元の資料で確かめてユーザが入力し、「地図で位置を確認」で正しい場所になっているかを確認してください。<br>"
           "作業する座標系に変換して、以降の処理と出力を行います。高さは「高さの基準」で選びます。",
    "outlier": "<b>離れた点を除く</b><br>入力した点群全体を見て、水平方向に全体幅の1倍、上下方向に3倍を超えて離れた点を除外します。"
               "座標が壊れた点が混ざっていると、範囲が極端に広がり処理できないおそれがあるためです。",
    "cond": "<b>現場の条件</b><br>試行する範囲を指定すると、点群から「傾斜」と「植生」を見積もって、判定結果が自動で入力されます。"
            "この判定結果が実際と異なる場合は、ユーザで選び直してください。<br>"
            "「建物」と「描きたい地形」は、ユーザで選んでください。",
    "vertical": "<b>高さの基準</b><br>元の点群データに記録されている高さの基準を選びます。"
                "作業後の点群・DEMの高さは、ここの選択に応じ、標高基準に統一されます。<br>"
                "標高：元の点群に記録された値をそのまま使います。<br>"
                "楕円体高：国土地理院の「ジオイド2024日本とその周辺」で楕円体高を標高に換算します。<br>"
                "なお、日本では両者に30〜40m前後の差があります。前処理ソフトの出力設定や報告書等の資料で確かめてください。",
    "radius": "<b>探索半径</b><br>周囲のどこまでの地形を見て、谷らしさ（囲まれ具合）を測るかを決めます。<br>"
              "初期値は50mです。例えば、150mとすると、大きな谷や尾根の明暗が強くなります。",
    "gamma": "<b>谷の濃さの調整</b><br>値を小さくすると谷がより暗くなります（例：0.8）。大きくすると明るくなります。"
             "周辺地形に応じて調整してください。",
    "empty": "<b>空白</b><br>点があるメッシュのうち、グラウンドポイントが1つもないメッシュの割合です。<br>"
             "この値が大きいほど、地面の欠けが多いデータであることを示します。",
    "color": "<b>オルソ画像で色付け</b><br>元の点群が色のない点群の場合に、オルソ画像に基づき色を付けます。<br>"
             "GeoTIFFなど、位置の情報をもつ画像を選んでください（複数可）。座標系が点群と違っていても、自動で合わせます。<br>"
             "画像のない範囲の点は、反射強度の明るさを灰色で表します。",
}


class TabBar(QTabBar):
    """番号と名前を2行で示すタブ。5つが横に並びきるよう、名前の長さに合わせて幅を決める。"""

    def _font(self, bold):
        f = QFont(self.font())
        f.setPixelSize(12)
        f.setBold(bold)
        return f

    def tabSizeHint(self, i):
        m = QFontMetrics(self._font(True))
        return QSize(max(m.horizontalAdvance(t) for t in self.tabText(i).split("\n")) + 13, 2 * m.height() + 10)

    minimumTabSizeHint = tabSizeHint

    def paintEvent(self, _e):
        g = QPainter(self)
        g.setRenderHint(QPainter.RenderHint.Antialiasing)
        for i in range(self.count()):
            on = i == self.currentIndex()
            q = self.tabRect(i).adjusted(1, 0, -1, 0)
            g.setPen(Qt.PenStyle.NoPen)
            g.setBrush(QColor("#43A28C" if on else "#BEDFC2"))
            g.drawRoundedRect(q.adjusted(0, 0, 0, 8), 6, 6)
            g.setPen(QColor("#FFFDF6" if on else "#1e3a2f"))
            g.setFont(self._font(on))
            g.drawText(q, Qt.AlignmentFlag.AlignCenter, self.tabText(i))


class InfoButton(QToolButton):
    def __init__(self, key):
        super().__init__()
        self.key = key
        self.setText("ⓘ")
        self.setProperty("kind", "info")
        self.setToolTip(HELP[key])
        self.clicked.connect(lambda: QToolTip.showText(
            self.mapToGlobal(self.rect().bottomLeft()), HELP[self.key], self, self.rect(), 20000))


def button(text, slot, kind=None):
    b = QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    b.setAutoDefault(False)
    b.clicked.connect(lambda _=False: slot())
    return b


def dspin(v, lo, hi, step, dec, suffix="", special=None):
    s = QDoubleSpinBox()
    s.setDecimals(dec)
    s.setRange(lo, hi)
    s.setSingleStep(step)
    s.setSuffix(suffix)
    if special:
        s.setSpecialValueText(special)
    s.setValue(v)
    s.setMinimumWidth(110)
    return s


def row(*items):
    w = QWidget()
    h = QHBoxLayout(w)
    h.setContentsMargins(0, 0, 0, 0)
    for i in items:
        if i is None:
            h.addStretch(1)
        elif isinstance(i, tuple):
            h.addWidget(i[0], i[1])
        else:
            h.addWidget(i)
    return w


def sub(text=""):
    x = QLabel(text)
    x.setProperty("kind", "sub")
    x.setWordWrap(True)
    return x


def stem(path):
    """拡張子と、末尾の「_DEM」を除いた名前。DEMに添えるファイルの名前に使う。"""
    return re.sub(r"_DEM(_\d+)?$", r"\1", os.path.splitext(path)[0])


def _get(url):
    """QGISのネットワーク設定(プロキシなど)を使って読む。"""
    r = QgsBlockingNetworkRequest()
    q = QNetworkRequest(QUrl(url))
    if r.get(q, True) != QgsBlockingNetworkRequest.ErrorCode.NoError:
        raise OSError(r.errorMessage())
    return bytes(r.reply().content()).decode("utf-8", "replace")


def unique(path):
    """同名があれば _2, _3 … を付ける(QGISで開いているファイルを上書きしないため)。"""
    if not os.path.exists(path):
        return path
    base, ext = (path[:-9], ".copc.laz") if path.endswith(".copc.laz") else os.path.splitext(path)
    k = 2
    while os.path.exists(f"{base}_{k}{ext}"):
        k += 1
    return f"{base}_{k}{ext}"


def version():
    with open(os.path.join(HERE, "metadata.txt"), encoding="utf-8") as f:
        return next((t.split("=", 1)[1].strip() for t in f if t.startswith("version=")), "")


def safe(name):
    return "".join("_" if c in '\\/:*?"<>|' else c for c in name).strip() or "pointcloud"


class MainDialog(QDialog):
    def __init__(self, iface, parent=None):
        super().__init__(parent)
        self.iface, self.canvas = iface, iface.mapCanvas()
        self.setWindowTitle("ForestGeo Ground Filter — ３次元点群データからグラウンド抽出・DEM・微地形図を作成")
        self.setWindowIcon(QIcon(os.path.join(HERE, "icon.png")))
        self.setWindowFlags(Qt.WindowType.Window)
        f = QFont()
        f.setFamilies(["Noto Sans JP", "Noto Sans CJK JP", "Yu Gothic UI", "Meiryo"])
        f.setPointSize(9)
        self.setFont(f)
        with open(os.path.join(HERE, "theme.qss"), encoding="utf-8") as q:
            self.setStyleSheet(q.read())
        self.cloud = self.region = self.worker = self.tool = self.prev_tool = None
        self.ov = self.rv = None        # 全体表示用の間引いた点、3D表示用の赤色立体地図
        self.trials, self.adopted, self.buttons = [], None, []
        self.area_band = maptools.band(self.canvas)
        self.sec_band = maptools.band(self.canvas, False)
        self._build()
        self.resize(1240, 780)
        self._enable()

    # ================================================================ 画面
    def _build(self):
        self.tabs = QTabWidget()
        self.tabs.setTabBar(TabBar())
        self.tabs.setMinimumWidth(480)
        for name, w in (("①\nデータ変換", self._tab_convert()), ("②\nパラメータ試行", self._tab_trial()),
                        ("③\n全域処理", self._tab_full()), ("④\nDEM・微地形図作成", self._tab_dem()),
                        ("⑤\n疑似オルソ作成", self._tab_ortho())):
            a = QScrollArea()
            a.setWidgetResizable(True)
            a.setWidget(w)
            self.tabs.addTab(a, name)
        sp = QSplitter(Qt.Orientation.Horizontal)
        sp.addWidget(self.tabs)
        sp.addWidget(self._viewer())
        sp.setStretchFactor(0, 0)
        sp.setStretchFactor(1, 1)
        sp.setSizes([500, 760])
        self.bar = QProgressBar()
        self.bar.setRange(0, 100)
        self.bar.setValue(0)
        self.bar.setFormat("待機中")
        self.b_cancel = button("中止", self._cancel, "light")
        self.b_cancel.setEnabled(False)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(84)
        v = QVBoxLayout(self)
        v.addWidget(sp, 1)
        v.addWidget(row((self.bar, 1), self.b_cancel))
        v.addWidget(self.log)

    def _run_button(self, text, slot, kind="primary"):
        b = button(text, slot, kind)
        self.buttons.append(b)
        return b

    def _tab_convert(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("点群を読み込む")
        q = QVBoxLayout(g)
        self.files = QListWidget()
        self.files.setMaximumHeight(110)
        self.files.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        q.addWidget(sub("LAS / LAZ / COPC。複数入力した場合は、１つに統合されます。"))
        q.addWidget(self.files)
        q.addWidget(row(button("ファイルを追加…", self._add_files, "light"),
                        button("選択を外す", self._remove_files, "light"), None))
        fm = QFormLayout()
        self.crs = QgsProjectionSelectionWidget()
        self.crs.crsChanged.connect(lambda _: self._crs_changed())
        self.k_zone_in = QComboBox()
        self.k_zone_in.addItem("平面直角座標系の系番号で選ぶ…", 0)
        self.k_out = QComboBox()
        self.k_out.addItem("入力のまま（変換しない）", 0)
        for i, (n, t) in enumerate(zones.ZONES, 1):
            self.k_zone_in.addItem(f"第{n}系：{t}", i)
            self.k_out.addItem(f"平面直角座標系 第{n}系（JGD2011）：{t}", i)
        self.k_out.addItem("その他を指定…", -1)
        for w_ in (self.k_zone_in, self.k_out):
            w_.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.k_zone_in.activated.connect(self._zone_in)
        self.k_out.currentIndexChanged.connect(lambda _: self._out_changed())
        self.crs_out = QgsProjectionSelectionWidget()
        self.crs_out.setVisible(False)
        self.crs_out.crsChanged.connect(lambda _: self._out_changed())
        self.c_swap = QCheckBox("XとYを入れ替える")
        self.c_swap.toggled.connect(lambda _: self._crs_changed())
        self.l_crs = sub("ファイルを追加すると、座標系の記録と座標の範囲を調べます。")
        self.l_out = sub()
        self.out_dir = QgsFileWidget()
        self.out_dir.setStorageMode(QgsFileWidget.StorageMode.GetDirectory)
        self.out_dir.setDialogTitle("変換データを保存するフォルダ")
        fm.addRow("入力の座標系", row((self.crs, 1), InfoButton("crs")))
        fm.addRow("", self.k_zone_in)
        fm.addRow("", self.l_crs)
        fm.addRow("", row(self.c_swap, None))
        fm.addRow("", row(button("地図で位置を確認", self._show_place, "light"), None))
        fm.addRow("作業する座標系", self.k_out)
        fm.addRow("", self.crs_out)
        fm.addRow("", self.l_out)
        self.k_vert = QComboBox()
        for t, k in VERTICAL:
            self.k_vert.addItem(t, k)
        self.l_vert = sub()
        fm.addRow("高さの基準", row((self.k_vert, 1), InfoButton("vertical")))
        fm.addRow("", self.l_vert)
        fm.addRow("保存先フォルダ", self.out_dir)
        q.addLayout(fm)
        self.o_files = QgsFileWidget()
        self.o_files.setStorageMode(QgsFileWidget.StorageMode.GetMultipleFiles)
        self.o_files.setFilter("画像 (*.tif *.tiff *.vrt *.jp2 *.jpg *.png);;すべてのファイル (*)")
        self.o_files.setDialogTitle("オルソ画像を選択")
        self.o_files.lineEdit().setPlaceholderText("任意")
        fm.addRow("オルソ画像で色付け", row((self.o_files, 1), InfoButton("color")))
        self.c_outlier = QCheckBox("極端に離れた点を除く")
        self.c_outlier.setChecked(True)
        q.addWidget(row(self.c_outlier, InfoButton("outlier"), None))
        self.c_show = QCheckBox("変換した点群をQGISの地図に追加する")
        self.c_show.setChecked(True)
        q.addWidget(row(self.c_show, None))
        q.addWidget(self._run_button("変換する", self.convert))
        v.addWidget(g)
        g = QGroupBox("変換済みのデータを使う")
        q = QVBoxLayout(g)
        q.addWidget(sub("前回の変換データ（project.json があるフォルダ）を開くと、そのデータで後続の作業を実行できます。"))
        q.addWidget(self._run_button("変換データを開く…", self._open_folder, "light"))
        v.addWidget(g)
        self.l_info = sub("まだ点群を読み込んでいません。")
        v.addWidget(self.l_info)
        v.addStretch(1)
        return w

    def _tab_trial(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("試行する範囲（QGISの地図で指定）")
        q = QVBoxLayout(g)
        q.addWidget(row(self._run_button("四角形", lambda: self._pick(True), "light"),
                        self._run_button("その他多角形", lambda: self._pick(False), "light"),
                        self._run_button("地図の表示範囲", self._pick_extent, "light"), None))
        self.l_area = sub("範囲は未指定です。樹木・法面・平地を含む100〜200m四方が目安です。")
        q.addWidget(self.l_area)
        v.addWidget(g)
        g = QGroupBox("現場の条件（推奨値が下に入ります）")
        q = QGridLayout(g)
        self.k_slope, self.k_veg, self.k_bld, self.k_shape = (QComboBox() for _ in range(4))
        for i, (t, w_, o) in enumerate((("傾斜", self.k_slope, advise.SLOPE), ("植生", self.k_veg, advise.VEG),
                                        ("建物", self.k_bld, advise.BUILDING),
                                        ("描きたい地形", self.k_shape, advise.SHAPE))):
            w_.addItems(o)
            w_.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            w_.activated.connect(lambda _: self._recommend())
            q.addWidget(QLabel(t), i, 0)
            q.addWidget(w_, i, 1)
        q.addWidget(InfoButton("cond"), 0, 2)
        q.setColumnStretch(1, 1)
        self.l_cond = sub("範囲を指定すると、傾斜と植生は点群から見積もられます。")
        q.addWidget(self.l_cond, 4, 0, 1, 3)
        v.addWidget(g)
        g = QGroupBox("パラメータ")
        q = QGridLayout(g)
        self.k_cell = QComboBox()
        self.k_cell.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.p_cell = dspin(.5, .05, 5, .05, 2, " m")
        self.cell_picked = False        # 利用者がメッシュサイズを選んだら、推奨値で書き換えない
        self.k_cell.activated.connect(self._pick_cell)
        self._set_cell(.5)
        self.p_slope = dspin(.3, .05, 3, .05, 2)
        self.p_tol = dspin(.2, .02, 2, .05, 2, " m")
        self.p_obj = dspin(20, 2, 200, 5, 0, " m")
        for i, (t, s, k) in enumerate((("メッシュサイズ", self.p_cell, "cell"),
                                       ("起伏量", self.p_slope, "slope"),
                                       ("許容幅", self.p_tol, "tol"),
                                       ("除去する地物の最大幅", self.p_obj, "max_object")), 1):
            q.addWidget(QLabel(t), i, 0)
            q.addWidget(row((self.k_cell, 1), self.p_cell) if k == "cell" else s, i, 1)
            q.addWidget(InfoButton(k), i, 2)
        q.setColumnStretch(1, 1)
        q.addWidget(self._run_button("このパラメータで試行", self.trial), 5, 0, 1, 3)
        q.addWidget(self._run_button("起伏・許容幅を変えた4通りをまとめて試行", self.trial4, "light"), 6, 0, 1, 3)
        v.addWidget(g)
        g = QGroupBox("試行結果（行を選ぶと右のビューワに表示）")
        q = QVBoxLayout(g)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["メッシュ", "起伏量", "許容幅", "最大\n地物幅", "地面", "空白", "秒"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(36)
        self.table.verticalHeader().setMinimumWidth(26)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setMinimumHeight(170)
        self.table.itemSelectionChanged.connect(self._select_trial)
        q.addWidget(self.table)
        q.addWidget(row(self._run_button("選んだ試行を採用", self.adopt),
                        InfoButton("empty"), None, button("一覧を消去", lambda: self._clear_trials(), "light")))
        v.addWidget(g, 1)
        return w

    def _tab_full(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("全域をフィルタリング")
        q = QVBoxLayout(g)
        self.l_adopt = QLabel("採用したパラメータはまだありません。")
        self.l_adopt.setWordWrap(True)
        q.addWidget(self.l_adopt)
        q.addWidget(row(self._run_button("②の入力欄の値を採用", self._adopt_inputs, "light"), None))
        self.o_all = QCheckBox("全点（グラウンド=2、グラウンド以外=1）")
        self.o_gnd = QCheckBox("グラウンドのみ")
        self.o_non = QCheckBox("グラウンド以外のみ")
        self.o_all.setChecked(True)
        self.o_gnd.setChecked(True)
        q.addWidget(sub("保存する点群（COPC形式 .copc.laz、QGISやCloudCompareで開けます）"))
        for c in (self.o_all, self.o_gnd, self.o_non):
            q.addWidget(row(c, None))
        self.o_las = QCheckBox("非圧縮の .las も保存する")
        self.o_show = QCheckBox("結果をQGISの地図に追加する")
        self.o_show.setChecked(True)
        q.addWidget(row(self.o_las, None))
        q.addWidget(row(self.o_show, None))
        q.addWidget(self._run_button("全域をフィルタリング", self.full))
        self.l_full = sub()
        q.addWidget(self.l_full)
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _tab_dem(self):
        w = QWidget()
        v = QVBoxLayout(w)

        def grid(title, items, first=0):
            g = QGroupBox(title)
            q = QGridLayout(g)
            for i, (t, s, k) in enumerate(items, first):
                q.addWidget(QLabel(t), i, 0)
                q.addWidget(s, i, 1)
                if k:
                    q.addWidget(InfoButton(k), i, 2)
            q.setColumnStretch(1, 1)
            v.addWidget(g)
            return q
        self.d_res = dspin(.5, .05, 50, .05, 2, " m")
        self.d_edge = dspin(20, 1, 200, 5, 0, " m")
        self.d_method = QComboBox()
        self.d_method.addItem("平均", "mean")
        self.d_method.addItem("最低", "min")
        self.l_height = sub("—")
        self.d_path = self._save_widget("DEMの保存先")
        q = grid("グラウンドポイントからDEMを作成（TIN内挿）", (
            ("解像度", self.d_res, None), ("TINの最大辺長", self.d_edge, "edge"),
            ("メッシュ内の代表値", self.d_method, "method"), ("高さの基準", self.l_height, None),
            ("保存先（GeoTIFF）", self.d_path, None)))
        self.c_rrim = QCheckBox("MPI赤色立体地図も一緒に作成")
        self.c_rrim.setChecked(True)
        q.addWidget(row(self.c_rrim, None), 5, 0, 1, 3)
        q.addWidget(self._run_button("DEMを作成", self.make_dem), 6, 0, 1, 3)
        self.l_dem = sub("先に「③ 全域処理」でフィルタリングしてください。")
        q.addWidget(self.l_dem, 7, 0, 1, 3)

        self.m_radius = dspin(50, 5, 2000, 10, 0, " m")
        self.m_gamma = dspin(1, .3, 3, .1, 1)
        self.m_dem = QgsMapLayerComboBox()
        self.m_dem.setFilters(QgsMapLayerProxyModel.Filter.RasterLayer)
        q = grid("MPI赤色立体地図を作成", (
            ("探索半径", self.m_radius, "radius"), ("谷の濃さの調整", self.m_gamma, "gamma"),
            ("DEM", self.m_dem, None)))
        q.addWidget(self._run_button("選んだDEMからMPI赤色立体地図だけ作る", self.make_rrim, "light"), 3, 0, 1, 3)
        self.l_rrim = sub()
        q.addWidget(self.l_rrim, 4, 0, 1, 3)
        v.addStretch(1)
        return w

    def _tab_ortho(self):
        w = QWidget()
        v = QVBoxLayout(w)
        g = QGroupBox("点群の色から疑似オルソ画像を作成")
        q = QGridLayout(g)
        q.addWidget(sub("フィルタリング前の点群（①の変換データ）を真上から見た画像です。"
                        "色がない点群では、反射強度の白黒画像になります。"), 0, 0, 1, 3)
        self.r_res = dspin(.1, .01, 10, .05, 2, " m")
        self.r_fill = QSpinBox()
        self.r_fill.setRange(0, 20)
        self.r_fill.setValue(3)
        self.r_fill.setSuffix(" 画素")
        self.r_path = self._save_widget("疑似オルソ画像の保存先")
        for i, (t, s, k) in enumerate((("解像度", self.r_res, None), ("穴を埋める幅", self.r_fill, "fill"),
                                       ("保存先（GeoTIFF）", self.r_path, None)), 1):
            q.addWidget(QLabel(t), i, 0)
            q.addWidget(s, i, 1)
            if k:
                q.addWidget(InfoButton(k), i, 2)
        q.setColumnStretch(1, 1)
        q.addWidget(self._run_button("疑似オルソ画像を作成", self.make_ortho), 5, 0, 1, 3)
        self.l_ortho = sub()
        q.addWidget(self.l_ortho, 6, 0, 1, 3)
        v.addWidget(g)
        v.addStretch(1)
        return w

    def _save_widget(self, title):
        s = QgsFileWidget()
        s.setStorageMode(QgsFileWidget.StorageMode.SaveFile)
        s.setFilter("GeoTIFF (*.tif)")
        s.setDialogTitle(title)
        return s

    def _viewer(self):
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(4, 0, 0, 0)
        self.v_scope = QComboBox()
        self.v_scope.addItems(["全体", "試行範囲", "MPI赤色立体地図"])
        self.v_color = QComboBox()
        for t, k in (("写真の色", "rgb"), ("標高", "height"), ("分類結果", "class"), ("パラメータ比較", "diff")):
            self.v_color.addItem(t, k)
        self.v_show = QComboBox()
        self.v_show.addItems(["全点", "グラウンドのみ", "グラウンド以外のみ"])
        self.v_other = QComboBox()
        self.v_other.setMinimumWidth(92)
        self.v_exag = dspin(1, .5, 10, .5, 1, " 倍")
        self.v_size = QSpinBox()
        self.v_size.setRange(1, 10)
        self.v_size.setValue(4)
        for c in (self.v_exag, self.v_size):
            c.setMinimumWidth(64)
        self.v_scope.currentIndexChanged.connect(lambda _: self._refresh(True))
        for c in (self.v_color, self.v_show, self.v_other):
            c.currentIndexChanged.connect(lambda _: self._refresh(False))
        self.v_exag.valueChanged.connect(self._view_style)
        self.v_size.valueChanged.connect(self._view_style)
        v.addWidget(row(QLabel("表示"), self.v_scope, QLabel("表示色"), self.v_color, QLabel("表示対象"), self.v_show,
                        QLabel("比較パラメータ"), self.v_other, None))
        self.legend = QLabel()
        v.addWidget(row(QLabel("高さ強調"), self.v_exag, QLabel("点表示の大きさ"), self.v_size, self.legend, None))
        self.view3d = viewer.CloudView()
        self.section = viewer.SectionView()
        self.s_angle = QSlider(Qt.Orientation.Horizontal)
        self.s_angle.setRange(0, 179)
        self.s_angle.setValue(0)
        self.s_pos = QSlider(Qt.Orientation.Horizontal)
        self.s_pos.setRange(0, 1000)
        self.s_pos.setValue(500)
        self.s_width = dspin(.5, .1, 20, .1, 1, " m")
        self.l_angle = QLabel()
        self.l_angle.setMinimumWidth(40)
        self.s_angle.valueChanged.connect(lambda _: self._draw_section(True))
        self.s_pos.valueChanged.connect(lambda _: self._draw_section(False))
        self.s_width.valueChanged.connect(lambda _: self._draw_section(False))
        lower = QWidget()
        q = QVBoxLayout(lower)
        q.setContentsMargins(0, 0, 0, 0)
        q.addWidget(row(QLabel("断面の向き"), (self.s_angle, 1), self.l_angle, QLabel("断面の位置"), (self.s_pos, 2),
                        QLabel("断面の厚み"), self.s_width))
        q.addWidget(self.section, 1)
        sp = QSplitter(Qt.Orientation.Vertical)
        sp.addWidget(self.view3d)
        sp.addWidget(lower)
        sp.setStretchFactor(0, 3)
        sp.setStretchFactor(1, 2)
        sp.setSizes([420, 260])
        v.addWidget(sp, 1)
        return w

    # ================================================================ 共通
    def say(self, text):
        self.log.appendPlainText(time.strftime("%H:%M:%S ") + text)

    def warn(self, text):
        self.say(text.replace("\n", " "))
        QMessageBox.warning(self, "ForestGeo Ground Filter", text)

    def _enable(self):
        busy = self.worker is not None
        for b in self.buttons:
            b.setEnabled(not busy)
        self.b_cancel.setEnabled(busy)
        for i in range(1, 5):
            self.tabs.setTabEnabled(i, self.cloud is not None)

    def start(self, title, fn, done):
        """fn(progress) を裏で実行し、終わったら done(結果) を画面側で呼ぶ。"""
        if self.worker is not None:
            return
        self.say(title + " を開始しました")
        gb = limits.short_of_memory()
        if gb is not None:
            self.say(f"空きメモリが少なくなっています（空き {gb:.1f} GB）。動作が遅い場合は、ほかのソフトを閉じてください。")
        t0 = time.time()
        w = self.worker = Worker(fn, self)

        def progress(p, m):
            self.bar.setRange(0, 0 if p < 0 else 100)
            self.bar.setValue(max(p, 0))
            self.bar.setFormat(f"{m}  %p%" if p >= 0 else m)

        def finish(state):
            w.wait()
            self.worker = None
            w.deleteLater()
            self.bar.setRange(0, 100)
            self.bar.setValue(100 if state == "完了" else 0)
            self.bar.setFormat(f"{title}：{state}（{time.time() - t0:.0f}秒）")
            self._enable()

        def ok(r):
            finish("完了")
            self.say(f"{title} が終わりました（{time.time() - t0:.0f}秒）")
            done(r)

        def ng(msg, detail):
            finish("失敗" if msg else "中止")
            if msg:
                if detail:
                    self.log.appendPlainText(detail)
                self.warn(msg)
            else:
                self.say(title + " を中止しました")
        w.progress.connect(progress)
        w.succeeded.connect(ok)
        w.failed.connect(ng)
        self._enable()
        w.start(Worker.Priority.LowPriority)        # 画面の操作を優先する

    def _cancel(self):
        if self.worker is not None:
            self.worker.cancel()
            self.bar.setFormat("中止しています…")

    def shutdown(self):
        if self.worker is not None:
            self.worker.cancel()
            self.worker.wait(20000)
        if self.tool is not None:
            self.canvas.unsetMapTool(self.tool)
        for b in (self.area_band, self.sec_band):
            self.canvas.scene().removeItem(b)

    def showEvent(self, e):
        self.area_band.show()
        self.sec_band.show()
        super().showEvent(e)

    def closeEvent(self, e):
        self.area_band.hide()
        self.sec_band.hide()
        super().closeEvent(e)

    def _group(self):
        root = QgsProject.instance().layerTreeRoot()
        n = "点群_" + self.cloud.name
        return root.findGroup(n) or root.insertGroup(0, n)

    def _add(self, layer):
        if not layer.isValid():
            self.warn("地図に追加できませんでした: " + layer.source())
            return False
        QgsProject.instance().addMapLayer(layer, False)
        self._group().insertLayer(0, layer)
        return True

    def _add_cloud(self, path, name, classes=None):
        lyr = QgsPointCloudLayer(path, name, "copc")
        if lyr.isValid() and classes:
            lyr.setRenderer(QgsPointCloudClassifiedRenderer("Classification", [
                QgsPointCloudCategory(c, QColor(*rgb), t) for c, rgb, t in classes]))
        return self._add(lyr)

    # ================================================================ ① 変換
    def _add_files(self):
        fs, _ = QFileDialog.getOpenFileNames(self, "点群を選択", "", "点群 (*.las *.laz *.LAS *.LAZ)")
        self.add_files(fs)

    def add_files(self, fs):
        have = {self.files.item(i).text() for i in range(self.files.count())}
        for f in fs:
            if f not in have:
                self.files.addItem(f)
        if fs:
            self._read_header()

    def _headers(self):
        out = []
        for i in range(self.files.count()):
            out.append(las.Source(self.files.item(i).text(), header_only=True))
        return out

    def _read_header(self):
        """座標系の記録と座標の範囲を読む。"""
        try:
            hs = self._headers()
        except (las.LasError, OSError) as e:
            self.box = None
            return self.warn(str(e))
        b = np.array([h.bounds for h in hs])
        self.box = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
        found = []
        for h in hs:
            c = QgsCoordinateReferenceSystem()
            if h.wkt:
                c = QgsCoordinateReferenceSystem.fromWkt(h.wkt)
            if not c.isValid() and h.epsg:
                c = QgsCoordinateReferenceSystem.fromEpsgId(h.epsg)
            found.append(c)
        ok = [c for c in found if c.isValid()]
        self.crs_note = ""
        if any(c != ok[0] for c in ok[1:]):
            self.crs_note = "<b>ファイルごとに座標系の記録が違います。同じ座標系のものだけを選んでください。</b><br>"
        elif ok and len(ok) < len(found):
            self.crs_note = "座標系の記録がないファイルが混ざっています。同じ座標系として扱います。<br>"
        elif not ok:
            self.crs_note = "<b>ファイルに座標系の記録がありません。</b>資料で確かめて選んでください。<br>"
        self.crs_mixed = any(c != ok[0] for c in ok[1:])
        if ok and not self.crs.crs().isValid():
            self.crs.setCrs(ok[0])
            self.say(f"座標系をファイルから読み取りました: {ok[0].userFriendlyIdentifier()}")
        self._height_hint([h.wkt for h in hs])
        self._crs_changed()

    def _height_hint(self, wkts):
        """高さの種類がファイルに記録されていれば選んでおく。"""
        name = [m.group(1) for m in (re.search(r'VERT(?:_CS|CRS)\s*\[\s*"([^"]+)"', w or "", re.I) for w in wkts) if m]
        if len(name) == len(wkts) and len(set(name)) == 1:
            k = "ellipsoidal" if "ellips" in name[0].lower() else "orthometric"
            self.k_vert.setCurrentIndex(self.k_vert.findData(k))
            self.l_vert.setText(f"ファイルの記録「{name[0]}」から選びました。")
        else:
            self.l_vert.setText("ファイルに高さの基準の記録がありません。資料で確かめて選んでください。")

    def _zone_in(self, i):
        if i > 0:
            self.crs.setCrs(QgsCoordinateReferenceSystem.fromEpsgId(zones.epsg(i)))

    def _box_in(self):
        """入力の範囲(XとYの入れ替えを反映)。"""
        if getattr(self, "box", None) is None:
            return None
        x0, y0, x1, y1 = self.box
        return (y0, x0, y1, x1) if self.c_swap.isChecked() else (x0, y0, x1, y1)

    def _lonlat(self):
        """入力範囲の中心の経度・緯度。求められなければ None。"""
        b, c = self._box_in(), self.crs.crs()
        if b is None or not c.isValid():
            return None
        t = QgsCoordinateTransform(c, QgsCoordinateReferenceSystem("EPSG:6668"), QgsProject.instance())
        try:
            p = t.transform(QgsPointXY((b[0] + b[2]) / 2, (b[1] + b[3]) / 2))
        except QgsCsException:
            return None
        return (p.x(), p.y()) if np.isfinite([p.x(), p.y()]).all() else None

    def _crs_changed(self):
        """入力の座標系が決まったら、場所から平面直角座標系の系を選ぶ。"""
        b = self._box_in()
        if b is None:
            return
        c = self.crs.crs()
        text = self.crs_note + (f"座標の範囲 X {b[0]:,.1f}〜{b[2]:,.1f}、Y {b[1]:,.1f}〜{b[3]:,.1f}<br>")
        if not c.isValid():
            self.l_crs.setText(text + zones.hint(*b))
            self.l_out.setText("")
            return
        p = self._lonlat()
        zone, sure = zones.guess(*p) if p else (0, False)
        if p is None or not zone:
            text += "<b>この座標系では、位置が日本の範囲に入りません。</b>座標系やXとYの順（測量座標か数学座標か）を確かめてください。"
        else:
            text += f"位置：東経 {p[0]:.4f}°、北緯 {p[1]:.4f}°"
        self.l_crs.setText(text)
        code = int(c.postgisSrid())
        same = 6669 <= code <= 6687
        self.k_out.setCurrentIndex(0 if same or not zone else zone)
        self.zone_note = ""
        if same and zone and zones.epsg(zone) != code:
            self.zone_note = f"<b>位置からは第{zone}系の地域と思われます。系番号を確かめてください。</b><br>"
        elif not same and zone:
            self.zone_note = f"位置から第{zone}系を選びました。" + (
                "" if sure else "<b>県境の近くなので、系が正しいか確かめてください。</b>") + "<br>"
        self._out_changed()

    def _target(self):
        i = self.k_out.currentData()
        if i == 0:
            return self.crs.crs()
        return self.crs_out.crs() if i < 0 else QgsCoordinateReferenceSystem.fromEpsgId(zones.epsg(i))

    def _operation(self, a, b):
        """座標変換の内容。(説明, 警告, 記録用の辞書)"""
        ops = QgsDatumTransform.operations(a, b)
        ct = QgsCoordinateTransform(a, b, QgsProject.instance())
        use = ct.instantiatedCoordinateOperationDetails()
        rec = dict(source_crs=a.authid() or "custom", target_crs=b.authid() or "custom",
                   operation=use.name, accuracy_m=use.accuracy if use.accuracy >= 0 else None,
                   proj=use.proj, height="変更なし")
        warn = ""
        if ops and not ops[0].isAvailable:
            g = "、".join(x.shortName for x in ops[0].grids if not x.isAvailable)
            warn = ("<b>この変換に必要な補正ファイルがQGISにありません" + (f"（{g}）" if g else "")
                    + "。</b>簡易な変換になり、測地系の違いによるずれ（数十cm〜数百m）が残ることがあります。")
            rec["warning"] = "必要な補正ファイルなし: " + g
        return use.name, warn, rec

    def _out_changed(self):
        self.crs_out.setVisible(self.k_out.currentData() == -1)
        a, b = self.crs.crs(), self._target()
        if not a.isValid() or getattr(self, "box", None) is None:
            return
        text = getattr(self, "zone_note", "")
        if not b.isValid():
            text += "作業する座標系を指定してください。"
        elif b.isGeographic():
            text += "<b>緯度経度のままでは処理できません。平面直角座標系を選んでください。</b>"
        elif a != b:
            name, warn, _ = self._operation(a, b)
            text += f"変換：{a.authid()} → {b.authid()}" + (("<br>" + warn) if warn else "")
        self.l_out.setText(text)

    def _show_place(self):
        """変換の前に、点群の範囲を地図に描いて位置を確かめる。"""
        b, c = self._box_in(), self.crs.crs()
        if b is None:
            return self.warn("先に点群ファイルを追加してください。")
        if not c.isValid():
            return self.warn("入力の座標系を選んでください。")
        prj = QgsProject.instance()
        if not self.canvas.mapSettings().destinationCrs().isValid() or not prj.mapLayers():
            dst = self._target() if self._target().isValid() and not self._target().isGeographic() else c
            prj.setCrs(dst)
            self.canvas.setDestinationCrs(dst)
        g = QgsGeometry.fromPolygonXY([[QgsPointXY(b[0], b[1]), QgsPointXY(b[2], b[1]),
                                        QgsPointXY(b[2], b[3]), QgsPointXY(b[0], b[3])]])
        try:
            g.transform(QgsCoordinateTransform(c, self.canvas.mapSettings().destinationCrs(), prj))
        except QgsCsException:
            return self.warn("この座標系では位置を計算できません。座標系を確かめてください。")
        self.area_band.setToGeometry(g, None)
        r = g.boundingBox()
        r.scale(3)
        self.canvas.setExtent(r)
        self.canvas.refresh()
        self.say("点群の範囲を地図に緑の枠で示しました。地理院地図などを背景に、正しい場所か確かめてください。"
                 + ("" if prj.mapLayers() else "（背景の地図レイヤがありません）"))

    def _remove_files(self):
        for i in self.files.selectedItems():
            self.files.takeItem(self.files.row(i))
        if self.files.count():
            self._read_header()
        else:
            self.box = None
            self.crs.setCrs(QgsCoordinateReferenceSystem())
            self.l_crs.setText("ファイルを追加すると、座標系の記録と座標の範囲を調べます。")
            self.l_out.setText("")

    def convert(self):
        paths = [self.files.item(i).text() for i in range(self.files.count())]
        out = self.out_dir.filePath().strip()
        src_crs, crs = self.crs.crs(), self._target()
        if not paths:
            return self.warn("点群ファイルを追加してください。")
        if not out or not os.path.isdir(out):
            return self.warn("保存先フォルダを指定してください。")
        if getattr(self, "crs_mixed", False):
            return self.warn("座標系の異なるファイルが混ざっています。同じ座標系のものだけを選んでください。")
        if not src_crs.isValid():
            return self.warn("入力の座標系を選んでください。\nファイルに記録がない場合は、提供元の資料で確かめてください。")
        if not crs.isValid():
            return self.warn("作業する座標系を指定してください。")
        if crs.isGeographic() or crs.mapUnits() != Qgis.DistanceUnit.Meters:
            return self.warn("作業する座標系には、平面直角座標系やUTMなど、単位がメートルのものを選んでください。")
        ell = self.k_vert.currentData() == "ellipsoidal"
        photos = self._photos(crs)
        if photos is None:
            return
        exact, op = None, dict(source_crs=src_crs.authid() or "custom", target_crs=crs.authid() or "custom",
                               operation="変換なし", height="変更なし")
        if src_crs != crs:
            _, warn, op = self._operation(src_crs, crs)
            if warn and QMessageBox.question(
                    self, "ForestGeo Ground Filter", warn.replace("<b>", "").replace("</b>", "")
                    + "\n\nこのまま変換しますか？") != QMessageBox.StandardButton.Yes:
                return
            exact = self._point_transform(QgsCoordinateTransform(src_crs, crs, QgsProject.instance()))
        vert, geo = dict(datum="orthometric", method="変換なし（元の値が標高）"), None
        if ell:
            lonlat = QgsCoordinateTransform(crs, QgsCoordinateReferenceSystem("EPSG:6668"), QgsProject.instance())
            lonlat.setBallparkTransformsAreAppropriate(True)

            def to_ll(x, y):
                q = [lonlat.transform(QgsPointXY(a, b)) for a, b in zip(x.tolist(), y.tolist())]
                return np.array([p.x() for p in q]), np.array([p.y() for p in q])

            def geo(x0, y0, x1, y1, progress):
                lon, lat = to_ll(np.array([x0, x1, x0, x1]), np.array([y0, y0, y1, y1]))
                g = geoid.Geoid(_get, lon.min(), lat.min(), lon.max(), lat.max(), progress)
                vert.update(g.record(), method="楕円体高から標高に変換")
                return lambda x, y: g(*to_ll(x, y))
        geographic, swap = src_crs.isGeographic(), self.c_swap.isChecked()
        wkt = crs.toWkt(QgsCoordinateReferenceSystem.WKT1_GDAL)
        base = os.path.basename(paths[0])
        for x in (".copc.laz", ".laz", ".las"):
            if base.lower().endswith(x):
                base = base[:-len(x)]
                break
        name = safe(base)
        folder = unique(os.path.join(out, name + "_pointcloud"))
        drop = self.c_outlier.isChecked()

        def job(progress):
            os.makedirs(folder)
            try:
                return convert(progress)
            except BaseException:
                shutil.rmtree(folder, ignore_errors=True)      # 途中のファイルを残さない
                raise

        def convert(progress):
            tmp, src = [], []
            try:
                for k, p in enumerate(paths):
                    if las.is_laz(p):
                        p = tools.laz_to_las(p, folder, k, progress)
                        tmp.append(p)
                    src.append(p)
                meta = las.normalize(src, folder, wkt, drop, name=name, exact=exact,
                                     geographic=geographic, swap=swap,
                                     geoid=(lambda *b: geo(*b, progress)) if geo else None, color=bool(photos),
                                     progress=lambda p, m=None: progress(p * .6, m))
                # 記録には、展開した一時ファイルではなく元のファイル名を残す
                meta["sources"] = [os.path.abspath(p) for p in paths]
                op["interpolation_error_m"] = meta["transform_error_m"]
                op["swapped_xy"] = swap
                op["height"] = vert["method"]
                meta["coordinate_operation"] = op
                meta["vertical"] = vert
                las.save_meta(folder, meta)
                if photos:
                    self._paint(folder, meta, photos, progress)
            finally:
                for p in tmp:
                    tools.remove(p)
            tools.to_copc(folder, "points.las", "points.copc.laz", progress)
            return self._load_job(folder, progress)
        self.start("変換", job, lambda r: self._loaded(r, self.c_show.isChecked()))

    def _photos(self, crs):
        """色付けに使う画像を開く。(画像, 点群の座標 → 画像の座標) の一覧。使えないときは None。"""
        out = []
        box = self._box_in()
        prj = QgsProject.instance()
        if box is None:
            return out
        for p in QgsFileWidget.splitFilePaths(self.o_files.filePath().strip()):
            try:
                o = colorize.Ortho(p)
            except las.LasError as e:
                self.warn(str(e))
                return None
            c = QgsCoordinateReferenceSystem.fromWkt(o.wkt) if o.wkt else QgsCoordinateReferenceSystem()
            if not c.isValid():
                self.say(f"{o.name} に座標系の記録がないため、作業する座標系と同じとみなします。")
                c = crs
            fn = None
            if c != crs:
                fn = self._point_transform(QgsCoordinateTransform(crs, c, prj))
            try:
                r = QgsCoordinateTransform(self.crs.crs(), c, prj).transformBoundingBox(QgsRectangle(*box))
                hit = r.intersects(QgsRectangle(*o.box))
            except QgsCsException:
                hit = False
            if not hit:
                self.warn("オルソ画像が点群の範囲と重なりません: " + o.name + "\n画像の座標系と、点群の座標系を確かめてください。")
                return None
            out.append((o, fn))
        return out

    @staticmethod
    def _point_transform(ct):
        """QGISの座標変換を、配列をまとめて変換する関数にする。変換できない点は NaN。"""
        ct.setBallparkTransformsAreAppropriate(True)

        def fn(x, y):
            out = np.empty((2, len(x)))
            for i, (a, b) in enumerate(zip(x.tolist(), y.tolist())):
                try:
                    q = ct.transform(QgsPointXY(a, b))
                    out[0, i], out[1, i] = q.x(), q.y()
                except QgsCsException:
                    out[:, i] = np.nan
            return out
        return fn

    @staticmethod
    def _paint(folder, meta, photos, progress):
        names = "、".join(o.name for o, _ in photos)
        if not meta["color_blank"]:
            meta["notes"].append("点群に色があるため、オルソ画像は使いませんでした。")
        else:
            share = colorize.colorize(las.Cloud(folder), photos, progress)
            if not share:
                raise las.LasError("オルソ画像に、点群と重なる色がありません。画像の範囲と座標系を確かめてください。")
            meta["color_source"] = dict(images=[o.name for o, _ in photos], share=round(share, 4))
            meta["notes"].append(f"オルソ画像から {share * 100:.1f}% の点に色を付けました（{names}）。"
                                 + ("" if share > .9995 else "残りの点は、反射強度に基づき灰色で表しています。"))
        las.save_meta(folder, meta)

    def _open_folder(self):
        d = QFileDialog.getExistingDirectory(self, "変換データのフォルダ（project.json があるフォルダ）")
        if d:
            self.open_folder(d)

    def open_folder(self, d):
        if not os.path.isfile(os.path.join(d, "project.json")):
            return self.warn("変換データのフォルダではありません（project.json がありません）。")
        self.start("読み込み", lambda p: self._load_job(d, p), lambda r: self._loaded(r, False))

    @staticmethod
    def _load_job(folder, progress):
        progress(-1, "3D表示用の点を読み込んでいます")
        c = las.Cloud(folder)
        i, a = c.sample(MAX_VIEW)
        o = np.random.default_rng(0).permutation(len(i))
        i, a = i[o], a[o]
        rv = None
        r = c.meta.get("relief")
        if r:
            try:
                rv = MainDialog._relief_view(c, *(os.path.join(folder, r[k]) for k in ("dem", "rrim")))
            except (las.LasError, RuntimeError):
                rv = None               # 消された・動かされた場合は表示しないだけ
        return c, i, MainDialog._points(c, a), rv

    @staticmethod
    def _relief_view(c, dem, rrim):
        """赤色立体地図を、DEMの高さを持つ点として3Dビューに出せる形にする。"""
        z, rgb, x0, y1, res = relief.surface(dem, rrim, MAX_VIEW)
        o = (c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2
        r, k = np.nonzero(np.isfinite(z))
        if not len(r):
            raise las.LasError("DEMに値がありません。")
        m = np.random.default_rng(0).permutation(len(r))
        r, k = r[m], k[m]
        p = np.column_stack([x0 - o[0] + (k + .5) * res, y1 - o[1] - (r + .5) * res, z[r, k]]).astype(np.float32)
        return dict(p=p, rgb=rgb[r, k], z=z, x0=x0 - o[0], y1=y1 - o[1], res=res)

    @staticmethod
    def _points(c, a):
        x, y, z = c.xyz(a)
        origin = np.array([(c.x0 + c.x1) / 2, (c.y0 + c.y1) / 2, 0])
        rgb = None
        if c.rgb:
            rgb = np.column_stack([a["r"] >> 8, a["g"] >> 8, a["b"] >> 8]).astype(np.uint8)
        else:
            t = a["inten"].astype(np.float32)
            lo, hi = np.percentile(t[::max(1, len(t) // 100_000)], [1, 99]) if len(t) else (0, 1)
            t = np.clip((t - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
            rgb = np.column_stack([t, t, t])
        return dict(p=np.column_stack([x - origin[0], y - origin[1], z]).astype(np.float32), rgb=rgb)

    def _loaded(self, r, show):
        self.cloud, i, d, self.rv = r
        c = self.cloud
        self.region = self.measured = None
        self.area_band.reset(QgsWkbTypes.PolygonGeometry)
        self.sec_band.reset(QgsWkbTypes.LineGeometry)
        self._clear_trials(False)
        g = c.ground()
        d["idx"], d["g"] = i, None if g is None else np.asarray(g[i])
        self.ov = d
        k = c.density()
        self.cell_picked = False
        self.r_res.setValue(raster.auto_ortho_res(k))
        self.d_res.setValue(1.0 if k < advise.SPARSE else .5)
        self._recommend()
        self.l_info.setText(
            f"<b>{c.name}</b><br>点数 {c.n:,} ／ 範囲 {c.x1 - c.x0:.0f} × {c.y1 - c.y0:.0f} m<br>"
            f"標高 {c.meta['zrange'][0]:.1f}〜{c.meta['zrange'][1]:.1f} m ／ 密度 約{k:.0f} 点/m²"
            f" ／ 色 {'あり' if c.rgb else 'なし'}<br>座標系 {self._crs().userFriendlyIdentifier()}<br>{c.folder}"
            + "".join("<br>・" + n for n in c.meta["notes"]))
        z = c.meta["zrange"]
        self.say(f"{c.name}：点数 {c.n:,}、範囲 {c.x1 - c.x0:.0f} × {c.y1 - c.y0:.0f} m、"
                 f"標高 {z[0]:.1f}〜{z[1]:.1f} m、密度 約{k:.0f} 点/m²")
        for n in c.meta["notes"]:
            self.say(n)
        self.adopted = c.meta.get("adopted")
        self._show_adopted()
        self.l_full.setText("" if g is None else f"前回の結果があります：グラウンド {int(np.sum(g)):,} 点")
        self.l_dem.setText("先に「③ 全域処理」でフィルタリングしてください。" if g is None else "")
        for wd, t in ((self.d_path, "DEM"), (self.r_path, "ortho")):
            wd.setFilePath(unique(os.path.join(c.folder, f"{c.name}_{t}.tif")))
        v = c.meta.get("vertical") or {}
        self.l_height.setText(self._height_text(v))
        if v.get("datum") != "orthometric":
            self.say("この変換データには、高さが標高かどうかの記録がありません。楕円体高の場合は、①で変換し直してください。")
        self.v_scope.setCurrentIndex(0)
        self._refresh(True)
        self._enable()
        if show and self._add_cloud(os.path.join(c.folder, "points.copc.laz"), c.name):
            self._zoom()

    @staticmethod
    def _height_text(v):
        if v.get("datum") != "orthometric":
            return "<b>標高かどうか未確認</b>（以前の版で変換）。楕円体高なら①で変換し直してください。"
        if v.get("geoid_nodes"):
            c = v["height_reference_conversion_m"]
            return (f"標高（楕円体高をジオイド2024で変換。ジオイド高 {v['geoid_height_center_m']:.3f} m"
                    + (f"、離島などの基準面補正量 {c:.3f} m" if c else "") + "、範囲の中心）")
        return "標高（元の値のまま）"

    def _crs(self):
        return QgsCoordinateReferenceSystem.fromWkt(self.cloud.wkt)

    def _tr(self, to_map):
        a, b = self._crs(), self.canvas.mapSettings().destinationCrs()
        if not to_map:
            a, b = b, a
        return QgsCoordinateTransform(a, b, QgsProject.instance())

    def _zoom(self):
        c = self.cloud
        if not self.canvas.mapSettings().destinationCrs().isValid():
            QgsProject.instance().setCrs(self._crs())
            self.canvas.setDestinationCrs(self._crs())
        g = QgsGeometry.fromPolygonXY([[QgsPointXY(x, y) for x, y in (
            (c.x0, c.y0), (c.x1, c.y0), (c.x1, c.y1), (c.x0, c.y1))]])
        g.transform(self._tr(True))
        r = g.boundingBox()
        r.scale(1.05)
        self.canvas.setExtent(r)
        self.canvas.refresh()

    # ================================================================ ② 試行
    def _pick(self, rect):
        self.tool = maptools.AreaTool(self.canvas, rect)
        self.tool.finished.connect(self._picked)
        self.prev_tool = self.canvas.mapTool()
        self.canvas.setMapTool(self.tool)
        self.hide()
        self.area_band.show()
        self.iface.messageBar().pushInfo("ForestGeo Ground Filter", (
            "地図をドラッグして四角形で囲んでください（Escで中止）" if rect else
            "クリックで頂点を追加し、右クリックで確定してください（Escで中止）"))

    def _picked(self, pts):
        t, self.tool = self.tool, None
        self.canvas.unsetMapTool(t)
        if self.prev_tool is not None:
            self.canvas.setMapTool(self.prev_tool)
        self.iface.messageBar().clearWidgets()
        self.show()
        self.raise_()
        if pts:
            self.set_area(pts)

    def _pick_extent(self):
        r = self.canvas.extent()
        self.set_area([QgsPointXY(r.xMinimum(), r.yMinimum()), QgsPointXY(r.xMaximum(), r.yMinimum()),
                       QgsPointXY(r.xMaximum(), r.yMaximum()), QgsPointXY(r.xMinimum(), r.yMaximum())])

    def set_area(self, pts):
        """地図の座標で範囲を受け取り、点群を読み込む。"""
        c = self.cloud
        g = QgsGeometry.fromPolygonXY([pts])
        t = QgsGeometry(g)
        t.transform(self._tr(False))
        p = np.array([(v.x(), v.y()) for v in t.asPolygon()[0][:-1]])
        a, b = p.min(0), p.max(0)
        margin = 30.0
        n = c.count(a[0] - margin, a[1] - margin, b[0] + margin, b[1] + margin)
        most = limits.trial_points(MAX_TRIAL)
        if n > most:
            return self.warn(f"範囲が広すぎます（周囲を含め約 {n / 1e6:.0f}百万点）。\n"
                             f"{most / 1e6:.0f}百万点以下になるよう、狭い範囲を指定してください。"
                             + ("" if most == MAX_TRIAL else "\n（パソコンの空きメモリに合わせた上限です。ほかのソフトを閉じると増えます）"))

        def job(progress):
            progress(-1, "範囲の点を読み込んでいます")
            r = gr.Region(c, p, margin)
            m = int(r.inside.sum())
            if m < 100:
                raise las.LasError("指定した範囲に点がほとんどありません。点群と重なる場所を指定してください。")
            k = np.flatnonzero(r.inside)
            d = self._points(c, r.rec[k])
            d["idx"] = r.idx[k]
            o = np.random.default_rng(0).permutation(m)[:MAX_VIEW]
            d["sel"], d["p3"], d["rgb3"] = o, d["p"][o], d["rgb"][o]
            m = advise.diagnose(r.x[k], r.y[k], r.z[k], r.last[k],
                                lambda v, _=None: progress(v, "傾斜と植生を見積もっています"))
            m["density"] = len(k) / max(t.area(), 1)
            return r, d, t.area(), m

        def done(r):
            self.region, self.rd, area, m = r
            for w, v in zip((self.k_slope, self.k_veg), advise.classes(m)):
                w.setCurrentIndex(v)
            self.measured = m
            self._recommend()
            self._clear_trials(False)
            self.area_band.setToGeometry(g, None)
            self.l_area.setText(f"面積 {area:,.0f} m² ／ {len(self.rd['idx']):,} 点")
            self.v_scope.blockSignals(True)
            self.v_scope.setCurrentIndex(1)
            self.v_scope.blockSignals(False)
            self._refresh(True)
        self.start("範囲の読み込み", job, done)

    def _recommend(self):
        """現場の条件に合う推奨値を入力欄に入れ、理由を示す。範囲を測った後はその値を使う。"""
        measured = self.measured
        p, why = advise.recommend(self.k_slope.currentIndex(), self.k_veg.currentIndex(),
                                  self.k_bld.currentIndex(), self.k_shape.currentIndex(),
                                  measured["density"] if measured else self.cloud.density(),
                                  measured["ground"] if measured else None)
        for w, k in ((self.p_slope, "slope"), (self.p_tol, "tol"), (self.p_obj, "max_object")):
            w.setValue(p[k])
        if not self.cell_picked:
            self._set_cell(p["cell"])
        elif self.cell() != p["cell"]:
            why[1] = f"メッシュ{self.cell():g}m：選んだ値のままにしています（推奨は{p['cell']:g}m）。"
        text = ""
        if measured:
            text = (f"点群からの見積もり：傾斜 約{measured['slope']:.0f}°、高さ2m以上の植生がある面積 "
                    f"{measured['tall'] * 100:.0f}%、下草の割合 {measured['low'] * 100:.0f}%<br>")
        self.l_cond.setText(text + "<br>".join("・" + t for t in why))

    def _set_cell(self, v):
        """メッシュサイズの選択肢を作り、v を選ぶ。1mより大きい推奨値は、そのときだけ選択肢に加える。"""
        w = self.k_cell
        w.clear()
        for c in advise.CELLS + ((v,) if v > max(advise.CELLS) else ()):
            w.addItem(f"{c:g} m" + ("（地面の点が少ない場所向け）" if c > max(advise.CELLS) else ""), c)
        w.addItem("数値で指定", None)
        w.setCurrentIndex(max(0, w.findData(v)))
        self.p_cell.setValue(v)
        self.p_cell.setVisible(False)

    def _pick_cell(self, _i):
        self.cell_picked = True
        v = self.k_cell.currentData()
        self.p_cell.setVisible(v is None)
        if v is not None:
            self.p_cell.setValue(v)

    def cell(self):
        return round(self.p_cell.value(), 2)

    def params(self):
        return dict(cell=self.cell(),
                    slope=self.p_slope.value(), tol=self.p_tol.value(), max_object=self.p_obj.value())

    def trial(self):
        self._trials([self.params()])

    def trial4(self):
        p = self.params()
        s, t = advise.partner(p)
        self._trials([p, dict(p, tol=t), dict(p, slope=s), dict(p, slope=s, tol=t)])

    def _trials(self, ps):
        if self.region is None:
            return self.warn("先に、試行する範囲を地図で指定してください。")
        new = [p for p in ps if all(p != t["p"] for t in self.trials)]
        if not new:
            k = next(i for i, t in enumerate(self.trials) if t["p"] == ps[0])
            self.table.selectRow(k)
            return self.say(f"同じパラメータの試行{k + 1}があります。")
        r = self.region

        def job(progress):
            out = []
            for k, p in enumerate(new):
                t = time.time()
                g = r.run(progress=lambda v, m=None: progress(
                    (100 * k + v) / len(new), f"試行 {k + 1}/{len(new)}  {m or ''}"), **p)
                out.append(dict(p=p, g=g, share=float(g.mean()), empty=r.empty_share(g),
                                sec=time.time() - t))
            return out

        def done(out):
            for t in out:
                self.trials.append(t)
                k = self.table.rowCount()
                self.table.insertRow(k)
                p = t["p"]
                for j, s in enumerate((f"{p['cell']:g}", f"{p['slope']:g}", f"{p['tol']:g}",
                                       f"{p['max_object']:g}", f"{t['share'] * 100:.1f}%",
                                       f"{t['empty'] * 100:.1f}%", f"{t['sec']:.0f}")):
                    i = QTableWidgetItem(s)
                    i.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(k, j, i)
            self.v_other.blockSignals(True)
            keep = self.v_other.currentIndex()
            self.v_other.clear()
            self.v_other.addItems([f"試行 {i + 1}" for i in range(len(self.trials))])
            self.v_other.setCurrentIndex(max(keep, 0))
            self.v_other.blockSignals(False)
            boxes = self.v_color, self.v_scope, self.table
            for w in boxes:                     # 1つずつ変えるたびに描き直さず、最後に1回だけ描く
                w.blockSignals(True)
            if self.v_color.currentData() in ("rgb", "height"):
                self.v_color.setCurrentIndex(self.v_color.findData("class"))
            self.v_scope.setCurrentIndex(1)
            self.table.selectRow(len(self.trials) - len(out))
            for w in boxes:
                w.blockSignals(False)
            self._refresh(False)
        self.start(f"試行（{len(new)}通り）", job, done)

    def _clear_trials(self, draw=True):
        self.trials = []
        self.table.setRowCount(0)
        self.v_other.clear()
        if draw and self.cloud is not None:
            self._refresh(False)

    def _select_trial(self):
        if self.trials:
            self._refresh(False)

    def current(self):
        k = self.table.currentRow()
        return k if 0 <= k < len(self.trials) else -1

    def adopt(self):
        k = self.current()
        if k < 0:
            return self.warn("採用する試行の行を選んでください。")
        self._adopt(self.trials[k]["p"], f"試行{k + 1}")

    def _adopt_inputs(self):
        self._adopt(self.params(), "入力欄の値")

    def _adopt(self, p, name):
        self.adopted = dict(p)
        self.cloud.meta["adopted"] = self.adopted
        self.cloud.save()
        self._show_adopted()
        self.say(name + " を採用しました")
        self.tabs.setCurrentIndex(2)

    def _show_adopted(self):
        p = self.adopted
        self.l_adopt.setText("採用したパラメータはまだありません。" if not p else
                             f"<b>採用したパラメータ</b><br>メッシュ {p['cell']:g} m ／ 起伏量 {p['slope']:g}"
                             f" ／ 許容幅 {p['tol']:g} m ／ 最大地物幅 {p['max_object']:g} m")

    # ================================================================ 表示
    def _data(self):
        """(断面に使う点のまとまり, Aの分類, Bの分類)"""
        if self.v_scope.currentIndex() == 1 and self.region is not None:
            k, j = self.current(), self.v_other.currentIndex()
            a = self.trials[k]["g"] if k >= 0 else None
            b = self.trials[j]["g"] if 0 <= j < len(self.trials) else None
            return self.rd, a, b
        return self.ov, None if self.ov is None else self.ov["g"], None

    def _keep(self, a):
        s = self.v_show.currentIndex()
        return None if s == 0 or a is None else (a if s == 1 else ~a)

    def _refresh(self, reset):
        d, a, b = self._data()
        if d is None:
            return
        mode = self.v_color.currentData()
        rel = self.v_scope.currentIndex() == 2
        if rel:
            if self.rv is None:
                self.legend.setText("④でMPI赤色立体地図を作ると、ここでも表示できます")
                return
            if reset or self.rv["p"] is not self.view3d.p:
                self.view3d.set_points(self.rv["p"], self.rv["rgb"], None, reset, self.rv["res"])
            self.legend.setText(f"<span style='color:{viewer.LINE.name()}'>━</span> 断面のDEM")
            return self._draw_section(reset)
        sel = d.get("sel")
        p, rgb = (d["p"], d["rgb"]) if sel is None else (d["p3"], d["rgb3"])
        a3 = a if a is None or sel is None else a[sel]
        b3 = b if b is None or sel is None else b[sel]
        c = viewer.colorize(mode, p[:, 2], rgb, a3, b3)
        if reset or p is not self.view3d.p:
            self.view3d.set_points(p, c, self._keep(a3), reset)
        else:
            self.view3d.set_style(c, self._keep(a3))

        def chip(rgb_, t):
            return f"<span style='color:rgb{rgb_}'>■</span> {t}　"
        text = ""
        if mode == "class":
            text = chip(viewer.GROUND, "グラウンド") + chip(viewer.OTHER, "グラウンド以外") if a is not None \
                else "まだ分類結果がありません"
        elif mode == "diff":
            text = "2つの試行を選ぶと比較できます"
            if a is not None and b is not None:
                k, j = self.current() + 1, self.v_other.currentIndex() + 1
                text = (chip(viewer.BOTH, "両方グラウンド") + chip(viewer.ONLY_A, f"試行{k}だけ")
                        + chip(viewer.ONLY_B, f"試行{j}だけ") + chip(viewer.NONE, "どちらも違う"))
        self.legend.setText(text)
        self._draw_section(reset)

    def _view_style(self):
        self.view3d.exag = self.section.exag = self.v_exag.value()
        self.view3d.size_px = self.section.size_px = self.v_size.value()
        self.view3d.draw(False)
        self.section.update()

    def _draw_section(self, reset=False):
        self.l_angle.setText(f"{self.s_angle.value()}°")
        d, a, b = self._data()
        if d is None or not len(d["p"]):
            return
        p = d["p"]
        t = np.radians(self.s_angle.value())
        u, v = np.array([np.cos(t), np.sin(t)]), np.array([-np.sin(t), np.cos(t)])
        # 点の重心まわりで位置を動かす
        if d.get("box") is None:
            d["box"] = (p[:, :2].min(0), p[:, :2].max(0))
        lo, hi = d["box"]
        cen, half = (lo + hi) / 2, float(np.hypot(*(hi - lo)) / 2)
        cor = np.array([(x, y) for x in (lo[0], hi[0]) for y in (lo[1], hi[1])]) - cen
        w = cor @ v
        pos = w.min() + (w.max() - w.min()) * self.s_pos.value() / 1000
        s1 = cor @ u
        ends = v * pos + u * s1.min(), v * pos + u * s1.max()
        q = (p[:, 0] - cen[0]) * v[0] + (p[:, 1] - cen[1]) * v[1]
        width = self.s_width.value() * (1 if self.v_scope.currentIndex() == 1 else 2)
        k = np.flatnonzero(np.abs(q - pos) <= width / 2)
        a1, b1 = (None if m is None else m[k] for m in (a, b))
        s = self._keep(a1)
        c = viewer.colorize(self.v_color.currentData(), p[k, 2], d["rgb"][k], a1, b1)
        if s is not None:
            k, c = k[s], c[s]
        x = (p[k, 0] - cen[0]) * u[0] + (p[k, 1] - cen[1]) * u[1]
        dem = None
        if self.v_scope.currentIndex() == 2 and self.rv is not None:
            r = self.rv
            t = np.linspace(s1.min(), s1.max(), int(np.clip((s1.max() - s1.min()) / r["res"], 2, 4000)))
            f = cen + v * pos + t[:, None] * u
            col, ln = np.floor((f[:, 0] - r["x0"]) / r["res"]).astype(int), np.floor((r["y1"] - f[:, 1]) / r["res"]).astype(int)
            ok = (col >= 0) & (ln >= 0) & (col < r["z"].shape[1]) & (ln < r["z"].shape[0])
            h = np.full(len(t), np.nan)
            h[ok] = r["z"][ln[ok], col[ok]]
            dem = t + half, h
        self.section.set_points(x + half, p[k, 2].astype(float), c, reset, dem)
        self.view3d.set_line(self._ground_line(cen + v * pos, u, s1.min(), s1.max(), x, p[k, 2], dem))
        # 地図に断面の位置を示す
        o = np.array([(self.cloud.x0 + self.cloud.x1) / 2, (self.cloud.y0 + self.cloud.y1) / 2]) + cen
        e = [o + i for i in ends]
        g = QgsGeometry.fromPolylineXY([QgsPointXY(*map(float, i)) for i in e])
        g.transform(self._tr(True))
        self.sec_band.setToGeometry(g, None)

    @staticmethod
    def _ground_line(c, u, a, b, x, z, dem):
        """断面の位置を示す線を、地表に沿わせた折れ線(3Dビューの座標)にする。"""
        t = np.linspace(a, b, 241)
        if dem is not None and np.isfinite(dem[1]).any():
            k = np.isfinite(dem[1])
            h = np.interp(t, np.linspace(a, b, len(k))[k], dem[1][k])
        elif len(x):
            i = np.clip(((x - a) / max(b - a, 1e-6) * 240).round().astype(int), 0, 240)
            o = np.lexsort((z, i))                       # 区間ごとに、低いほうから1割の高さ
            j, first, n = np.unique(i[o], return_index=True, return_counts=True)
            h = z[o][first + n // 10]
            h = np.interp(t, t[j], np.median([np.r_[h[:1], h[:-1]], h, np.r_[h[1:], h[-1:]]], axis=0))
        else:
            return None
        return np.column_stack([c[0] + t * u[0], c[1] + t * u[1], h])

    # ================================================================ ③ 全域
    def full(self):
        p = self.adopted
        if not p:
            return self.warn("先に「② パラメータ試行」で試行を採用するか、入力欄の値を採用してください。")
        c = self.cloud
        want = [(w, t, n) for w, t, n, b in ((None, "classified", "分類", self.o_all),
                                             (True, "ground", "グラウンド", self.o_gnd),
                                             (False, "nonground", "グラウンド以外", self.o_non)) if b.isChecked()]
        keep_las = self.o_las.isChecked()

        def job(progress):
            # 分類した点群の書き出しと、COPCへの変換で使う分
            limits.check_disk(c.folder, (3.4 if want else .1) * c.n * c.dtype.itemsize)
            g = gr.classify_all(c, progress=lambda v, m=None: progress(v * (.5 if want else 1), m), **p)
            tmp = os.path.join(c.folder, "ground_new.npy")
            np.save(tmp, g)
            os.replace(tmp, c.ground_path())
            out = []
            for i, (which, tag, name) in enumerate(want):
                a = 50 + 50 * i / len(want)
                n = c.write_classified(g, os.path.join(c.folder, "result.las"), which,
                                       lambda v, m=None: progress(a + v * .1, m))
                if n:
                    tools.to_copc(c.folder, "result.las", "result.copc.laz", progress)
                    path = unique(os.path.join(c.folder, f"{c.name}_{tag}.copc.laz"))
                    os.replace(os.path.join(c.folder, "result.copc.laz"), path)
                    out.append((path, which, name, n))
                    if keep_las:
                        os.replace(os.path.join(c.folder, "result.las"),
                                   unique(os.path.join(c.folder, f"{c.name}_{tag}.las")))
                tools.remove(os.path.join(c.folder, "result.las"))
            return g, out

        def done(r):
            g, out = r
            n = int(g.sum())
            c.meta["full_params"] = dict(p)
            c.save()
            self.l_full.setText(f"グラウンド {n:,} 点（{n / c.n * 100:.1f}%）／ グラウンド以外 {c.n - n:,} 点"
                                + "".join("<br>・" + os.path.basename(o[0]) for o in out))
            self.say(f"グラウンド {n:,} 点 / グラウンド以外 {c.n - n:,} 点")
            self.l_dem.setText("")
            self.ov["g"] = g[self.ov["idx"]]
            for w, k in ((self.v_scope, 0), (self.v_color, self.v_color.findData("class"))):
                w.blockSignals(True)
                w.setCurrentIndex(k)
                w.blockSignals(False)
            self._refresh(True)
            if self.o_show.isChecked():
                cat = [(2, viewer.GROUND, "グラウンド"), (1, viewer.OTHER, "グラウンド以外")]
                for path, which, name, _ in out:
                    self._add_cloud(path, f"{c.name}_{name}", cat if which is None else None)
        self.start("全域のフィルタリング", job, done)

    # ================================================================ ④ DEM・⑤ オルソ
    def _tif(self, w):
        p = w.filePath().strip()
        if not p:
            self.warn("保存先を指定してください。")
            return None
        if not p.lower().endswith((".tif", ".tiff")):
            p += ".tif"
        if not os.path.isdir(os.path.dirname(p)):
            self.warn("保存先のフォルダがありません。")
            return None
        q = unique(p)
        if q != p:
            self.say(f"同名のファイルがあるため {os.path.basename(q)} に保存します")
        return q

    def _record(self, kind, **extra):
        """成果に添える処理記録。GeoTIFFのタグと、同名の .json の両方に使う。"""
        c = self.cloud
        v = c.meta.get("vertical") or {}
        known = v.get("datum") == "orthometric"
        r = dict(product=kind, software="ForestGeo Ground Filter " + version(),
                 created=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                 crs=self._crs().authid() or "custom", horizontal_unit="m", vertical_unit="m",
                 vertical_datum="標高" if known else "未確認",
                 height_conversion=v if known else "記録なし",
                 status="元の高さの基準は利用者の申告による" if known else "暫定（高さの基準が未確認）",
                 sources=[os.path.basename(p) for p in c.meta["sources"]], points=c.n,
                 point_density=round(c.density(), 1), conversion_notes=c.meta["notes"],
                 coordinate_operation=c.meta.get("coordinate_operation") or "記録なし")
        r.update(extra)
        return r

    @staticmethod
    def _tags(rec):
        return {"FG_" + k.upper(): v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                for k, v in rec.items()}

    @staticmethod
    def _sidecar(path, rec):
        with open(stem(path) + "_処理記録.json", "w", encoding="utf-8") as f:
            json.dump(rec, f, ensure_ascii=False, indent=1)

    def make_dem(self):
        c = self.cloud
        g = c.ground()
        if g is None:
            return self.warn("先に「③ 全域処理」でフィルタリングしてください。")
        path = self._tif(self.d_path)
        if not path:
            return
        res, edge, m = self.d_res.value(), self.d_edge.value(), self.d_method.currentData()
        gap = raster.ground_spacing(c, g)
        if res < gap and QMessageBox.question(
                self, "ForestGeo Ground Filter",
                f"グラウンドポイントの間隔は約{gap:.2f}mです。解像度{res:g}mは、点の細かさを超えています。\n"
                "細かく見えても、点の間は内挿で作られた値になります。このまま作りますか？",
        ) != QMessageBox.StandardButton.Yes:
            return
        rec = self._record("DEM（TIN内挿）", resolution_m=res, tin_max_edge_m=edge,
                           cell_value="平均" if m == "mean" else "最低",
                           ground_filter=c.meta.get("full_params") or "不明",
                           ground_points=int(g.sum()), ground_spacing_m=round(gap, 3))
        name = os.path.splitext(os.path.basename(path))[0]
        rpath = unique(stem(path) + "_MPI赤色立体地図.tif") if self.c_rrim.isChecked() else None
        rp = self._relief_params()

        def job(progress):
            made = [path]
            try:
                r = raster.dem(c, g, path, res, edge, m, lambda v, t=None: progress(
                    v * (.7 if rpath else 1), t), self._tags(rec))
                rec["interpolated_share"] = round(r["interpolated"], 4)
                self._sidecar(path, rec)
                if rpath:
                    made.append(rpath)
                    relief.rrim(path, rpath, progress=lambda v, t=None: progress(70 + v * .3, t),
                                tags=self._tags(self._relief_record(rec, path, rp)), **rp)
                    r["view"] = self._relief_view(c, path, rpath)
            except BaseException:
                tools.remove(made[-1])
                raise
            return r

        def done(r):
            self.l_dem.setText(
                f"{os.path.basename(path)}（{r['width']:,} × {r['height']:,} 画素）を作成しました。<br>"
                f"グラウンドポイントがなく内挿で埋めた画素：{r['interpolated'] * 100:.1f}%"
                + ("" if (c.meta.get("vertical") or {}).get("datum") == "orthometric"
                   else "<br>高さが標高かどうかの記録がないため、暫定のDEMとして記録しました。"))
            lyr = QgsRasterLayer(path, name)
            if self._add(lyr):
                self.m_dem.setLayer(lyr)
            if rpath:
                self.l_rrim.setText(os.path.basename(rpath) + " を作成しました。")
                self._add(QgsRasterLayer(rpath, name + "_MPI赤色立体地図"))
                self._show_relief(r["view"], path, rpath)
        self.start("DEMの作成", job, done)

    def _show_relief(self, view, dem, rrim):
        """作った赤色立体地図を3Dビューに出す。次に開いたときも出せるよう、場所を記録する。"""
        self.rv = view
        c = self.cloud
        try:
            c.meta["relief"] = dict(dem=os.path.relpath(dem, c.folder), rrim=os.path.relpath(rrim, c.folder))
        except ValueError:              # 別のドライブ
            c.meta["relief"] = dict(dem=os.path.abspath(dem), rrim=os.path.abspath(rrim))
        c.save()
        self.v_scope.blockSignals(True)
        self.v_scope.setCurrentIndex(2)
        self.v_scope.blockSignals(False)
        self._refresh(True)

    def _relief_params(self):
        return dict(radius_m=self.m_radius.value(), gamma=self.m_gamma.value())

    @staticmethod
    def _relief_record(rec, dem, p):
        return dict(rec, product="MPI赤色立体地図", source_dem=os.path.basename(dem),
                    search_radius_m=p["radius_m"], gamma_mpi=p["gamma"])

    def _dem_layer(self):
        lyr = self.m_dem.currentLayer()
        if lyr is None or not os.path.isfile(lyr.source()):
            self.warn("「DEM」の欄で、ファイルから読み込んだDEMレイヤを選んでください。")
            return None
        if lyr.bandCount() != 1:
            self.warn("選んだレイヤはDEMではなく、複数バンドの画像です。DEMを選んでください。")
            return None
        return lyr

    def make_rrim(self):
        lyr = self._dem_layer()
        if lyr is None:
            return
        src, p = lyr.source(), self._relief_params()
        path = unique(stem(src) + "_MPI赤色立体地図.tif")
        rec = self._relief_record({}, src, p)
        c = self.cloud
        same = c is not None and lyr.crs() == self._crs() and lyr.extent().intersects(
            QgsRectangle(c.x0, c.y0, c.x1, c.y1))

        def make(q):
            r = relief.rrim(src, path, progress=q, tags=self._tags(rec), **p)
            if same:
                r["view"] = self._relief_view(c, src, path)
            return r
        self._raster("MPI赤色立体地図の作成", path, make, self.l_rrim, lyr.name() + "_MPI赤色立体地図",
                     (lambda r: self._show_relief(r["view"], src, path)) if same else None)

    def _raster(self, title, path, fn, label, name, after=None):
        def job(progress):
            try:
                return fn(progress)
            except BaseException:
                tools.remove(path)
                raise

        def done(r):
            label.setText(f"{os.path.basename(path)}（{r['width']:,} × {r['height']:,} 画素）を作成しました。")
            self._add(QgsRasterLayer(path, name))
            if after:
                after(r)
        self.start(title, job, done)

    def make_ortho(self):
        c = self.cloud
        path = self._tif(self.r_path)
        if path:
            res, f = self.r_res.value(), self.r_fill.value()
            tags = self._tags(self._record("疑似オルソ画像（点群の色）", resolution_m=res, fill_px=f))
            self._raster("疑似オルソ画像の作成", path, lambda p: raster.ortho(c, path, res, f, progress=p, tags=tags),
                         self.l_ortho, os.path.splitext(os.path.basename(path))[0])
