# -*- coding: utf-8 -*-
import os

from qgis.PyQt.QtGui import QIcon
from qgis.PyQt.QtWidgets import QAction

NAME = "ForestGeo Ground Filter"


class FgGroundFilter:
    def __init__(self, iface):
        self.iface, self.dlg, self.action = iface, None, None

    def initGui(self):
        icon = QIcon(os.path.join(os.path.dirname(__file__), "icon.png"))
        self.action = QAction(icon, NAME, self.iface.mainWindow())
        self.action.triggered.connect(self.run)
        self.iface.addToolBarIcon(self.action)
        self.iface.addPluginToMenu(NAME, self.action)

    def unload(self):
        if self.dlg is not None:
            self.dlg.shutdown()
            self.dlg.deleteLater()
            self.dlg = None
        self.iface.removeToolBarIcon(self.action)
        self.iface.removePluginMenu(NAME, self.action)

    def run(self):
        if self.dlg is None:
            from .dialog import MainDialog
            self.dlg = MainDialog(self.iface, self.iface.mainWindow())
        self.dlg.show()
        self.dlg.raise_()
        self.dlg.activateWindow()
