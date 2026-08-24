# -*- coding: utf-8 -*-
"""
main.py —— 考研数学与自控辅助学习 主程序入口

负责：
  1. 主窗口（标题、尺寸、最小尺寸）
  2. 左侧导航栏（三个页面按钮，选中高亮）
  3. 右侧 QStackedWidget 切换三个页面
  4. 全局 QSS 样式
  5. AI 提取表达式后切换到高数页面绘图
"""

import sys

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QHBoxLayout, QVBoxLayout, QFrame,
    QPushButton, QStackedWidget, QLabel, QButtonGroup
)
from PySide6.QtCore import Qt

from calculus_module import CalculusPage
from control_module import ControlPage
from ai_module import AiPage


# ======================== 全局样式表 ========================
QSS = """
/* 全局背景与字体 */
QWidget {
    font-family: "Microsoft YaHei", "微软雅黑", "PingFang SC", sans-serif;
    font-size: 14px;
    color: #1e293b;
}
QMainWindow {
    background: #f5f7fa;
}

/* 侧边栏 */
QFrame#sidebar {
    background: #1e293b;
}

/* 导航按钮 */
QPushButton#navButton {
    background: transparent;
    color: #cbd5e1;
    border: none;
    border-radius: 8px;
    padding: 14px 16px;
    text-align: left;
    font-size: 15px;
    font-weight: 500;
}
QPushButton#navButton:hover {
    background: #334155;
    color: #ffffff;
}
QPushButton#navButton:checked {
    background: #3b82f6;
    color: #ffffff;
    font-weight: 600;
}

/* 卡片 */
QFrame#card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
}

/* 主按钮 */
QPushButton#primaryButton {
    background: #2563eb;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
}
QPushButton#primaryButton:hover {
    background: #1d4ed8;
}
QPushButton#primaryButton:pressed {
    background: #1e40af;
}
QPushButton#primaryButton:disabled {
    background: #93c5fd;
}

/* 删除按钮 */
QPushButton#deleteButton {
    background: #ef4444;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton#deleteButton:hover {
    background: #dc2626;
}

/* 模板/小按钮 */
QPushButton#templateButton {
    background: #ffffff;
    color: #1e293b;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 6px 10px;
}
QPushButton#templateButton:hover {
    background: #eff6ff;
    border-color: #2563eb;
    color: #2563eb;
}

/* 输入控件 */
QLineEdit, QDoubleSpinBox, QComboBox, QTextEdit, QSpinBox {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 6px 8px;
    selection-background-color: #2563eb;
}
QLineEdit:focus, QDoubleSpinBox:focus, QComboBox:focus, QTextEdit:focus {
    border: 1px solid #2563eb;
}

/* 代码字体 */
QLineEdit#codeEdit, QTextEdit#codeEdit {
    font-family: Consolas, "Courier New", monospace;
    font-size: 13px;
}

/* 标签页 */
QTabWidget::pane {
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    background: #ffffff;
    top: -1px;
}
QTabBar::tab {
    background: #e2e8f0;
    color: #475569;
    padding: 10px 18px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background: #ffffff;
    color: #2563eb;
    font-weight: 600;
}
QTabBar::tab:hover {
    background: #f1f5f9;
}

/* 滚动区域 */
QScrollArea {
    border: none;
    background: transparent;
}

/* 列表 */
QListWidget {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 4px;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 4px;
}
QListWidget::item:selected {
    background: #eff6ff;
    color: #2563eb;
}

/* 复选框 */
QCheckBox {
    spacing: 6px;
}

/* 滚动条 */
QScrollBar:vertical {
    background: #f1f5f9;
    width: 10px;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #cbd5e1;
    border-radius: 5px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #94a3b8;
}
"""


class MainWindow(QMainWindow):
    """主窗口。"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("考研数学与自控辅助学习")
        self.resize(1280, 800)
        self.setMinimumSize(1024, 700)
        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---------- 左侧导航栏 ----------
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side_lay = QVBoxLayout(sidebar)
        side_lay.setContentsMargins(12, 24, 12, 24)
        side_lay.setSpacing(8)

        title = QLabel("📚 考研数学\n与自控辅助学习")
        title.setStyleSheet(
            "color: #ffffff; font-size: 18px; font-weight: bold; "
            "padding: 8px 4px 20px 4px;"
        )
        side_lay.addWidget(title)

        # 三个导航按钮
        self.nav_buttons = []
        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)

        nav_items = [
            ("📈 高数绘图", 0),
            ("🎛️ 自动控制", 1),
            ("🤖 AI 助手", 2),
        ]
        for text, index in nav_items:
            btn = QPushButton(text)
            btn.setObjectName("navButton")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(lambda _, i=index: self.switch_page(i))
            self.nav_group.addButton(btn, index)
            side_lay.addWidget(btn)
            self.nav_buttons.append(btn)

        side_lay.addStretch(1)

        version = QLabel("Python 3.11 · PySide6")
        version.setStyleSheet("color: #64748b; font-size: 12px; padding: 4px;")
        side_lay.addWidget(version)

        # ---------- 右侧页面栈 ----------
        self.stack = QStackedWidget()
        self.calculus_page = CalculusPage()
        self.control_page = ControlPage()
        self.ai_page = AiPage()
        self.stack.addWidget(self.calculus_page)   # 0
        self.stack.addWidget(self.control_page)     # 1
        self.stack.addWidget(self.ai_page)          # 2

        # AI 提取表达式 -> 切到高数页面并添加函数卡片
        self.ai_page.expression_extracted.connect(self.on_expression_extracted)

        root.addWidget(sidebar)
        root.addWidget(self.stack, 1)

        # 默认选中第一个
        self.nav_buttons[0].setChecked(True)
        self.switch_page(0)

    def switch_page(self, index):
        """切换页面并高亮对应导航按钮。"""
        self.stack.setCurrentIndex(index)
        self.nav_buttons[index].setChecked(True)

    def on_expression_extracted(self, expr):
        """AI 提取到表达式后，切换到高数页面并添加函数卡片。"""
        self.calculus_page.add_function(expr)
        self.switch_page(0)


def main():
    """程序入口。"""
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)          # 应用全局样式

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
