# -*- coding: utf-8 -*-
"""
calculus_module.py —— 高数绘图页面

功能：
  1. 函数模板一键添加函数卡片
  2. 函数表达式编辑、删除、绘图勾选
  3. 两个函数组合（+ - × ÷）生成新函数
  4. SymPy 解析 + lambdify 转 NumPy 采样绘图
  5. 一阶导 / 二阶导 / 积分 / 泰勒 / 极限 / 零点 / 极值 / 拐点 分析
  6. 生成分析报告（定义域、奇偶性、单调、凹凸、渐近线等）
  7. Matplotlib 交互（缩放 / 平移 / 悬停坐标）
"""

import re

import numpy as np
import sympy
from sympy import oo, zoo

# ---------- Matplotlib 配置 ----------
import matplotlib
matplotlib.use("QtAgg")
import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

# 设置中文字体，避免图例/坐标轴中文显示为方框
mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
mpl.rcParams["axes.unicode_minus"] = False   # 解决负号显示异常

# ---------- PySide6 控件 ----------
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFrame, QLabel, QLineEdit,
    QPushButton, QCheckBox, QScrollArea, QDoubleSpinBox, QTextEdit, QPlainTextEdit,
    QMessageBox, QInputDialog, QSizePolicy
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDoubleValidator, QFont, QTextCursor


# 表达式构建器：基础项按钮（按钮文字 -> 插入的表达式，采用接近数学的自然写法）
BUILDER_BASICS = [
    ("x", "x"),
    ("x²", "x^2"),
    ("x³", "x^3"),
    ("1/x", "1/x"),
    ("√x", "sqrt(x)"),
    ("|x|", "Abs(x)"),
    ("eˣ", "exp(x)"),
    ("aˣ", "2^x"),
    ("ln(x)", "log(x)"),
    ("sin(x)", "sin(x)"),
    ("cos(x)", "cos(x)"),
    ("tan(x)", "tan(x)"),
    ("sin(x)/x", "sin(x)/x"),
    ("e^(-x²)", "exp(-x^2)"),
    ("x+1/x", "x+1/x"),
]

# 表达式构建器：运算符按钮（按钮文字 -> 插入符号）
BUILDER_OPS = [
    ("+", "+"),
    ("−", "-"),
    ("×", "*"),
    ("÷", "/"),
    ("xʸ", "^"),
    ("(", "("),
    (")", ")"),
]

# 颜色循环，用于区分不同函数曲线
COLORS = [
    "#2563eb", "#ef4444", "#10b981", "#f59e0b", "#8b5cf6",
    "#ec4899", "#14b8a6", "#f97316", "#6366f1", "#84cc16",
]


class MplCanvas(FigureCanvas):
    """Matplotlib 画布封装，内嵌一个 Figure + 一个 Axes。"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


class FunctionCard(QFrame):
    """单个函数卡片：大号多行表达式框 + 实时预览 + 绘图/选中勾选 + 删除按钮。"""

    # 卡片内容变化（编辑、勾选）时发出信号，通知页面重新绘图
    changed = Signal()

    def __init__(self, expr, parent=None):
        super().__init__(parent)
        self.setObjectName("card")          # 使用卡片样式
        self.raw_expr = expr                # 原始表达式字符串
        self.valid = True                   # 表达式是否合法

        # 大号多行表达式框（等宽字体，字号大，能完整显示长表达式）
        self.expr_edit = QPlainTextEdit(expr)
        self.expr_edit.setObjectName("codeEdit")
        self.expr_edit.setPlaceholderText("输入函数表达式，例如 sin(x)/x")
        self.expr_edit.setFixedHeight(64)
        f = QFont("Consolas", 13)
        f.setStyleHint(QFont.Monospace)
        self.expr_edit.setFont(f)
        self.expr_edit.textChanged.connect(self._on_text_changed)

        # 删除按钮
        self.delete_btn = QPushButton("✕")
        self.delete_btn.setObjectName("deleteButton")
        self.delete_btn.setFixedSize(32, 32)
        self.delete_btn.setToolTip("删除该函数")

        # 绘图勾选
        self.plot_check = QCheckBox("绘图")
        self.plot_check.setChecked(True)
        self.plot_check.toggled.connect(lambda _: self.changed.emit())

        # 选中勾选（用于函数组合）
        self.select_check = QCheckBox("选中")
        self.select_check.toggled.connect(lambda _: self.changed.emit())

        # 实时预览 / 错误提示标签
        self.info_label = QLabel("")
        self.info_label.setWordWrap(True)
        self.info_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)

        # 布局：第一行 表达式+删除，第二行 勾选项+预览
        row1 = QHBoxLayout()
        row1.addWidget(self.expr_edit, 1)
        row1.addWidget(self.delete_btn, 0, Qt.AlignTop)

        row2 = QHBoxLayout()
        row2.addWidget(self.plot_check)
        row2.addWidget(self.select_check)
        row2.addWidget(self.info_label, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)
        lay.addLayout(row1)
        lay.addLayout(row2)

        self._refresh()

    def _on_text_changed(self):
        """文本变化时实时校验并触发重绘。"""
        self.raw_expr = self.expr_edit.toPlainText().strip()
        self._refresh()
        self.changed.emit()

    def _refresh(self):
        """更新合法性与预览信息。"""
        expr = parse_expression(self.raw_expr)
        self.valid = expr is not None
        if not self.valid:
            self.info_label.setStyleSheet("color:#ef4444; font-size:11px;")
            self.info_label.setText("⚠ 表达式非法")
        else:
            self.info_label.setStyleSheet("color:#94a3b8; font-size:11px;")
            try:
                simplified = sympy.simplify(expr)
                self.info_label.setText(f"= {simplified}")
            except Exception:
                self.info_label.setText("✓ 合法")

    def expression(self):
        """返回解析后的 SymPy 表达式；非法时返回 None。"""
        return parse_expression(self.raw_expr)

    def is_selected(self):
        return self.select_check.isChecked()

    def is_plotted(self):
        return self.plot_check.isChecked() and self.valid


def parse_expression(text):
    """把用户输入的字符串解析成 SymPy 表达式，失败返回 None。"""
    try:
        x = sympy.symbols("x")
        s = text.strip()
        if not s:
            return None
        # 兼容常见写法：^ -> **，ln -> log
        s = s.replace("^", "**")
        s = s.replace("ln(", "log(")
        # 隐式乘法：3x -> 3*x，3(x+1) -> 3*(x+1)，(x+1)(x-1) -> (x+1)*(x-1)
        s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
        s = re.sub(r"(\))([a-zA-Z(])", r"\1*\2", s)
        expr = sympy.sympify(s)
        return expr
    except Exception:
        return None


def lambdify_func(expr):
    """把 SymPy 表达式转成 NumPy 向量化函数，补充 numpy 缺少的三角函数。"""
    x = sympy.symbols("x")
    extras = {
        "cot": lambda v: 1.0 / np.tan(v),
        "sec": lambda v: 1.0 / np.cos(v),
        "csc": lambda v: 1.0 / np.sin(v),
    }
    return sympy.lambdify(x, expr, modules=["numpy", extras])


class CalculusPage(QWidget):
    """高数绘图页面主体。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.cards = []        # 所有函数卡片
        self._build_ui()

    # ---------------- 界面搭建 ----------------
    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # 1. 表达式构建器（顶部）
        root.addWidget(self._build_builder_area())

        # 2. 中间区域：左侧函数卡片列表 + 右侧绘图区
        mid = QHBoxLayout()
        mid.setSpacing(12)
        mid.addWidget(self._build_left_panel(), 1)
        mid.addWidget(self._build_right_panel(), 2)
        root.addLayout(mid, 1)

        # 初始添加一个默认函数
        self.add_function("sin(x)")

    def _build_builder_area(self):
        """表达式构建器：从基础项 + 运算符一步步拼出函数，也可直接输入。"""
        frame = QFrame()
        frame.setObjectName("card")
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(6)

        title = QLabel("✏️ 构建函数（点击下方按钮拼表达式，或直接输入）")
        title.setStyleSheet("font-weight:bold;")

        # 大输入框
        self.builder_edit = QPlainTextEdit()
        self.builder_edit.setObjectName("codeEdit")
        self.builder_edit.setPlaceholderText("例如：sin(x)/x + x^2")
        self.builder_edit.setFixedHeight(48)
        f = QFont("Consolas", 13)
        f.setStyleHint(QFont.Monospace)
        self.builder_edit.setFont(f)
        self.builder_edit.textChanged.connect(self._on_builder_changed)

        # 实时预览
        self.builder_preview = QLabel("")
        self.builder_preview.setStyleSheet("color:#64748b; font-size:12px;")
        self.builder_preview.setWordWrap(True)

        # 基础项按钮（两行）+ 运算符按钮（一行）
        basics_grid = QGridLayout()
        basics_grid.setSpacing(5)
        for i, (name, expr) in enumerate(BUILDER_BASICS):
            b = QPushButton(name)
            b.setObjectName("templateButton")
            b.setToolTip(f"插入 {expr}")
            b.clicked.connect(lambda _, e=expr: self._insert_to_builder(e))
            basics_grid.addWidget(b, i // 8, i % 8)

        ops_row = QHBoxLayout()
        ops_row.setSpacing(5)
        for name, sym in BUILDER_OPS:
            b = QPushButton(name)
            b.setObjectName("templateButton")
            b.setFixedWidth(44)
            b.clicked.connect(lambda _, s=sym: self._insert_to_builder(s))
            ops_row.addWidget(b)
        # 退格与清空
        back = QPushButton("⌫")
        back.setObjectName("templateButton")
        back.setFixedWidth(44)
        back.clicked.connect(self._builder_backspace)
        clear = QPushButton("C")
        clear.setObjectName("templateButton")
        clear.setFixedWidth(44)
        clear.clicked.connect(self._builder_clear)
        ops_row.addWidget(back)
        ops_row.addWidget(clear)
        ops_row.addStretch(1)

        # 添加按钮
        self.add_btn = QPushButton("✓ 添加并绘图")
        self.add_btn.setObjectName("primaryButton")
        self.add_btn.clicked.connect(self._builder_add)

        lay.addWidget(title)
        lay.addWidget(self.builder_edit)
        lay.addWidget(self.builder_preview)
        lay.addLayout(basics_grid)
        lay.addLayout(ops_row)
        lay.addWidget(self.add_btn)
        return frame

    def _insert_to_builder(self, text):
        """把文本插入到构建器输入框的光标处。"""
        self.builder_edit.insertPlainText(text)
        self.builder_edit.setFocus()

    def _builder_backspace(self):
        """删除构建器输入框光标前一个字符。"""
        cursor = self.builder_edit.textCursor()
        cursor.deletePreviousChar()
        self.builder_edit.setTextCursor(cursor)
        self.builder_edit.setFocus()

    def _builder_clear(self):
        """清空构建器输入框。"""
        self.builder_edit.clear()
        self.builder_edit.setFocus()

    def _builder_add(self):
        """把构建器中的表达式添加为一个函数卡片并绘图。"""
        expr = self.builder_edit.toPlainText().strip()
        if not expr:
            QMessageBox.information(self, "提示", "请先输入或构建一个函数表达式。")
            return
        self.add_function(expr)

    def _on_builder_changed(self):
        """构建器内容变化时实时显示预览。"""
        expr = self.builder_edit.toPlainText().strip()
        parsed = parse_expression(expr)
        if parsed is None:
            self.builder_preview.setText("")
        else:
            try:
                self.builder_preview.setText(f"解析结果：{sympy.simplify(parsed)}")
            except Exception:
                self.builder_preview.setText("")

    def _build_left_panel(self):
        """左侧：函数卡片列表 + 组合按钮 + 设置区。"""
        panel = QVBoxLayout()
        panel.setSpacing(8)

        # 函数卡片滚动区
        self.card_container = QWidget()
        self.card_layout = QVBoxLayout(self.card_container)
        self.card_layout.setContentsMargins(0, 0, 0, 0)
        self.card_layout.setSpacing(8)
        self.card_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.card_container)
        scroll.setObjectName("card")

        # 组合按钮
        combo_frame = QFrame()
        combo_frame.setObjectName("card")
        combo_lay = QHBoxLayout(combo_frame)
        combo_lay.setContentsMargins(10, 8, 10, 8)
        combo_lay.setSpacing(6)
        combo_lay.addWidget(QLabel("组合（先勾选两个函数的「选中」）："))
        for op in ["+", "−", "×", "÷"]:
            b = QPushButton(op)
            b.setObjectName("templateButton")
            b.setFixedWidth(44)
            b.clicked.connect(lambda _, o=op: self.combine(o))
            combo_lay.addWidget(b)
        combo_lay.addStretch(1)

        # 绘图设置区
        setting_frame = QFrame()
        setting_frame.setObjectName("card")
        set_lay = QVBoxLayout(setting_frame)
        set_lay.setContentsMargins(10, 8, 10, 8)
        set_lay.setSpacing(6)

        range_row = QHBoxLayout()
        range_row.addWidget(QLabel("x 范围："))
        self.xmin_box = QDoubleSpinBox()
        self.xmin_box.setRange(-1000, 1000)
        self.xmin_box.setValue(-10)
        self.xmax_box = QDoubleSpinBox()
        self.xmax_box.setRange(-1000, 1000)
        self.xmax_box.setValue(10)
        range_row.addWidget(self.xmin_box)
        range_row.addWidget(QLabel("到"))
        range_row.addWidget(self.xmax_box)
        range_row.addStretch(1)

        self.replot_btn = QPushButton("🔄 重新绘图")
        self.replot_btn.setObjectName("primaryButton")
        self.replot_btn.clicked.connect(self.plot)

        set_lay.addLayout(range_row)
        set_lay.addWidget(self.replot_btn)

        panel.addWidget(scroll, 1)
        panel.addWidget(combo_frame)
        panel.addWidget(setting_frame)
        return self._wrap_layout(panel)

    def _build_right_panel(self):
        """右侧：绘图画布 + 分析按钮 + 结果文本。"""
        panel = QVBoxLayout()
        panel.setSpacing(8)

        # Matplotlib 画布 + 工具栏（支持缩放、平移、悬停坐标）
        self.canvas = MplCanvas(self, width=5, height=4, dpi=100)
        self.toolbar = NavigationToolbar(self.canvas, self)

        plot_frame = QFrame()
        plot_frame.setObjectName("card")
        plot_lay = QVBoxLayout(plot_frame)
        plot_lay.setContentsMargins(6, 6, 6, 6)
        plot_lay.addWidget(self.toolbar)
        plot_lay.addWidget(self.canvas, 1)

        # 分析按钮区
        analyze_frame = QFrame()
        analyze_frame.setObjectName("card")
        ana_lay = QVBoxLayout(analyze_frame)
        ana_lay.setContentsMargins(10, 8, 10, 8)
        ana_lay.setSpacing(6)

        ana_lay.addWidget(QLabel("🔬 函数分析"))

        row1 = QHBoxLayout()
        for text, fn in [
            ("一阶导", self.analyze_derivative1),
            ("二阶导", self.analyze_derivative2),
            ("不定积分", self.analyze_integral),
            ("定积分", self.analyze_definite_integral),
        ]:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            row1.addWidget(b)

        row2 = QHBoxLayout()
        for text, fn in [
            ("泰勒展开", self.analyze_taylor),
            ("极限", self.analyze_limit),
            ("零点", self.analyze_zeros),
            ("极值点", self.analyze_extrema),
            ("拐点", self.analyze_inflection),
        ]:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            row2.addWidget(b)

        self.report_btn = QPushButton("📄 生成分析报告")
        self.report_btn.setObjectName("primaryButton")
        self.report_btn.clicked.connect(self.generate_report)

        ana_lay.addLayout(row1)
        ana_lay.addLayout(row2)
        ana_lay.addWidget(self.report_btn)

        # 结果文本区
        self.result_text = QTextEdit()
        self.result_text.setObjectName("codeEdit")
        self.result_text.setReadOnly(True)
        self.result_text.setPlaceholderText("分析结果将显示在这里……")
        self.result_text.setFixedHeight(140)

        panel.addWidget(plot_frame, 1)
        panel.addWidget(analyze_frame)
        panel.addWidget(self.result_text)
        return self._wrap_layout(panel)

    def _wrap_layout(self, lay):
        """把一个布局放进 QWidget 返回，方便 addWidget。"""
        w = QWidget()
        w.setLayout(lay)
        return w

    # ---------------- 函数卡片管理 ----------------
    def add_function(self, expr, clear_builder=True):
        """添加一个新的函数卡片。"""
        expr = expr.strip()
        if not expr:
            return None
        card = FunctionCard(expr)
        card.delete_btn.clicked.connect(lambda: self.remove_card(card))
        card.changed.connect(self.plot)
        # 插入到 stretch 之前
        self.card_layout.insertWidget(self.card_layout.count() - 1, card)
        self.cards.append(card)
        if clear_builder and hasattr(self, "builder_edit"):
            self.builder_edit.clear()
        self.plot()
        return card

    def remove_card(self, card):
        """删除一个函数卡片。"""
        if card in self.cards:
            self.cards.remove(card)
            self.card_layout.removeWidget(card)
            card.deleteLater()
            self.plot()

    def selected_cards(self):
        """返回所有勾选「选中」的卡片。"""
        return [c for c in self.cards if c.is_selected()]

    def combine(self, op):
        """把两个选中卡片按 + - × ÷ 组合成新卡片。"""
        sel = self.selected_cards()
        if len(sel) != 2:
            QMessageBox.information(self, "提示", "请先勾选两个函数卡片再进行组合。")
            return
        f1 = sel[0].raw_expr
        f2 = sel[1].raw_expr
        ops = {"+": "+", "−": "-", "×": "*", "÷": "/"}
        new_expr = f"({f1}){ops[op]}({f2})"
        self.add_function(new_expr)

    # ---------------- 绘图 ----------------
    def _target_expr(self):
        """返回分析目标表达式：优先选中的卡片，否则第一张卡片。"""
        sel = self.selected_cards()
        if len(sel) == 1:
            e = sel[0].expression()
            if e is not None:
                return e
        for c in self.cards:
            if c.expression() is not None:
                return c.expression()
        return None

    def plot(self):
        """重新绘制所有勾选的函数曲线。"""
        ax = self.canvas.axes
        ax.clear()
        x = sympy.symbols("x")

        xmin = self.xmin_box.value()
        xmax = self.xmax_box.value()
        if xmax <= xmin:
            xmin, xmax = -10, 10

        xs = np.linspace(xmin, xmax, 2000)
        color_idx = 0

        for card in self.cards:
            if not card.is_plotted():
                continue
            expr = card.expression()
            if expr is None:
                continue
            try:
                f = lambdify_func(expr)
                ys = f(xs)
                ys = np.asarray(ys, dtype=float)
                # 忽略 NaN / inf
                mask = np.isfinite(ys)
                if not mask.any():
                    continue
                color = COLORS[color_idx % len(COLORS)]
                color_idx += 1
                ax.plot(xs[mask], ys[mask], color=color, linewidth=1.6,
                        label=card.raw_expr)
            except Exception:
                continue

        # 坐标轴样式：虚线过原点坐标轴 + 网格
        ax.axhline(0, color="#94a3b8", linewidth=1, linestyle="--")
        ax.axvline(0, color="#94a3b8", linewidth=1, linestyle="--")
        ax.grid(True, color="#e2e8f0", linewidth=0.6)
        ax.set_xlim(xmin, xmax)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if color_idx > 0:
            ax.legend(loc="best", fontsize=9)
        ax.set_title("函数图像", fontsize=12)

        self.canvas.draw()

    # ---------------- 分析辅助 ----------------
    def _append_result(self, text):
        """往结果文本框追加一行。"""
        self.result_text.append(text)

    def _clear_result(self):
        self.result_text.clear()

    def _analyze_target(self):
        """获取分析目标表达式，若不存在则提示并返回 None。"""
        expr = self._target_expr()
        if expr is None:
            QMessageBox.information(self, "提示", "请先添加合法的函数表达式。")
            return None
        return expr

    def analyze_derivative1(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        d = sympy.diff(expr, x)
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        self._append_result(f"一阶导 f'(x) = {sympy.simplify(d)}")
        self.plot_derivative(expr, d)

    def analyze_derivative2(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        d2 = sympy.diff(expr, x, 2)
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        self._append_result(f"二阶导 f''(x) = {sympy.simplify(d2)}")
        self.plot_derivative(expr, d2)

    def analyze_integral(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        try:
            integ = sympy.integrate(expr, x)
            self._append_result(f"不定积分 ∫f(x)dx = {sympy.simplify(integ)} + C")
        except Exception as e:
            self._append_result(f"不定积分求解失败：{e}")

    def analyze_definite_integral(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        a = self.xmin_box.value()
        b = self.xmax_box.value()
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        try:
            val = sympy.integrate(expr, (x, a, b))
            self._append_result(f"定积分 ∫[{a},{b}] f(x)dx = {sympy.simplify(val)} ≈ {float(val):.6f}")
        except Exception as e:
            self._append_result(f"定积分求解失败：{e}")

    def analyze_taylor(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        try:
            series = sympy.series(expr, x, 0, 6)
            self._append_result(f"在 x=0 处的 5 阶泰勒展开：")
            self._append_result(f"  {series}")
        except Exception as e:
            self._append_result(f"泰勒展开失败：{e}")

    def analyze_limit(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        # 询问要趋近的点：支持数字、oo / -oo
        text, ok = QInputDialog.getText(
            self, "求极限",
            "请输入 x 趋近的点（数字，或 oo / -oo 表示正负无穷）：",
            text="0")
        if not ok or not text.strip():
            return
        p = text.strip()
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        self._append_result("")
        try:
            if p in ("oo", "+oo", "inf"):
                target = oo
            elif p in ("-oo", "-inf"):
                target = -oo
            else:
                target = sympy.sympify(p)
        except Exception:
            self._append_result(f"无法识别的点：{p}")
            return
        self._show_limit(expr, x, target)

    def _show_limit(self, expr, x, target):
        """求并展示 x→target 的极限：存在则给出值，否则给出左右极限。"""
        # 无穷远：直接求双侧极限
        if target in (oo, -oo):
            try:
                v = sympy.limit(expr, x, target)
                self._append_result(f"lim(x→{target}) f(x) = {self._fmt_limit_value(v)}")
            except Exception as e:
                self._append_result(f"极限计算失败：{e}")
            return

        # 有限点：分别求左右极限，判断极限是否存在
        try:
            vp = sympy.limit(expr, x, target, dir="+")
        except Exception:
            vp = None
        try:
            vm = sympy.limit(expr, x, target, dir="-")
        except Exception:
            vm = None

        equal = False
        if vp is not None and vm is not None:
            try:
                equal = bool(sympy.simplify(vp - vm) == 0)
            except Exception:
                equal = False
            if not equal:
                equal = (vp == vm)   # 处理 +∞==+∞ 这类情形
        if equal:
            self._append_result(
                f"lim(x→{target}) f(x) = {self._fmt_limit_value(vp)}  （极限存在）")
        else:
            self._append_result(f"lim(x→{target}) f(x) 不存在（左右极限不相等）")
            if vp is not None:
                self._append_result(f"  右极限 x→{target}⁺ = {self._fmt_limit_value(vp)}")
            if vm is not None:
                self._append_result(f"  左极限 x→{target}⁻ = {self._fmt_limit_value(vm)}")

    def _fmt_limit_value(self, v):
        """把极限值格式化为可读字符串，区分无穷、不存在等情况。"""
        if v is sympy.zoo:
            return "∞（复无穷，无唯一极限）"
        if v is oo:
            return "+∞"
        if v is -oo:
            return "-∞"
        if v is sympy.nan:
            return "不存在（NaN）"
        if isinstance(v, sympy.AccumBounds):
            return f"无唯一极限（振荡于 {v}）"
        try:
            f = float(v)
            if np.isfinite(f):
                return f"{v} ≈ {f:.6f}"
        except Exception:
            pass
        return str(v)

    def analyze_zeros(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        zeros = self._find_zeros(expr)
        if zeros:
            self._append_result("零点（与 x 轴交点）：")
            for z in zeros:
                self._append_result(f"  x ≈ {z:.6f}")
        else:
            self._append_result("在当前范围内未找到零点。")
        self._annotate_points([(z, 0.0) for z in zeros], "零点", "#ef4444")

    def analyze_extrema(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        d1 = sympy.diff(expr, x)
        d2 = sympy.diff(expr, x, 2)
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        self._append_result(f"f'(x) = {sympy.simplify(d1)}")
        crit = self._find_zeros(d1)
        maxima, minima = [], []
        for c in crit:
            try:
                v2 = float(d2.subs(x, c))
                v1 = float(expr.subs(x, c))
                if v2 < 0:
                    maxima.append((c, v1))
                elif v2 > 0:
                    minima.append((c, v1))
            except Exception:
                continue
        if maxima:
            self._append_result("极大值点：")
            for c, v in maxima:
                self._append_result(f"  x ≈ {c:.6f},  f = {v:.6f}")
        if minima:
            self._append_result("极小值点：")
            for c, v in minima:
                self._append_result(f"  x ≈ {c:.6f},  f = {v:.6f}")
        if not maxima and not minima:
            self._append_result("在当前范围内未找到极值点。")
        pts = [(c, v) for c, v in maxima + minima]
        self._annotate_points(pts, "极值", "#f59e0b")

    def analyze_inflection(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        d2 = sympy.diff(expr, x, 2)
        self._clear_result()
        self._append_result(f"原函数 f(x) = {sympy.simplify(expr)}")
        self._append_result(f"f''(x) = {sympy.simplify(d2)}")
        infl = self._find_zeros(d2)
        pts = []
        if infl:
            self._append_result("拐点：")
            for c in infl:
                try:
                    v = float(expr.subs(x, c))
                    pts.append((c, v))
                    self._append_result(f"  x ≈ {c:.6f},  f = {v:.6f}")
                except Exception:
                    continue
        else:
            self._append_result("在当前范围内未找到拐点。")
        self._annotate_points(pts, "拐点", "#8b5cf6")

    # ---------------- 分析报告 ----------------
    def generate_report(self):
        expr = self._analyze_target()
        if expr is None:
            return
        x = sympy.symbols("x")
        self._clear_result()
        self._append_result("========== 函数分析报告 ==========")
        self._append_result(f"f(x) = {sympy.simplify(expr)}")
        self._append_result("")

        # 1. 定义域
        domain = self._domain(expr, x)
        self._append_result(f"【定义域】{domain}")

        # 2. 奇偶性
        self._append_result(f"【奇偶性】{self._parity(expr, x)}")

        # 3. 单调区间
        self._append_result(f"【单调区间】{self._monotonic(expr, x)}")

        # 4. 凹凸区间
        self._append_result(f"【凹凸区间】{self._concavity(expr, x)}")

        # 5. 极值点
        d1 = sympy.diff(expr, x)
        d2 = sympy.diff(expr, x, 2)
        crit = self._find_zeros(d1)
        extrema_txt = []
        for c in crit:
            try:
                v2 = float(d2.subs(x, c))
                v1 = float(expr.subs(x, c))
                kind = "极大值" if v2 < 0 else ("极小值" if v2 > 0 else "驻点")
                extrema_txt.append(f"x≈{c:.4f} ({kind}, f={v1:.4f})")
            except Exception:
                continue
        self._append_result(f"【极值点】{'; '.join(extrema_txt) if extrema_txt else '无'}")

        # 6. 拐点
        infl = self._find_zeros(d2)
        infl_txt = []
        for c in infl:
            try:
                v = float(expr.subs(x, c))
                infl_txt.append(f"x≈{c:.4f}, f={v:.4f}")
            except Exception:
                continue
        self._append_result(f"【拐点】{'; '.join(infl_txt) if infl_txt else '无'}")

        # 7. 渐近线（并在图上虚线标注）
        asymptotes = self._asymptotes(expr, x)
        asym_txt = self._format_asymptotes(asymptotes)
        self._append_result(f"【渐近线】{'; '.join(asym_txt) if asym_txt else '无'}")
        # 先重绘函数曲线（并刷新坐标范围），再叠加渐近线，避免被 clear 清掉
        self.plot()
        self._annotate_asymptotes(asymptotes)

    # ---------------- 数值根查找 ----------------
    def _find_zeros(self, expr, n=2000):
        """在当前 x 范围内数值查找 expr=0 的实根（符号解失败时用采样+二分）。"""
        x = sympy.symbols("x")
        xmin = self.xmin_box.value()
        xmax = self.xmax_box.value()
        roots = set()
        # 仅对多项式（或有理函数约分后的分子）做符号求解，
        # 避免 sympy.solve 在超越方程（sin/cos/exp 等）上长时间卡死。
        try:
            rat = sympy.together(sympy.cancel(expr))
            num, _den = rat.as_numer_denom()
            if num.is_polynomial(x):
                for s in sympy.solve(num, x):
                    try:
                        f = float(sympy.N(s))
                        if sympy.im(s) == 0 or abs(float(sympy.im(s))) < 1e-9:
                            if xmin <= f <= xmax:
                                roots.add(round(f, 6))
                    except Exception:
                        pass
        except Exception:
            pass

        # 数值采样 + 二分细化
        try:
            f = lambdify_func(expr)
            xs = np.linspace(xmin, xmax, n)
            ys = np.asarray(f(xs), dtype=float)
            for i in range(len(xs) - 1):
                y0, y1 = ys[i], ys[i + 1]
                if not (np.isfinite(y0) and np.isfinite(y1)):
                    continue
                if y0 == 0:
                    roots.add(round(float(xs[i]), 6))
                elif y0 * y1 < 0:
                    # 二分法细化
                    a, b = xs[i], xs[i + 1]
                    for _ in range(60):
                        m = (a + b) / 2
                        ym = float(np.asarray(f(m), dtype=float))
                        if ym == 0:
                            break
                        if float(y0) * ym < 0:
                            b = m
                        else:
                            a = m
                    roots.add(round((a + b) / 2, 6))
        except Exception:
            pass
        return sorted(roots)

    # ---------------- 报告辅助计算 ----------------
    def _domain(self, expr, x):
        """近似求定义域。"""
        try:
            from sympy.calculus.util import continuous_domain
            dom = continuous_domain(expr, x, sympy.S.Reals)
            return str(dom)
        except Exception:
            return "全体实数（近似）"

    def _parity(self, expr, x):
        """判断奇偶性。"""
        try:
            fx_neg = sympy.simplify(expr.subs(x, -x))
            if sympy.simplify(fx_neg - expr) == 0:
                return "偶函数（f(-x)=f(x)）"
            if sympy.simplify(fx_neg + expr) == 0:
                return "奇函数（f(-x)=-f(x)）"
            return "非奇非偶"
        except Exception:
            return "无法判断"

    def _monotonic(self, expr, x):
        """根据导函数符号求单调区间（近似）。"""
        d1 = sympy.diff(expr, x)
        crit = self._find_zeros(d1)
        xmin = self.xmin_box.value()
        xmax = self.xmax_box.value()
        bounds = [xmin] + crit + [xmax]
        bounds = sorted(set(bounds))
        parts = []
        f = lambdify_func(d1)
        for i in range(len(bounds) - 1):
            mid = (bounds[i] + bounds[i + 1]) / 2
            try:
                v = float(np.asarray(f(mid), dtype=float))
            except Exception:
                continue
            a, b = bounds[i], bounds[i + 1]
            if v > 0:
                parts.append(f"({a:.2f},{b:.2f})↑")
            elif v < 0:
                parts.append(f"({a:.2f},{b:.2f})↓")
        return " ".join(parts) if parts else "无法判断"

    def _concavity(self, expr, x):
        """根据二阶导符号求凹凸区间（近似）。"""
        d2 = sympy.diff(expr, x, 2)
        crit = self._find_zeros(d2)
        xmin = self.xmin_box.value()
        xmax = self.xmax_box.value()
        bounds = [xmin] + crit + [xmax]
        bounds = sorted(set(bounds))
        parts = []
        f = lambdify_func(d2)
        for i in range(len(bounds) - 1):
            mid = (bounds[i] + bounds[i + 1]) / 2
            try:
                v = float(np.asarray(f(mid), dtype=float))
            except Exception:
                continue
            a, b = bounds[i], bounds[i + 1]
            if v > 0:
                parts.append(f"({a:.2f},{b:.2f})凹")
            elif v < 0:
                parts.append(f"({a:.2f},{b:.2f})凸")
        return " ".join(parts) if parts else "无法判断"

    def _asymptotes(self, expr, x):
        """求水平/垂直/斜渐近线，返回结构化字典列表。"""
        result = []
        # 水平渐近线
        try:
            lp = sympy.limit(expr, x, oo)
            if lp.is_finite:
                result.append({"type": "水平", "y": float(lp)})
        except Exception:
            pass
        try:
            lm = sympy.limit(expr, x, -oo)
            if lm.is_finite:
                result.append({"type": "水平", "y": float(lm)})
        except Exception:
            pass

        # 垂直渐近线：有理函数分母零点（仅对多项式分母做符号求解，避免卡死）
        try:
            num, den = sympy.together(expr).as_numer_denom()
            if den.has(x) and den.is_polynomial(x):
                for s in sympy.solve(den, x):
                    try:
                        v = float(sympy.N(s))
                        # 排除分子同根（可去间断点）
                        if float(sympy.N(num.subs(x, s))) != 0:
                            result.append({"type": "垂直", "x": v})
                    except Exception:
                        continue
        except Exception:
            pass

        # 斜渐近线 y = m x + b
        try:
            m = sympy.limit(expr / x, x, oo)
            if m.is_finite and m != 0:
                b = sympy.limit(expr - m * x, x, oo)
                if b.is_finite:
                    result.append({"type": "斜", "m": float(m), "b": float(b)})
        except Exception:
            pass

        # 去重
        seen = set()
        out = []
        for a in result:
            key = (a["type"], a.get("y"), a.get("x"), a.get("m"), a.get("b"))
            if key not in seen:
                seen.add(key)
                out.append(a)
        return out

    def _format_asymptotes(self, asymptotes):
        """把结构化渐近线转成显示字符串列表。"""
        parts = []
        for a in asymptotes:
            if a["type"] == "水平":
                parts.append(f"水平 y={a['y']:.4f}")
            elif a["type"] == "垂直":
                parts.append(f"垂直 x={a['x']:.4f}")
            else:
                b = a["b"]
                sign = "+" if b >= 0 else "-"
                parts.append(f"斜 y={a['m']:.4f}x {sign} {abs(b):.4f}")
        return parts

    # ---------------- 图上标注 ----------------
    def _annotate_points(self, pts, label, color):
        """在图上标注点（(x, y) 列表）。"""
        ax = self.canvas.axes
        for (px, py) in pts:
            if np.isfinite(py):
                ax.plot(px, py, marker="o", markersize=6, color=color,
                        label=f"{label}({px:.2f})")
        self.canvas.draw()

    def _annotate_asymptotes(self, asymptotes):
        """在图上用虚线标注渐近线（结构化字典）。"""
        ax = self.canvas.axes
        xmin, xmax = ax.get_xlim()
        for a in asymptotes:
            if a["type"] == "水平":
                ax.axhline(a["y"], color="#64748b", linestyle="--", linewidth=1.2,
                           label="渐近线")
            elif a["type"] == "垂直":
                ax.axvline(a["x"], color="#64748b", linestyle="--", linewidth=1.2,
                           label="渐近线")
            else:  # 斜渐近线
                xs = np.array([xmin, xmax])
                ax.plot(xs, a["m"] * xs + a["b"], color="#64748b",
                        linestyle="--", linewidth=1.2, label="渐近线")
        self.canvas.draw()

    def plot_derivative(self, expr, derivative):
        """在图上叠加绘制导函数（虚线）。"""
        x = sympy.symbols("x")
        xmin = self.xmin_box.value()
        xmax = self.xmax_box.value()
        xs = np.linspace(xmin, xmax, 2000)
        try:
            f = lambdify_func(derivative)
            ys = np.asarray(f(xs), dtype=float)
            mask = np.isfinite(ys)
            self.canvas.axes.plot(xs[mask], ys[mask], color="#0ea5e9",
                                  linestyle="--", linewidth=1.6, label="导函数")
            self.canvas.axes.legend(loc="best", fontsize=9)
        except Exception:
            pass
        self.canvas.draw()
