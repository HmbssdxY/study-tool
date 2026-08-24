# -*- coding: utf-8 -*-
"""
control_module.py —— 自动控制分析页面

功能：
  1. 根轨迹分析（control.root_locus）
  2. 时域分析（阶跃 / 脉冲 / 斜坡响应 + 性能指标）
  3. 频域分析（伯德图 / 奈奎斯特图 / 尼科尔斯图 + 稳定裕度）
  4. 稳定性分析（劳斯表 / 极点分布 / 主导极点）
  5. 系统预设（比例 / 积分 / 惯性 / 二阶振荡 / PID）
"""

import re

import numpy as np
import control

# ---------- Matplotlib 配置 ----------
import matplotlib
matplotlib.use("QtAgg")
import matplotlib as mpl
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
mpl.rcParams["axes.unicode_minus"] = False

# ---------- PySide6 控件 ----------
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFrame, QLabel, QLineEdit, QPushButton,
    QTabWidget, QTextEdit, QDoubleSpinBox, QSizePolicy
)
from PySide6.QtCore import Qt


class MplCanvas(FigureCanvas):
    """Matplotlib 画布封装。"""

    def __init__(self, parent=None, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


def parse_coeffs(text, strip_gain=False):
    """把空格分隔的字符串解析成浮点系数列表。

    strip_gain=True 时忽略 K / K*（根轨迹增益记号），例如 "K 1 2" -> [1, 2]。
    """
    try:
        s = text.strip()
        if strip_gain and re.search(r"K\*?", s, re.IGNORECASE):
            s = re.sub(r"K\*?", "", s, flags=re.IGNORECASE)
        parts = s.split()
        return [float(p) for p in parts if p != ""]
    except Exception:
        return None


# Unicode 上标数字，用于把 s^n 显示成 sⁿ
_SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"


def superscript(n):
    """把非负整数 n 转成上标字符串，如 2 -> '²'，10 -> '¹⁰'。"""
    return "".join(_SUP[int(d)] for d in str(n))


def format_poly(coeffs, var="s"):
    """把降幂排列的系数列表格式化为标准多项式字符串，如 [1,2,1] -> '1s² + 2s¹ + 1s⁰'。

    正确处理负系数与正负号连接（避免出现 ' + -2s'）。
    """
    if not coeffs:
        return "0"
    n = len(coeffs) - 1
    terms = []
    for i, c in enumerate(coeffs):
        power = n - i
        c_str = f"{abs(c):g}"
        if power == 0:
            term = c_str
        elif power == 1:
            term = f"{c_str}{var}"
        else:
            term = f"{c_str}{var}{superscript(power)}"
        terms.append((c >= 0, term))

    out = ""
    for idx, (positive, term) in enumerate(terms):
        if idx == 0:
            out += term if positive else "-" + term
        else:
            out += (" + " + term) if positive else (" - " + term)
    return out


def make_tf(num_text, den_text, strip_gain=False):
    """根据分子/分母系数文本创建 control.TransferFunction；失败返回 (None, 错误信息)。

    strip_gain=True 时，分子可含 K / K* 记号（根轨迹增益），该记号会被忽略；
    若分子只有 K 记号，则视为 K·1（即分子系数 [1]）。
    """
    num = parse_coeffs(num_text, strip_gain=strip_gain)
    den = parse_coeffs(den_text)
    if strip_gain and num == []:
        num = [1]
    if not num:
        return None, "分子系数为空或格式错误"
    if not den:
        return None, "分母系数为空或格式错误"
    try:
        sys = control.TransferFunction(num, den)
        return sys, None
    except Exception as e:
        return None, str(e)


class ControlPage(QWidget):
    """自动控制页面主体。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.addTab(self._build_root_locus_tab(), "🛰️ 根轨迹")
        self.tabs.addTab(self._build_time_tab(), "⏱️ 时域分析")
        self.tabs.addTab(self._build_freq_tab(), "📈 频域分析")
        self.tabs.addTab(self._build_stability_tab(), "🛡️ 稳定性分析")
        self.tabs.addTab(self._build_preset_tab(), "🧩 系统预设")
        root.addWidget(self.tabs)

    # =========================================================
    #  通用：把输入框 + 画布组合成一个标签页
    # =========================================================
    def _make_tf_inputs(self, num_default="1", den_default="1 1"):
        """创建分子/分母系数输入 + 实时传函公式预览，返回 (容器, num_edit, den_edit)。"""
        num_edit = QLineEdit(num_default)
        num_edit.setObjectName("codeEdit")
        den_edit = QLineEdit(den_default)
        den_edit.setObjectName("codeEdit")

        # 实时公式预览标签：把系数还原成标准传函 G(s)
        preview = QLabel("")
        preview.setStyleSheet("color:#2563eb; font-size:13px; font-weight:500;")
        preview.setWordWrap(True)

        def update_preview():
            num = parse_coeffs(num_edit.text())
            den = parse_coeffs(den_edit.text())
            if num and den:
                n_str = format_poly(num)
                d_str = format_poly(den)
                preview.setText(f"G(s) = ( {n_str} ) / ( {d_str} )")
            else:
                preview.setText("")

        num_edit.textChanged.connect(lambda _: update_preview())
        den_edit.textChanged.connect(lambda _: update_preview())

        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(QLabel("分子系数："))
        row.addWidget(num_edit, 1)
        row.addWidget(QLabel("分母系数："))
        row.addWidget(den_edit, 1)
        lay.addLayout(row)

        hint = QLabel("系数按 s 的降幂排列，空格分隔（例如分母 1 2 1 表示 s²+2s+1）")
        hint.setStyleSheet("color:#94a3b8; font-size:11px;")
        lay.addWidget(hint)
        lay.addWidget(preview)

        update_preview()
        return w, num_edit, den_edit

    def _make_canvas_box(self):
        """创建带工具栏的画布盒子。"""
        canvas = MplCanvas(self, width=5, height=4, dpi=100)
        toolbar = NavigationToolbar(canvas, self)
        box = QFrame()
        box.setObjectName("card")
        lay = QVBoxLayout(box)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.addWidget(toolbar)
        lay.addWidget(canvas, 1)
        return box, canvas

    # =========================================================
    #  1. 根轨迹
    # =========================================================
    def _build_root_locus_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # 参数输入行
        param_row = QHBoxLayout()
        self.rl_num_edit = QLineEdit("1")
        self.rl_num_edit.setObjectName("codeEdit")
        self.rl_den_edit = QLineEdit("1 3 2 0")
        self.rl_den_edit.setObjectName("codeEdit")
        self.rl_kmin = QDoubleSpinBox()
        self.rl_kmin.setRange(0, 100000)
        self.rl_kmin.setValue(0)
        self.rl_kmax = QDoubleSpinBox()
        self.rl_kmax.setRange(0.001, 1000000)
        self.rl_kmax.setValue(100)
        self.rl_zeta = QDoubleSpinBox()
        self.rl_zeta.setRange(0.0, 0.99)
        self.rl_zeta.setValue(0.707)
        self.rl_zeta.setDecimals(3)

        param_row.addWidget(QLabel("分子系数："))
        param_row.addWidget(self.rl_num_edit, 1)
        param_row.addWidget(QLabel("分母系数："))
        param_row.addWidget(self.rl_den_edit, 2)

        # 实时开环传函公式预览
        self.rl_preview = QLabel("")
        self.rl_preview.setStyleSheet("color:#2563eb; font-size:13px; font-weight:500;")
        self.rl_preview.setWordWrap(True)

        def update_rl_preview():
            num = parse_coeffs(self.rl_num_edit.text(), strip_gain=True)
            den = parse_coeffs(self.rl_den_edit.text())
            if num is not None and den:
                if not num:
                    num = [1]
                self.rl_preview.setText(
                    f"开环 G(s) = K · ( {format_poly(num)} ) / ( {format_poly(den)} )")
            else:
                self.rl_preview.setText("")
        self.rl_num_edit.textChanged.connect(lambda _: update_rl_preview())
        self.rl_den_edit.textChanged.connect(lambda _: update_rl_preview())
        update_rl_preview()

        rl_hint = QLabel(
            "分子可含 K 或 K*（根轨迹增益，可省略）；根轨迹随增益 K 从 K范围 变化。")
        rl_hint.setStyleSheet("color:#94a3b8; font-size:11px;")

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("K 范围："))
        row2.addWidget(self.rl_kmin)
        row2.addWidget(QLabel("到"))
        row2.addWidget(self.rl_kmax)
        row2.addWidget(QLabel("阻尼比 ζ："))
        row2.addWidget(self.rl_zeta)
        self.rl_plot_btn = QPushButton("🛰️ 绘制根轨迹")
        self.rl_plot_btn.setObjectName("primaryButton")
        self.rl_plot_btn.clicked.connect(self.plot_root_locus)
        row2.addWidget(self.rl_plot_btn)
        row2.addStretch(1)

        self.rl_result = QTextEdit()
        self.rl_result.setObjectName("codeEdit")
        self.rl_result.setReadOnly(True)
        self.rl_result.setFixedHeight(90)

        self.rl_canvas_box, self.rl_canvas = self._make_canvas_box()

        lay.addLayout(param_row)
        lay.addWidget(self.rl_preview)
        lay.addWidget(rl_hint)
        lay.addLayout(row2)
        lay.addWidget(self.rl_result)
        lay.addWidget(self.rl_canvas_box, 1)
        return page

    def plot_root_locus(self):
        sys, err = make_tf(self.rl_num_edit.text(), self.rl_den_edit.text(),
                           strip_gain=True)
        if sys is None:
            self.rl_result.setText(f"传函错误：{err}")
            return

        kmin = self.rl_kmin.value()
        kmax = self.rl_kmax.value()
        zeta = self.rl_zeta.value()
        kvect = np.linspace(kmin, kmax, 2000)

        # 计算根轨迹（使用 control 0.10 的新 API：root_locus_map）
        try:
            loci = control.root_locus_map(sys, gains=kvect)
            roots = loci.loci
        except Exception as e:
            self.rl_result.setText(f"根轨迹计算失败：{e}")
            return

        ax = self.rl_canvas.axes
        ax.clear()

        # 绘制分支（按行，每行是一条分支随 K 的变化）
        for i in range(roots.shape[1]):
            r = roots[:, i]
            ax.plot(np.real(r), np.imag(r), color="#2563eb", linewidth=1.4)

        # 零点（圆圈）与极点（叉号）
        zeros = sys.zeros()
        poles = sys.poles()
        if len(zeros) > 0:
            ax.plot(np.real(zeros), np.imag(zeros), "o", markersize=8,
                    mfc="white", mec="#10b981", mew=2, label="零点")
        if len(poles) > 0:
            ax.plot(np.real(poles), np.imag(poles), "x", markersize=9,
                    color="#ef4444", mew=2, label="极点")

        # 等阻尼比线
        theta = np.arccos(zeta)
        rmax = max(abs(np.real(roots).min()), abs(np.real(roots).max()),
                   abs(np.imag(roots).min()), abs(np.imag(roots).max()), 1) * 1.3
        line = np.array([-rmax * np.cos(theta), 0, -rmax * np.cos(theta)])
        imag = np.array([rmax * np.sin(theta), 0, -rmax * np.sin(theta)])
        ax.plot(line, imag, color="#f59e0b", linestyle="--", linewidth=1.2,
                label=f"等阻尼比 ζ={zeta}")

        # 渐近线
        self._draw_asymptotes(ax, zeros, poles)

        # 分离点与虚轴交点
        self._mark_breakaway_and_crossing(ax, roots)

        # 坐标轴与网格
        ax.axhline(0, color="#94a3b8", linewidth=0.8)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("实轴")
        ax.set_ylabel("虚轴")
        ax.set_title("根轨迹")
        ax.legend(loc="best", fontsize=8)
        ax.axis("equal")
        self.rl_canvas.draw()

        # 文字结果
        info = []
        info.append(f"开环零点：{np.round(zeros, 4).tolist()}")
        info.append(f"开环极点：{np.round(poles, 4).tolist()}")
        info.append(f"分支数：{roots.shape[1]} 条")
        self.rl_result.setPlainText("\n".join(info))

    def _draw_asymptotes(self, ax, zeros, poles):
        """绘制根轨迹渐近线。"""
        nz, npoles = len(zeros), len(poles)
        if npoles <= nz:
            return
        center = (sum(poles) - sum(zeros)) / (npoles - nz)
        center = complex(center)
        rmax = 10.0
        for k in range(npoles - nz):
            angle = (2 * k + 1) * np.pi / (npoles - nz)
            direction = np.cos(angle) + 1j * np.sin(angle)
            p1 = center + direction * rmax
            p2 = center - direction * rmax
            ax.plot([p1.real, p2.real], [p1.imag, p2.imag],
                    color="#94a3b8", linestyle=":", linewidth=1.0,
                    label="渐近线" if k == 0 else None)

    def _mark_breakaway_and_crossing(self, ax, roots):
        """标记分离点（实轴）与虚轴交点。"""
        # 虚轴交点：实部接近 0 的点
        crossing = []
        for i in range(roots.shape[1]):
            r = roots[:, i]
            for j in range(len(r)):
                if abs(np.real(r[j])) < 1e-3 and abs(np.imag(r[j])) > 1e-3:
                    crossing.append(complex(0, np.imag(r[j])))
        if crossing:
            ax.plot([0] * len(crossing), [c.imag for c in crossing],
                    marker="s", markersize=7, color="#ec4899",
                    label="虚轴交点", linestyle="None")
            self.rl_result.append(f"虚轴交点：{np.round([c.imag for c in crossing], 4).tolist()}")

    # =========================================================
    #  2. 时域分析
    # =========================================================
    def _build_time_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        inputs, self.time_num_edit, self.time_den_edit = self._make_tf_inputs("1", "1 2 1")
        lay.addWidget(inputs)

        btn_row = QHBoxLayout()
        for text, fn in [("阶跃响应", self.plot_step),
                         ("脉冲响应", self.plot_impulse),
                         ("斜坡响应", self.plot_ramp)]:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.time_result = QTextEdit()
        self.time_result.setObjectName("codeEdit")
        self.time_result.setReadOnly(True)
        self.time_result.setFixedHeight(110)

        self.time_canvas_box, self.time_canvas = self._make_canvas_box()
        lay.addWidget(self.time_result)
        lay.addWidget(self.time_canvas_box, 1)
        return page

    def _time_sys(self):
        sys, err = make_tf(self.time_num_edit.text(), self.time_den_edit.text())
        if sys is None:
            self.time_result.setText(f"传函错误：{err}")
        return sys

    def _time_metrics(self, sys):
        """返回阶跃性能指标文本。"""
        try:
            info = control.step_info(sys)
            lines = []
            lines.append(f"上升时间 RiseTime = {info.get('RiseTime', float('nan')):.4f} s")
            lines.append(f"峰值时间 PeakTime = {info.get('PeakTime', float('nan')):.4f} s")
            lines.append(f"超调量 Overshoot = {info.get('Overshoot', float('nan')):.2f} %")
            lines.append(f"调节时间 SettlingTime = {info.get('SettlingTime', float('nan')):.4f} s")
            lines.append(f"稳态值 SteadyStateValue = {info.get('SteadyStateValue', float('nan')):.4f}")
            ssv = info.get('SteadyStateValue', float('nan'))
            if np.isfinite(ssv):
                lines.append(f"稳态误差 e_ss = {1 - ssv:.4f}")
            return "\n".join(lines)
        except Exception as e:
            return f"指标计算失败：{e}"

    def plot_step(self):
        sys = self._time_sys()
        if sys is None:
            return
        t, y = control.step_response(sys)
        ax = self.time_canvas.axes
        ax.clear()
        ax.plot(t, y, color="#2563eb", linewidth=1.6, label="阶跃响应")
        ax.axhline(y[-1] if len(y) else 0, color="#94a3b8", linestyle="--", linewidth=0.8)
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("时间 t (s)")
        ax.set_ylabel("幅值")
        ax.set_title("单位阶跃响应")
        ax.legend(loc="best", fontsize=8)
        self.time_canvas.draw()
        self.time_result.setPlainText(self._time_metrics(sys))

    def plot_impulse(self):
        sys = self._time_sys()
        if sys is None:
            return
        t, y = control.impulse_response(sys)
        ax = self.time_canvas.axes
        ax.clear()
        ax.plot(t, y, color="#8b5cf6", linewidth=1.6, label="脉冲响应")
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("时间 t (s)")
        ax.set_ylabel("幅值")
        ax.set_title("单位脉冲响应")
        ax.legend(loc="best", fontsize=8)
        self.time_canvas.draw()
        self.time_result.setPlainText("已绘制单位脉冲响应曲线。")

    def plot_ramp(self):
        sys = self._time_sys()
        if sys is None:
            return
        t = np.linspace(0, 10, 1000)
        u = t  # 斜坡输入 r(t) = t
        t, y = control.forced_response(sys, t, u)
        ax = self.time_canvas.axes
        ax.clear()
        ax.plot(t, y, color="#10b981", linewidth=1.6, label="斜坡响应")
        ax.plot(t, u, color="#94a3b8", linestyle="--", linewidth=1.2, label="斜坡输入")
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("时间 t (s)")
        ax.set_ylabel("幅值")
        ax.set_title("单位斜坡响应")
        ax.legend(loc="best", fontsize=8)
        self.time_canvas.draw()

        # 稳态误差（斜坡）
        try:
            if len(t) > 0:
                err = u[-1] - y[-1]
                self.time_result.setPlainText(f"斜坡输入稳态误差 e_ss ≈ {err:.4f}")
        except Exception:
            pass

    # =========================================================
    #  3. 频域分析
    # =========================================================
    def _build_freq_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        inputs, self.freq_num_edit, self.freq_den_edit = self._make_tf_inputs("1", "1 2 1 0")
        lay.addWidget(inputs)

        btn_row = QHBoxLayout()
        for text, fn in [("伯德图", self.plot_bode),
                         ("奈奎斯特图", self.plot_nyquist),
                         ("尼科尔斯图", self.plot_nichols)]:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self.freq_result = QTextEdit()
        self.freq_result.setObjectName("codeEdit")
        self.freq_result.setReadOnly(True)
        self.freq_result.setFixedHeight(80)

        self.freq_canvas_box, self.freq_canvas = self._make_canvas_box()
        lay.addWidget(self.freq_result)
        lay.addWidget(self.freq_canvas_box, 1)
        return page

    def _freq_sys(self):
        sys, err = make_tf(self.freq_num_edit.text(), self.freq_den_edit.text())
        if sys is None:
            self.freq_result.setText(f"传函错误：{err}")
        return sys

    def _margin_text(self, sys):
        """返回增益/相位裕度文本。"""
        try:
            gm, pm, wcg, wcp = control.margin(sys)
            gm_db = 20 * np.log10(gm) if gm is not None and gm > 0 else float("nan")
            return (f"增益裕度 GM = {gm_db:.2f} dB（{gm:.4f}），穿越频率 ωcg = {wcg:.4f} rad/s\n"
                    f"相位裕度 PM = {pm:.2f}°，剪切频率 ωcp = {wcp:.4f} rad/s")
        except Exception as e:
            return f"裕度计算失败：{e}"

    def plot_bode(self):
        sys = self._freq_sys()
        if sys is None:
            return
        # 手动计算并绘制，便于控制样式
        fr = control.frequency_response(sys)
        omega = np.asarray(fr.omega).ravel()
        mag_db = 20 * np.log10(np.asarray(fr.magnitude).ravel())
        phase_deg = np.degrees(np.asarray(fr.phase).ravel())
        ax = self.freq_canvas.axes
        ax.clear()
        ax.semilogx(omega, mag_db, color="#2563eb", linewidth=1.6, label="幅频 (dB)")
        ax.grid(True, which="both", color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("频率 ω (rad/s)")
        ax.set_ylabel("幅值 (dB)", color="#2563eb")
        ax.set_title("伯德图（幅频）")

        ax2 = ax.twinx()
        ax2.semilogx(omega, phase_deg, color="#ef4444", linewidth=1.6, label="相频 (°)")
        ax2.set_ylabel("相位 (°)", color="#ef4444")
        self.freq_canvas.draw()
        self.freq_result.setPlainText(self._margin_text(sys))

    def plot_nyquist(self):
        sys = self._freq_sys()
        if sys is None:
            return
        # 获取奈奎斯特数据（control 0.10 新 API：nyquist_response）
        nr = control.nyquist_response(sys)
        H = np.asarray(nr.response).ravel()
        real = np.real(H)
        imag = np.imag(H)
        ax = self.freq_canvas.axes
        ax.clear()
        ax.plot(real, imag, color="#2563eb", linewidth=1.6, label="Nyquist")
        ax.plot(real, -imag, color="#94a3b8", linestyle="--",
                linewidth=1.0, label="镜像")
        ax.plot(-1, 0, marker="+", markersize=10, color="#ef4444", label="(-1,0)")
        ax.axhline(0, color="#94a3b8", linewidth=0.8)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("实轴")
        ax.set_ylabel("虚轴")
        ax.set_title("奈奎斯特图")
        ax.legend(loc="best", fontsize=8)
        self.freq_canvas.draw()
        self.freq_result.setPlainText(self._margin_text(sys))

    def plot_nichols(self):
        sys = self._freq_sys()
        if sys is None:
            return
        fr = control.frequency_response(sys)
        mag_db = 20 * np.log10(np.asarray(fr.magnitude).ravel())
        phase_deg = np.degrees(np.asarray(fr.phase).ravel())
        ax = self.freq_canvas.axes
        ax.clear()
        ax.plot(phase_deg, mag_db, color="#8b5cf6", linewidth=1.6, label="Nichols")
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("相位 (°)")
        ax.set_ylabel("幅值 (dB)")
        ax.set_title("尼科尔斯图")
        ax.legend(loc="best", fontsize=8)
        self.freq_canvas.draw()
        self.freq_result.setPlainText(self._margin_text(sys))

    # =========================================================
    #  4. 稳定性分析
    # =========================================================
    def _build_stability_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        inputs, self.stab_num_edit, self.stab_den_edit = self._make_tf_inputs("1", "1 2 2 1")
        lay.addWidget(inputs)

        self.stab_btn = QPushButton("🛡️ 分析稳定性")
        self.stab_btn.setObjectName("primaryButton")
        self.stab_btn.clicked.connect(self.plot_stability)
        lay.addWidget(self.stab_btn)

        self.stab_result = QTextEdit()
        self.stab_result.setObjectName("codeEdit")
        self.stab_result.setReadOnly(True)
        self.stab_result.setFixedHeight(160)

        self.stab_canvas_box, self.stab_canvas = self._make_canvas_box()
        lay.addWidget(self.stab_result)
        lay.addWidget(self.stab_canvas_box, 1)
        return page

    def _routh_table(self, den):
        """构造劳斯表，返回二维列表（可能含 NaN 标记）。"""
        n = len(den)
        # 第一、二行
        rows = []
        row0 = den[0::2]
        row1 = den[1::2]
        # 补齐长度
        maxlen = max(len(row0), len(row1))
        row0 += [0] * (maxlen - len(row0))
        row1 += [0] * (maxlen - len(row1))
        rows.append(row0)
        rows.append(row1)

        for i in range(2, n):
            prev1 = rows[i - 1]
            prev2 = rows[i - 2]
            new_row = []
            for j in range(maxlen):
                a = prev2[0]
                b = prev1[0]
                c = prev2[j + 1] if j + 1 < len(prev2) else 0
                d = prev1[j + 1] if j + 1 < len(prev1) else 0
                if abs(b) < 1e-12:
                    new_row.append(float("nan"))
                else:
                    new_row.append((b * c - a * d) / b)
            rows.append(new_row)
        return rows

    def plot_stability(self):
        sys, err = make_tf(self.stab_num_edit.text(), self.stab_den_edit.text())
        if sys is None:
            self.stab_result.setText(f"传函错误：{err}")
            return

        num = parse_coeffs(self.stab_num_edit.text())
        den = parse_coeffs(self.stab_den_edit.text())

        # 劳斯表
        routh = self._routh_table(den)
        lines = ["===== 劳斯表 ====="]
        labels = ["s^" + str(len(den) - 1 - i) if i < len(den) - 1 else "s^0" for i in range(len(den))]
        for i, row in enumerate(routh):
            cells = [f"{v:.4f}" if not np.isnan(v) else "ε" for v in row]
            lines.append(f"{labels[i]:>4} | " + "   ".join(cells))

        # 第一列符号变化次数 = 右半平面极点个数
        first_col = [row[0] for row in routh if not np.isnan(row[0])]
        sign_changes = 0
        for i in range(1, len(first_col)):
            if first_col[i] * first_col[i - 1] < 0:
                sign_changes += 1

        # 极点
        poles = sys.poles()
        dominant = min(poles, key=lambda p: abs(p.real))

        stable = all(p.real < 0 for p in poles)
        lines.append("")
        lines.append(f"特征多项式：{' + '.join(f'{den[i]}·s^{len(den)-1-i}' for i in range(len(den)))}")
        lines.append(f"极点：{[f'{p.real:.4f}{p.imag:+.4f}j' for p in poles]}")
        lines.append(f"右半平面极点个数（劳斯第一列变号次数）：{sign_changes}")
        lines.append(f"主导极点：{dominant.real:.4f}{dominant.imag:+.4f}j")
        lines.append("")
        if stable:
            lines.append("结论：✅ 系统稳定（所有极点均位于左半平面）")
        else:
            lines.append("结论：❌ 系统不稳定（存在位于右半平面或虚轴上的极点）")
        self.stab_result.setPlainText("\n".join(lines))

        # 极点分布图
        ax = self.stab_canvas.axes
        ax.clear()
        ax.plot([p.real for p in poles], [p.imag for p in poles],
                "x", markersize=10, color="#ef4444", mew=2, label="极点")
        zeros = sys.zeros()
        if len(zeros) > 0:
            ax.plot([z.real for z in zeros], [z.imag for z in zeros],
                    "o", markersize=8, mfc="white", mec="#10b981", mew=2, label="零点")
        ax.axhline(0, color="#94a3b8", linewidth=0.8)
        ax.axvline(0, color="#94a3b8", linewidth=0.8)
        # 左半平面淡色填充
        xlim = ax.get_xlim()
        ax.axvspan(xlim[0], 0, color="#10b981", alpha=0.06)
        ax.grid(True, color="#e2e8f0", linewidth=0.5)
        ax.set_xlabel("实轴")
        ax.set_ylabel("虚轴")
        ax.set_title("极点分布图")
        ax.legend(loc="best", fontsize=8)
        self.stab_canvas.draw()

    # =========================================================
    #  5. 系统预设
    # =========================================================
    def _build_preset_tab(self):
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # 参数输入
        param_frame = QFrame()
        param_frame.setObjectName("card")
        pf = QVBoxLayout(param_frame)
        pf.setContentsMargins(12, 10, 12, 10)
        pf.setSpacing(6)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("K（比例增益）："))
        self.p_K = QDoubleSpinBox()
        self.p_K.setRange(-10000, 10000)
        self.p_K.setValue(2)
        row1.addWidget(self.p_K)
        row1.addWidget(QLabel("T（时间常数）："))
        self.p_T = QDoubleSpinBox()
        self.p_T.setRange(0.001, 1000)
        self.p_T.setValue(1)
        row1.addWidget(self.p_T)
        row1.addStretch(1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("ωn（自然频率）："))
        self.p_wn = QDoubleSpinBox()
        self.p_wn.setRange(0.001, 1000)
        self.p_wn.setValue(1)
        row2.addWidget(self.p_wn)
        row2.addWidget(QLabel("ζ（阻尼比）："))
        self.p_zeta = QDoubleSpinBox()
        self.p_zeta.setRange(0.0, 10.0)
        self.p_zeta.setValue(0.707)
        self.p_zeta.setDecimals(3)
        row2.addWidget(self.p_zeta)
        row2.addStretch(1)

        row3 = QHBoxLayout()
        row3.addWidget(QLabel("PID：Kp="))
        self.p_Kp = QDoubleSpinBox()
        self.p_Kp.setRange(-10000, 10000)
        self.p_Kp.setValue(1)
        row3.addWidget(self.p_Kp)
        row3.addWidget(QLabel("Ki="))
        self.p_Ki = QDoubleSpinBox()
        self.p_Ki.setRange(-10000, 10000)
        self.p_Ki.setValue(0.5)
        row3.addWidget(self.p_Ki)
        row3.addWidget(QLabel("Kd="))
        self.p_Kd = QDoubleSpinBox()
        self.p_Kd.setRange(-10000, 10000)
        self.p_Kd.setValue(0.1)
        row3.addWidget(self.p_Kd)
        row3.addStretch(1)

        pf.addLayout(row1)
        pf.addLayout(row2)
        pf.addLayout(row3)
        lay.addWidget(param_frame)

        # 预设按钮
        btn_frame = QFrame()
        btn_frame.setObjectName("card")
        bf = QVBoxLayout(btn_frame)
        bf.setContentsMargins(12, 10, 12, 10)
        bf.setSpacing(6)
        bf.addWidget(QLabel("点击预设，自动填充参数："))

        presets = [
            ("比例环节 K", self.preset_proportional),
            ("积分环节 1/s", self.preset_integral),
            ("惯性环节 1/(Ts+1)", self.preset_inertia),
            ("二阶振荡环节", self.preset_second_order),
            ("PID 控制器", self.preset_pid),
        ]
        grid = QHBoxLayout()
        grid.setSpacing(6)
        for text, fn in presets:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            grid.addWidget(b)
        grid.addStretch(1)
        bf.addLayout(grid)
        lay.addWidget(btn_frame)

        # 当前生成的传函显示
        self.preset_result = QTextEdit()
        self.preset_result.setObjectName("codeEdit")
        self.preset_result.setReadOnly(True)
        self.preset_result.setPlaceholderText("预设结果（分子/分母系数）将显示在这里……")
        self.preset_result.setFixedHeight(120)
        lay.addWidget(self.preset_result)

        # 应用到其他标签页
        apply_frame = QFrame()
        apply_frame.setObjectName("card")
        af = QHBoxLayout(apply_frame)
        af.setContentsMargins(12, 10, 12, 10)
        af.addWidget(QLabel("应用到："))
        for text, target in [("根轨迹", "rl"), ("时域", "time"),
                             ("频域", "freq"), ("稳定性", "stab")]:
            b = QPushButton(text)
            b.setObjectName("primaryButton")
            b.clicked.connect(lambda _, t=target: self.apply_preset(t))
            af.addWidget(b)
        af.addStretch(1)
        lay.addWidget(apply_frame)
        lay.addStretch(1)
        return page

    def _show_preset(self, name, num, den):
        """显示预设结果（系数 + 标准传函公式）。"""
        self.preset_num = num
        self.preset_den = den
        self.preset_result.setPlainText(
            f"【{name}】\n"
            f"分子系数：{' '.join(str(x) for x in num)}\n"
            f"分母系数：{' '.join(str(x) for x in den)}\n"
            f"G(s) = ( {format_poly(num)} ) / ( {format_poly(den)} )")

    def preset_proportional(self):
        K = self.p_K.value()
        self._show_preset("比例环节 K", [K], [1])

    def preset_integral(self):
        self._show_preset("积分环节 1/s", [1], [1, 0])

    def preset_inertia(self):
        T = self.p_T.value()
        self._show_preset("惯性环节 1/(Ts+1)", [1], [T, 1])

    def preset_second_order(self):
        wn = self.p_wn.value()
        zeta = self.p_zeta.value()
        self._show_preset("二阶振荡环节", [wn ** 2], [1, 2 * zeta * wn, wn ** 2])

    def preset_pid(self):
        Kp = self.p_Kp.value()
        Ki = self.p_Ki.value()
        Kd = self.p_Kd.value()
        # PID：Kp + Ki/s + Kd·s = (Kd s² + Kp s + Ki) / s
        self._show_preset("PID 控制器", [Kd, Kp, Ki], [1, 0])

    def apply_preset(self, target):
        """把预设的 num/den 应用到指定标签页并切换过去。"""
        if not hasattr(self, "preset_num"):
            return
        num_txt = " ".join(str(x) for x in self.preset_num)
        den_txt = " ".join(str(x) for x in self.preset_den)
        if target == "rl":
            self.rl_num_edit.setText(num_txt)
            self.rl_den_edit.setText(den_txt)
            self.tabs.setCurrentIndex(0)
        elif target == "time":
            self.time_num_edit.setText(num_txt)
            self.time_den_edit.setText(den_txt)
            self.tabs.setCurrentIndex(1)
        elif target == "freq":
            self.freq_num_edit.setText(num_txt)
            self.freq_den_edit.setText(den_txt)
            self.tabs.setCurrentIndex(2)
        elif target == "stab":
            self.stab_num_edit.setText(num_txt)
            self.stab_den_edit.setText(den_txt)
            self.tabs.setCurrentIndex(3)
