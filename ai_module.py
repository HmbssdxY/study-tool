# -*- coding: utf-8 -*-
"""
ai_module.py —— AI 助手页面

功能：
  1. 左侧聊天区（气泡样式，支持滚动）
  2. 底部输入框 + 发送按钮（Ctrl+Enter 快捷发送）
  3. 右侧设置面板：网页版后端 + API 后端管理
  4. 支持多个 OpenAI 兼容接口的增删改查
  5. 提取回复中的函数表达式并绘图
  6. 快捷问题按钮、清空对话
"""

import re
import json
import requests

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QFrame, QLabel, QLineEdit, QPushButton,
    QTextEdit, QScrollArea, QListWidget, QListWidgetItem, QComboBox, QDialog,
    QDialogButtonBox, QFormLayout, QMessageBox, QSizePolicy
)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl


# 网页版后端预设
WEB_BACKENDS = [
    ("DeepSeek 网页版", "https://chat.deepseek.com"),
    ("Kimi 网页版", "https://kimi.moonshot.cn"),
]

# API 后端预设模板
API_PRESETS = [
    {"name": "DeepSeek API", "base_url": "https://api.deepseek.com",
     "api_key": "", "model": "deepseek-chat"},
    {"name": "Kimi K3 API", "base_url": "https://api.moonshot.cn/v1",
     "api_key": "", "model": "kimi-k3"},
]


class ChatBubble(QFrame):
    """聊天气泡：用户靠右蓝色，AI 靠左浅灰。"""

    def __init__(self, text, is_user, parent=None):
        super().__init__(parent)
        self.is_user = is_user

        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        label.setStyleSheet(
            "color: #ffffff;" if is_user else "color: #1e293b;"
        )

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        if is_user:
            lay.addStretch(1)
            lay.addWidget(label)
            self.setStyleSheet(
                "QFrame { background: #2563eb; border-radius: 12px; }")
        else:
            lay.addWidget(label)
            lay.addStretch(1)
            self.setStyleSheet(
                "QFrame { background: #e2e8f0; border-radius: 12px; }")
        self.setMaximumWidth(520)


class ApiBackendDialog(QDialog):
    """添加 / 编辑 API 后端的对话框。"""

    def __init__(self, data=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("API 后端配置")
        self.setMinimumWidth(420)

        form = QFormLayout(self)
        self.name_edit = QLineEdit()
        self.base_edit = QLineEdit()
        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.Password)
        self.key_edit.setObjectName("codeEdit")
        self.model_edit = QLineEdit()

        if data:
            self.name_edit.setText(data.get("name", ""))
            self.base_edit.setText(data.get("base_url", ""))
            self.key_edit.setText(data.get("api_key", ""))
            self.model_edit.setText(data.get("model", ""))

        form.addRow("名称：", self.name_edit)
        form.addRow("Base URL：", self.base_edit)
        form.addRow("API Key：", self.key_edit)
        form.addRow("模型名：", self.model_edit)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def data(self):
        """返回表单数据字典。"""
        return {
            "name": self.name_edit.text().strip(),
            "base_url": self.base_edit.text().strip(),
            "api_key": self.key_edit.text().strip(),
            "model": self.model_edit.text().strip(),
        }


class AiPage(QWidget):
    """AI 助手页面主体。"""

    # 提取到表达式后发出的信号（字符串）
    expression_extracted = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.api_backends = []       # API 后端列表
        self.messages = []           # 对话历史（openai 格式）
        self._build_ui()
        self._load_default_backends()

    # ---------------- 界面 ----------------
    def _build_ui(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        # 左侧聊天区
        chat_panel = QFrame()
        chat_panel.setObjectName("card")
        chat_lay = QVBoxLayout(chat_panel)
        chat_lay.setContentsMargins(10, 10, 10, 10)
        chat_lay.setSpacing(8)

        self.chat_container = QWidget()
        self.chat_layout = QVBoxLayout(self.chat_container)
        self.chat_layout.setContentsMargins(0, 0, 0, 0)
        self.chat_layout.setSpacing(8)
        self.chat_layout.addStretch(1)

        self.chat_scroll = QScrollArea()
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setWidget(self.chat_container)

        # 输入框 + 发送按钮
        input_row = QHBoxLayout()
        self.input_box = InputTextEdit()
        self.input_box.setFixedHeight(70)
        self.input_box.setPlaceholderText("输入你的问题……（Ctrl+Enter 发送）")
        self.input_box.submit.connect(self.send_message)

        self.send_btn = QPushButton("发送")
        self.send_btn.setObjectName("primaryButton")
        self.send_btn.setFixedHeight(70)
        self.send_btn.clicked.connect(self.send_message)

        input_row.addWidget(self.input_box, 1)
        input_row.addWidget(self.send_btn)

        chat_lay.addWidget(self.chat_scroll, 1)
        chat_lay.addLayout(input_row)
        root.addWidget(chat_panel, 3)

        # 右侧设置面板
        root.addWidget(self._build_settings_panel(), 1)

    def _build_settings_panel(self):
        panel = QFrame()
        panel.setObjectName("card")
        lay = QVBoxLayout(panel)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        title = QLabel("⚙️ 后端管理")
        title.setStyleSheet("font-weight:bold; font-size:15px;")
        lay.addWidget(title)

        # 当前后端选择
        lay.addWidget(QLabel("当前后端："))
        self.backend_combo = QComboBox()
        lay.addWidget(self.backend_combo)

        # 网页版后端
        lay.addWidget(QLabel("🌐 网页版后端（点击在浏览器打开）："))
        for name, url in WEB_BACKENDS:
            b = QPushButton(f"打开 {name}")
            b.setObjectName("templateButton")
            b.clicked.connect(lambda _, u=url: QDesktopServices.openUrl(QUrl(u)))
            lay.addWidget(b)

        lay.addSpacing(6)

        # API 后端
        lay.addWidget(QLabel("🔌 API 后端（OpenAI 兼容接口）："))
        self.api_list = QListWidget()
        self.api_list.setFixedHeight(150)
        self.api_list.currentRowChanged.connect(self._on_api_selected)
        lay.addWidget(self.api_list)

        api_btn_row = QHBoxLayout()
        for text, fn in [("添加", self.add_api),
                         ("编辑", self.edit_api),
                         ("删除", self.delete_api)]:
            b = QPushButton(text)
            b.setObjectName("templateButton")
            b.clicked.connect(fn)
            api_btn_row.addWidget(b)
        lay.addLayout(api_btn_row)

        lay.addSpacing(6)

        # 快捷问题
        lay.addWidget(QLabel("💡 快捷问题："))
        quick_questions = [
            "解释函数 f(x)=sin(x)/x 的性质",
            "求极限 lim(x→0) sin(x)/x",
            "分析系统 G(s)=1/(s(s+1)) 的根轨迹",
            "求 f(x)=e^(-x^2) 的极值和拐点",
            "判断系统 G(s)=1/(s^2+2s+2) 的稳定性",
        ]
        for q in quick_questions:
            b = QPushButton(q)
            b.setObjectName("templateButton")
            b.clicked.connect(lambda _, text=q: self.input_box.setPlainText(text))
            lay.addWidget(b)

        lay.addSpacing(6)

        # 清空对话
        self.clear_btn = QPushButton("🗑️ 清空对话")
        self.clear_btn.setObjectName("deleteButton")
        self.clear_btn.clicked.connect(self.clear_chat)
        lay.addWidget(self.clear_btn)

        lay.addStretch(1)
        return panel

    # ---------------- 后端管理 ----------------
    def _load_default_backends(self):
        """加载默认后端到下拉框和列表。"""
        self.backend_combo.clear()
        for name, _ in WEB_BACKENDS:
            self.backend_combo.addItem(name)
        self.api_backends = [dict(p) for p in API_PRESETS]
        self._refresh_api_list()
        self._refresh_backend_combo()

    def _refresh_api_list(self):
        """刷新 API 列表控件。"""
        self.api_list.clear()
        for b in self.api_backends:
            item = QListWidgetItem(b["name"])
            item.setData(Qt.UserRole, b)
            self.api_list.addItem(item)

    def _refresh_backend_combo(self):
        """刷新「当前后端」下拉框（网页版 + API）。"""
        current = self.backend_combo.currentText()
        self.backend_combo.blockSignals(True)
        self.backend_combo.clear()
        for name, _ in WEB_BACKENDS:
            self.backend_combo.addItem(f"[网页] {name}")
        for b in self.api_backends:
            self.backend_combo.addItem(f"[API] {b['name']}")
        self.backend_combo.blockSignals(False)
        if current:
            idx = self.backend_combo.findText(current)
            if idx >= 0:
                self.backend_combo.setCurrentIndex(idx)

    def _on_api_selected(self, row):
        """在列表选中 API 时，同步到下拉框。"""
        if row < 0 or row >= len(self.api_backends):
            return
        name = self.api_backends[row]["name"]
        idx = self.backend_combo.findText(f"[API] {name}")
        if idx >= 0:
            self.backend_combo.setCurrentIndex(idx)

    def add_api(self):
        dlg = ApiBackendDialog(parent=self)
        if dlg.exec():
            data = dlg.data()
            if not data["name"] or not data["base_url"]:
                QMessageBox.warning(self, "提示", "名称和 Base URL 不能为空。")
                return
            self.api_backends.append(data)
            self._refresh_api_list()
            self._refresh_backend_combo()

    def edit_api(self):
        row = self.api_list.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先选择一个 API 后端。")
            return
        dlg = ApiBackendDialog(self.api_backends[row], parent=self)
        if dlg.exec():
            data = dlg.data()
            if not data["name"] or not data["base_url"]:
                QMessageBox.warning(self, "提示", "名称和 Base URL 不能为空。")
                return
            self.api_backends[row] = data
            self._refresh_api_list()
            self._refresh_backend_combo()

    def delete_api(self):
        row = self.api_list.currentRow()
        if row < 0:
            QMessageBox.information(self, "提示", "请先选择一个 API 后端。")
            return
        del self.api_backends[row]
        self._refresh_api_list()
        self._refresh_backend_combo()

    # ---------------- 对话 ----------------
    def add_bubble(self, text, is_user):
        """在聊天区添加一条气泡消息，并滚动到底部。"""
        bubble = ChatBubble(text, is_user)
        self.chat_layout.insertWidget(self.chat_layout.count() - 1, bubble)
        # AI 回复额外附带「提取表达式并绘图」按钮
        if not is_user:
            extract_btn = QPushButton("📐 提取表达式并绘图")
            extract_btn.setObjectName("templateButton")
            extract_btn.setFixedWidth(180)
            extract_btn.clicked.connect(lambda: self.extract_and_plot(text))
            wrap = QWidget()
            wl = QHBoxLayout(wrap)
            wl.setContentsMargins(12, 0, 0, 0)
            wl.addWidget(extract_btn)
            wl.addStretch(1)
            self.chat_layout.insertWidget(self.chat_layout.count() - 1, wrap)
        # 滚动到底部
        self.chat_scroll.verticalScrollBar().setValue(
            self.chat_scroll.verticalScrollBar().maximum())

    def clear_chat(self):
        """清空对话。"""
        self.messages = []
        while self.chat_layout.count() > 1:
            item = self.chat_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def send_message(self):
        """发送消息。"""
        text = self.input_box.toPlainText().strip()
        if not text:
            return
        self.input_box.clear()
        self.add_bubble(text, True)
        self.messages.append({"role": "user", "content": text})

        current = self.backend_combo.currentText()
        # 判断是网页版还是 API 后端
        if current.startswith("[网页]"):
            self.add_bubble(
                "当前选择的是网页版后端，请点击右侧「打开 XX 网页版」按钮，在浏览器中提问。",
                False)
            return

        # API 后端
        backend = self._current_api_backend()
        if backend is None:
            self.add_bubble("未选择有效的 API 后端，请在右侧添加并选择 API 后端。", False)
            return

        # 异步方式简单处理：直接用 requests 同步请求
        self.send_btn.setEnabled(False)
        self.send_btn.setText("请求中…")
        try:
            reply = self._call_api(backend)
            self.add_bubble(reply, False)
            self.messages.append({"role": "assistant", "content": reply})
        except Exception as e:
            self.add_bubble(f"请求出错：{e}", False)
        finally:
            self.send_btn.setEnabled(True)
            self.send_btn.setText("发送")

    def _current_api_backend(self):
        """根据下拉框当前选择返回 API 后端字典。"""
        current = self.backend_combo.currentText()
        if not current.startswith("[API]"):
            return None
        name = current[len("[API] "):]
        for b in self.api_backends:
            if b["name"] == name:
                return b
        return None

    def _call_api(self, backend):
        """调用 OpenAI 兼容接口，返回回复文本。"""
        base = backend["base_url"].rstrip("/")
        if not base.endswith("/chat/completions"):
            url = base + "/chat/completions"
        else:
            url = base

        headers = {
            "Authorization": f"Bearer {backend['api_key']}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": backend["model"],
            "messages": self.messages,
            "stream": False,
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # ---------------- 表达式提取 ----------------
    def extract_and_plot(self, text):
        """从回复文本中提取函数表达式并发出信号。"""
        expr = extract_expression(text)
        if expr is None:
            QMessageBox.information(self, "提示", "未能从回复中提取到函数表达式。")
            return
        self.expression_extracted.emit(expr)
        self.add_bubble(f"✅ 已提取表达式：{expr}，并切换到高数页面绘图。", False)


class InputTextEdit(QTextEdit):
    """自定义输入框：Ctrl+Enter 发送，普通 Enter 换行。"""

    submit = Signal()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Return or event.key() == Qt.Key_Enter:
            if event.modifiers() & Qt.ControlModifier:
                self.submit.emit()
                return
        super().keyPressEvent(event)


def extract_expression(text):
    """从回复文本中提取函数表达式，返回字符串或 None。"""
    # 1. 优先提取代码块中的表达式
    code_patterns = [
        r"```(?:python|py|math|latex|text)?\s*\n(.*?)```",
        r"`([^`]+)`",
    ]
    for pat in code_patterns:
        for m in re.findall(pat, text, re.DOTALL):
            candidate = m.strip()
            if _looks_like_function(candidate):
                return candidate

    # 2. 匹配 f(x)=... 或 y=... 形式
    patterns = [
        r"(?:f\s*\(\s*x\s*\)|y)\s*=\s*([^\n;]+)",
    ]
    for pat in patterns:
        for m in re.findall(pat, text):
            candidate = m.strip().rstrip("。，,;")
            candidate = _clean_expression(candidate)
            if _looks_like_function(candidate):
                return candidate

    # 3. 匹配纯数学表达式行
    for line in text.splitlines():
        line = line.strip()
        candidate = _clean_expression(line)
        if _looks_like_function(candidate):
            return candidate
    return None


def _clean_expression(s):
    """清理表达式中的常见符号，并截断中文说明文字。"""
    # 截断到第一个中文标点或中文字符
    s = re.split(r"[，。；：！？、一-鿿]", s)[0]
    s = s.replace("^", "**")
    s = s.replace("ln", "log")
    s = s.replace("sin⁻¹", "asin").replace("cos⁻¹", "acos").replace("tan⁻¹", "atan")
    # 隐式乘法：3x -> 3*x，(x+1)(x-1) -> (x+1)*(x-1)
    s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"(\))([a-zA-Z(])", r"\1*\2", s)
    # 去掉开头的等号、冒号
    s = re.sub(r"^[=:]\s*", "", s)
    return s.strip()


def _looks_like_function(s):
    """判断字符串是否像一个含 x 的函数表达式。"""
    if not s or len(s) > 200:
        return False
    if "x" not in s:
        return False
    # 必须包含数学运算符或函数名
    if not re.search(r"[+\-*/()]|sin|cos|tan|log|exp|sqrt|Abs|asin|acos|atan|sinh|cosh|tanh", s):
        return False
    # 排除纯文字
    if re.search(r"[一-鿿]", s):
        return False
    # 尝试用 sympy 验证合法性
    try:
        import sympy
        sympy.sympify(s)
        return True
    except Exception:
        return False
