# -*- coding: utf-8 -*-
"""
web_app.py —— 移动端 Web 版本（考研数学与自控辅助学习）

在电脑上运行本文件，手机（同一 WiFi）浏览器访问：
    http://<电脑局域网IP>:5000

功能：
  1. 高数绘图：输入函数 -> 出图 + 求极限（任意点）+ 分析报告
  2. 自控分析：输入分子/分母系数（分子可含 K / K*）-> 根轨迹图
  3. AI 助手：配置 OpenAI 兼容接口 -> 手机端对话
"""

import io
import os
import re
import base64

import numpy as np
import sympy
from sympy import oo, zoo

# ---------- Matplotlib 无界面渲染 ----------
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
from matplotlib.figure import Figure

mpl.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "sans-serif"]
mpl.rcParams["axes.unicode_minus"] = False

import control
import requests
from flask import Flask, request, jsonify, Response

app = Flask(__name__)


# =========================================================
#  表达式解析 / 数值函数
# =========================================================
def parse_expression(text):
    """把用户输入的字符串解析成 SymPy 表达式，失败返回 None。"""
    try:
        x = sympy.symbols("x")
        s = text.strip()
        if not s:
            return None
        s = s.replace("^", "**")
        s = s.replace("ln(", "log(")
        s = s.replace("sin⁻¹", "asin").replace("cos⁻¹", "acos").replace("tan⁻¹", "atan")
        # 隐式乘法：3x -> 3*x，3(x+1) -> 3*(x+1)，(x+1)(x-1) -> (x+1)*(x-1)
        s = re.sub(r"(\d)([a-zA-Z(])", r"\1*\2", s)
        s = re.sub(r"(\))([a-zA-Z(])", r"\1*\2", s)
        return sympy.sympify(s)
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


def fig_to_base64(fig):
    """把 Figure 渲染成 PNG 并返回 base64 字符串。"""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


# =========================================================
#  高数：绘图
# =========================================================
def plot_function(expr, xmin=-10.0, xmax=10.0):
    """绘制函数图像，返回 base64 PNG。"""
    x = sympy.symbols("x")
    if xmax <= xmin:
        xmin, xmax = -10.0, 10.0
    fig = Figure(figsize=(6.0, 4.2), dpi=100)
    ax = fig.add_subplot(111)

    xs = np.linspace(xmin, xmax, 2000)
    f = lambdify_func(expr)
    try:
        ys = np.asarray(f(xs), dtype=float)
    except Exception:
        ys = np.full_like(xs, np.nan, dtype=float)
    mask = np.isfinite(ys)
    ax.plot(xs[mask], ys[mask], color="#2563eb", linewidth=1.8)
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.axvline(0, color="#94a3b8", linewidth=0.8)
    ax.grid(True, color="#e2e8f0", linewidth=0.5)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title(f"f(x) = {sympy.simplify(expr)}", fontsize=11)
    ax.set_xlim(xmin, xmax)
    return fig_to_base64(fig)


# =========================================================
#  高数：根查找（仅多项式符号求解，避免卡死）
# =========================================================
def find_zeros(expr, xmin=-10.0, xmax=10.0, n=2000):
    x = sympy.symbols("x")
    roots = set()
    try:
        rat = sympy.together(sympy.cancel(expr))
        num, _den = rat.as_numer_denom()
        if num.is_polynomial(x):
            for s in sympy.solve(num, x):
                try:
                    f = float(sympy.N(s))
                    if abs(float(sympy.im(s))) < 1e-9 and xmin <= f <= xmax:
                        roots.add(round(f, 6))
                except Exception:
                    pass
    except Exception:
        pass
    try:
        f = lambdify_func(expr)
        xs = np.linspace(xmin, xmax, n)
        ys = np.asarray(f(xs), dtype=float)
        for i in range(len(xs) - 1):
            y0, y1 = ys[i], ys[i + 1]
            if not (np.isfinite(y0) and np.isfinite(y1)):
                continue
            if y0 * y1 < 0:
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
                roots.add(round(float((a + b) / 2), 6))
    except Exception:
        pass
    return sorted(roots)


def fmt_limit_value(v):
    if v is zoo:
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


def compute_limit(expr, point_text):
    """求 x→point 的极限，返回结果字符串列表。"""
    x = sympy.symbols("x")
    p = point_text.strip()
    try:
        if p in ("oo", "+oo", "inf"):
            target = oo
        elif p in ("-oo", "-inf"):
            target = -oo
        else:
            target = sympy.sympify(p)
    except Exception:
        return [f"无法识别的点：{p}"]

    out = []
    if target in (oo, -oo):
        try:
            v = sympy.limit(expr, x, target)
            out.append(f"lim(x→{target}) f(x) = {fmt_limit_value(v)}")
        except Exception as e:
            out.append(f"极限计算失败：{e}")
        return out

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
            equal = (vp == vm)
    if equal:
        out.append(f"lim(x→{target}) f(x) = {fmt_limit_value(vp)}  （极限存在）")
    else:
        out.append(f"lim(x→{target}) f(x) 不存在（左右极限不相等）")
        if vp is not None:
            out.append(f"  右极限 x→{target}⁺ = {fmt_limit_value(vp)}")
        if vm is not None:
            out.append(f"  左极限 x→{target}⁻ = {fmt_limit_value(vm)}")
    return out


def compute_report(expr, xmin=-10.0, xmax=10.0):
    """生成分析报告，返回字符串列表。"""
    x = sympy.symbols("x")
    out = []
    out.append(f"f(x) = {sympy.simplify(expr)}")
    out.append("")

    # 定义域
    try:
        from sympy.calculus.util import continuous_domain
        out.append(f"【定义域】{continuous_domain(expr, x, sympy.S.Reals)}")
    except Exception:
        out.append("【定义域】全体实数（近似）")

    # 奇偶性
    try:
        fx_neg = sympy.simplify(expr.subs(x, -x))
        if sympy.simplify(fx_neg - expr) == 0:
            out.append("【奇偶性】偶函数")
        elif sympy.simplify(fx_neg + expr) == 0:
            out.append("【奇偶性】奇函数")
        else:
            out.append("【奇偶性】非奇非偶")
    except Exception:
        out.append("【奇偶性】无法判断")

    # 单调 / 凹凸
    d1 = sympy.diff(expr, x)
    d2 = sympy.diff(expr, x, 2)
    out.append(f"【单调区间】{mono_concavity(d1, xmin, xmax, '↑', '↓')}")
    out.append(f"【凹凸区间】{mono_concavity(d2, xmin, xmax, '凹', '凸')}")

    # 极值点
    crit = find_zeros(d1, xmin, xmax)
    extrema_txt = []
    for c in crit:
        try:
            v2 = float(d2.subs(x, c))
            v1 = float(expr.subs(x, c))
            kind = "极大值" if v2 < 0 else ("极小值" if v2 > 0 else "驻点")
            extrema_txt.append(f"x≈{c:.4f} ({kind}, f={v1:.4f})")
        except Exception:
            continue
    out.append(f"【极值点】{'; '.join(extrema_txt) if extrema_txt else '无'}")

    # 拐点
    infl = find_zeros(d2, xmin, xmax)
    infl_txt = []
    for c in infl:
        try:
            v = float(expr.subs(x, c))
            infl_txt.append(f"x≈{c:.4f}, f={v:.4f}")
        except Exception:
            continue
    out.append(f"【拐点】{'; '.join(infl_txt) if infl_txt else '无'}")

    # 渐近线
    out.append(f"【渐近线】{'; '.join(asymptotes(expr)) or '无'}")
    return out


def mono_concavity(d, xmin, xmax, up_label, down_label):
    """根据导函数符号求单调/凹凸区间（近似）。"""
    x = sympy.symbols("x")
    crit = find_zeros(d, xmin, xmax)
    bounds = sorted(set([xmin] + crit + [xmax]))
    parts = []
    f = lambdify_func(d)
    for i in range(len(bounds) - 1):
        mid = (bounds[i] + bounds[i + 1]) / 2
        try:
            v = float(np.asarray(f(mid), dtype=float))
        except Exception:
            continue
        a, b = bounds[i], bounds[i + 1]
        if v > 0:
            parts.append(f"({a:.2f},{b:.2f}){up_label}")
        elif v < 0:
            parts.append(f"({a:.2f},{b:.2f}){down_label}")
    return " ".join(parts) if parts else "无法判断"


def asymptotes(expr):
    """求水平/垂直/斜渐近线，返回显示字符串列表。"""
    x = sympy.symbols("x")
    parts = []
    for target, name in [(oo, "水平"), (-oo, "水平")]:
        try:
            lp = sympy.limit(expr, x, target)
            if lp.is_finite:
                parts.append(f"{name} y={float(lp):.4f}")
        except Exception:
            pass
    try:
        num, den = sympy.together(expr).as_numer_denom()
        if den.has(x) and den.is_polynomial(x):
            for s in sympy.solve(den, x):
                try:
                    v = float(sympy.N(s))
                    if float(sympy.N(num.subs(x, s))) != 0:
                        parts.append(f"垂直 x={v:.4f}")
                except Exception:
                    continue
    except Exception:
        pass
    try:
        m = sympy.limit(expr / x, x, oo)
        if m.is_finite and m != 0:
            b = sympy.limit(expr - m * x, x, oo)
            if b.is_finite:
                sign = "+" if b >= 0 else "-"
                parts.append(f"斜 y={float(m):.4f}x {sign} {abs(float(b)):.4f}")
    except Exception:
        pass
    return parts


# =========================================================
#  自控：根轨迹
# =========================================================
def parse_coeffs(text, strip_gain=False):
    try:
        s = text.strip()
        if strip_gain and re.search(r"K\*?", s, re.IGNORECASE):
            s = re.sub(r"K\*?", "", s, flags=re.IGNORECASE)
        parts = s.split()
        return [float(p) for p in parts if p != ""]
    except Exception:
        return None


def format_poly(coeffs, var="s"):
    if not coeffs:
        return "0"
    _SUP = "⁰¹²³⁴⁵⁶⁷⁸⁹"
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
            term = f"{c_str}{var}{''.join(_SUP[int(d)] for d in str(power))}"
        terms.append((c >= 0, term))
    out = ""
    for idx, (positive, term) in enumerate(terms):
        if idx == 0:
            out += term if positive else "-" + term
        else:
            out += (" + " + term) if positive else (" - " + term)
    return out


def plot_root_locus(num_text, den_text, kmin, kmax):
    """绘制根轨迹，返回 (base64 PNG, 信息文本列表)。"""
    num = parse_coeffs(num_text, strip_gain=True)
    den = parse_coeffs(den_text)
    if num is None or den is None or not den:
        return None, ["分子/分母系数格式错误"]
    if not num:
        num = [1]
    try:
        sys = control.TransferFunction(num, den)
    except Exception as e:
        return None, [f"传函错误：{e}"]

    if kmax <= kmin:
        kmax = kmin + 1
    kvect = np.linspace(kmin, kmax, 2000)
    try:
        loci = control.root_locus_map(sys, gains=kvect)
        roots = loci.loci
    except Exception as e:
        return None, [f"根轨迹计算失败：{e}"]

    fig = Figure(figsize=(6.0, 4.8), dpi=100)
    ax = fig.add_subplot(111)
    for i in range(roots.shape[1]):
        r = roots[:, i]
        ax.plot(np.real(r), np.imag(r), color="#2563eb", linewidth=1.4)
    zeros = sys.zeros()
    poles = sys.poles()
    if len(zeros) > 0:
        ax.plot(np.real(zeros), np.imag(zeros), "o", markersize=8,
                mfc="white", mec="#10b981", mew=2, label="零点")
    if len(poles) > 0:
        ax.plot(np.real(poles), np.imag(poles), "x", markersize=9,
                color="#ef4444", mew=2, label="极点")
    ax.axhline(0, color="#94a3b8", linewidth=0.8)
    ax.axvline(0, color="#94a3b8", linewidth=0.8)
    ax.grid(True, color="#e2e8f0", linewidth=0.5)
    ax.set_xlabel("实轴")
    ax.set_ylabel("虚轴")
    ax.set_title(f"根轨迹  G(s) = K·({format_poly(num)})/({format_poly(den)})", fontsize=10)
    ax.legend(loc="best", fontsize=8)
    ax.axis("equal")

    info = []
    info.append(f"开环零点：{np.round(zeros, 4).tolist()}")
    info.append(f"开环极点：{np.round(poles, 4).tolist()}")
    info.append(f"分支数：{roots.shape[1]} 条")
    return fig_to_base64(fig), info


# =========================================================
#  路由
# =========================================================
@app.route("/")
def index():
    return HTML_PAGE


@app.route("/api/plot", methods=["POST"])
def api_plot():
    data = request.get_json(force=True)
    expr = parse_expression(data.get("expr", ""))
    if expr is None:
        return jsonify({"ok": False, "error": "表达式无法解析"})
    try:
        xmin = float(data.get("xmin", -10))
        xmax = float(data.get("xmax", 10))
    except Exception:
        xmin, xmax = -10, 10
    png = plot_function(expr, xmin, xmax)
    return jsonify({"ok": True, "png": png})


@app.route("/api/parse", methods=["POST"])
def api_parse():
    """实时预览：返回解析并化简后的表达式字符串。"""
    data = request.get_json(force=True)
    expr = parse_expression(data.get("expr", ""))
    if expr is None:
        return jsonify({"ok": False})
    try:
        simplified = str(sympy.simplify(expr))
    except Exception:
        simplified = str(expr)
    return jsonify({"ok": True, "simplified": simplified})


def qr_png_bytes(url):
    """生成指向 url 的二维码 PNG 字节流。"""
    import segno
    qr = segno.make(url, error="m")
    buf = io.BytesIO()
    qr.save(buf, kind="png", scale=8, border=2, dark="#1e293b", light="#ffffff")
    return buf.getvalue()


@app.route("/qr.png")
def qr_png():
    """返回指向对外访问地址的二维码，供手机扫描打开。"""
    return Response(qr_png_bytes(public_url()), mimetype="image/png")


@app.route("/api/url")
def api_url():
    """返回手机应访问的地址（云端为公网地址，本地为局域网地址）。"""
    return jsonify({"url": public_url()})


@app.route("/api/limit", methods=["POST"])
def api_limit():
    data = request.get_json(force=True)
    expr = parse_expression(data.get("expr", ""))
    if expr is None:
        return jsonify({"ok": False, "error": "表达式无法解析"})
    lines = compute_limit(expr, data.get("point", "0"))
    return jsonify({"ok": True, "lines": lines})


@app.route("/api/report", methods=["POST"])
def api_report():
    data = request.get_json(force=True)
    expr = parse_expression(data.get("expr", ""))
    if expr is None:
        return jsonify({"ok": False, "error": "表达式无法解析"})
    try:
        xmin = float(data.get("xmin", -10))
        xmax = float(data.get("xmax", 10))
    except Exception:
        xmin, xmax = -10, 10
    lines = compute_report(expr, xmin, xmax)
    return jsonify({"ok": True, "lines": lines})


@app.route("/api/rootlocus", methods=["POST"])
def api_rootlocus():
    data = request.get_json(force=True)
    try:
        kmin = float(data.get("kmin", 0))
        kmax = float(data.get("kmax", 100))
    except Exception:
        kmin, kmax = 0, 100
    png, info = plot_root_locus(data.get("num", "1"), data.get("den", "1 3 2 0"), kmin, kmax)
    if png is None:
        return jsonify({"ok": False, "lines": info})
    return jsonify({"ok": True, "png": png, "lines": info})


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json(force=True)
    base_url = data.get("base_url", "https://api.deepseek.com").rstrip("/")
    api_key = data.get("api_key", "")
    model = data.get("model", "deepseek-chat")
    messages = data.get("messages", [])
    if not api_key:
        return jsonify({"ok": False, "error": "请先填写 API Key"})
    if not base_url.endswith("/chat/completions"):
        url = base_url + "/chat/completions"
    else:
        url = base_url
    try:
        resp = requests.post(url, headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }, json={"model": model, "messages": messages, "stream": False}, timeout=60)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return jsonify({"ok": True, "reply": content})
    except Exception as e:
        return jsonify({"ok": False, "error": f"请求出错：{e}"})


# =========================================================
#  前端页面（移动端友好）
# =========================================================
HTML_PAGE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
<title>考研数学与自控辅助学习</title>
<style>
  :root { --blue:#2563eb; --bg:#f1f5f9; --card:#ffffff; --border:#e2e8f0; --text:#1e293b; --muted:#64748b; }
  * { box-sizing:border-box; -webkit-tap-highlight-color:transparent; }
  body { margin:0; font-family:-apple-system,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }
  header { background:var(--blue); color:#fff; padding:12px 16px; font-size:17px; font-weight:600; position:sticky; top:0; z-index:10; }
  nav { display:flex; background:var(--card); border-bottom:1px solid var(--border); }
  nav button { flex:1; padding:12px 4px; background:none; border:none; border-bottom:2px solid transparent; font-size:14px; color:var(--muted); cursor:pointer; }
  nav button.active { color:var(--blue); border-bottom-color:var(--blue); font-weight:600; }
  main { padding:12px; max-width:760px; margin:0 auto; }
  .panel { display:none; }
  .panel.active { display:block; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:12px; margin-bottom:12px; }
  label { font-size:13px; color:var(--muted); display:block; margin:8px 0 4px; }
  input[type=text], input[type=password], input[type=number] {
    width:100%; padding:10px 12px; font-size:16px; border:1px solid var(--border); border-radius:8px;
  }
  .row { display:flex; gap:8px; }
  .row > * { flex:1; }
  button.btn { width:100%; padding:12px; font-size:16px; border:none; border-radius:10px; background:var(--blue); color:#fff; cursor:pointer; margin-top:10px; font-weight:600; }
  button.btn.ghost { background:#e2e8f0; color:var(--text); }
  button.btn.small { width:auto; padding:8px 14px; font-size:14px; margin-top:0; }
  img.plot { width:100%; border-radius:8px; border:1px solid var(--border); margin-top:10px; display:block; }
  .result { background:#0f172a; color:#d1fae5; border-radius:8px; padding:10px; font-size:13px; white-space:pre-wrap; margin-top:10px; line-height:1.5; font-family:ui-monospace,Consolas,monospace; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
  .chip { padding:6px 10px; background:#eef2ff; color:var(--blue); border-radius:16px; font-size:12px; border:1px solid #c7d2fe; cursor:pointer; }
  .builder { display:grid; grid-template-columns:repeat(5,1fr); gap:6px; margin-top:8px; }
  .bkey { padding:9px 2px; font-size:14px; background:#f8fafc; border:1px solid var(--border); border-radius:8px; color:var(--text); cursor:pointer; text-align:center; }
  .bkey.op { background:#eef2ff; color:var(--blue); font-weight:600; }
  .bkey.act { background:#fee2e2; color:#dc2626; }
  .preview { font-size:13px; color:var(--muted); margin-top:6px; word-break:break-all; min-height:18px; }
  .preview.ok { color:#059669; }
  .qrbox { text-align:center; margin-top:6px; }
  .qrbox img { width:160px; height:160px; }
  .bubble { max-width:85%; padding:10px 12px; border-radius:12px; margin:8px 0; font-size:15px; line-height:1.5; word-wrap:break-word; }
  .bubble.user { background:var(--blue); color:#fff; margin-left:auto; }
  .bubble.ai { background:#e2e8f0; color:var(--text); margin-right:auto; }
  #chatBox { height:50vh; overflow-y:auto; }
  .chat-input { display:flex; gap:8px; margin-top:10px; }
  .chat-input input { flex:1; }
  .chat-input button { width:auto; padding:0 18px; margin-top:0; }
  .hint { font-size:12px; color:var(--muted); margin-top:4px; }
</style>
</head>
<body>
<header>考研数学与自控辅助学习（移动版）</header>
<nav>
  <button class="active" data-tab="calc">📈 高数</button>
  <button data-tab="ctrl">🛰️ 自控</button>
  <button data-tab="ai">🤖 AI</button>
  <button data-tab="help">📱 访问</button>
</nav>
<main>

  <!-- 高数 -->
  <div id="calc" class="panel active">
    <div class="card">
      <label>函数表达式 f(x)（点按钮拼表达式，或直接输入）</label>
      <input type="text" id="expr" value="sin(x)/x" placeholder="如 sin(x)/x、x+1/x、exp(-x^2)">
      <div class="builder" id="exprBuilder"></div>
      <div class="preview" id="exprPreview"></div>
      <div class="row" style="margin-top:8px;">
        <div><label>X 最小</label><input type="number" id="xmin" value="-10"></div>
        <div><label>X 最大</label><input type="number" id="xmax" value="10"></div>
      </div>
      <button class="btn" onclick="doPlot()">🔄 绘图</button>
      <button class="btn ghost" onclick="doReport()">📄 生成分析报告</button>
      <img id="plotImg" class="plot" style="display:none;">
    </div>
    <div class="card">
      <label>求极限：x 趋近于（数字 / oo / -oo）</label>
      <div class="chat-input">
        <input type="text" id="limitPoint" value="0">
        <button class="btn small" onclick="doLimit()">求极限</button>
      </div>
      <div class="result" id="limitResult" style="display:none;"></div>
    </div>
    <div class="card">
      <div class="result" id="reportResult" style="display:none;"></div>
    </div>
  </div>

  <!-- 自控 -->
  <div id="ctrl" class="panel">
    <div class="card">
      <label>分子系数（可含 K 或 K*，空格分隔）</label>
      <input type="text" id="num" value="K">
      <label>分母系数（按 s 降幂，空格分隔）</label>
      <input type="text" id="den" value="1 3 2 0">
      <div class="hint">例：G(s)=K·(s+2)/(s(s+1)(s+2)) → 分子填 "K 1 2"，分母填 "1 3 2 0"</div>
      <div class="row" style="margin-top:8px;">
        <div><label>K 最小</label><input type="number" id="kmin" value="0"></div>
        <div><label>K 最大</label><input type="number" id="kmax" value="100"></div>
      </div>
      <button class="btn" onclick="doRootLocus()">🛰️ 绘制根轨迹</button>
      <img id="rlImg" class="plot" style="display:none;">
      <div class="result" id="rlResult" style="display:none;"></div>
    </div>
  </div>

  <!-- AI -->
  <div id="ai" class="panel">
    <div class="card">
      <label>Base URL</label>
      <input type="text" id="baseUrl" value="https://api.deepseek.com">
      <label>API Key</label>
      <input type="password" id="apiKey" placeholder="sk-...">
      <label>模型名</label>
      <input type="text" id="model" value="deepseek-chat">
    </div>
    <div class="card">
      <div id="chatBox"></div>
      <div class="chat-input">
        <input type="text" id="chatInput" placeholder="输入问题…">
        <button class="btn" onclick="doChat()">发送</button>
      </div>
      <div class="hint">在手机和电脑同一 WiFi 下，AI 请求由电脑转发。</div>
    </div>
  </div>

  <!-- 访问帮助 / 二维码 -->
  <div id="help" class="panel">
    <div class="card">
      <label>用手机扫码打开本工具</label>
      <div class="qrbox"><img src="/qr.png" alt="访问二维码"></div>
      <div class="hint">手机与电脑连同一 WiFi，用相机/浏览器扫上方二维码即可打开。</div>
      <div class="hint" id="lanUrl"></div>
    </div>
    <div class="card">
      <label>输入函数小提示</label>
      <div class="hint">乘号用 *（如 3*x 或 3x 都行，3x 会自动识别为 3*x）</div>
      <div class="hint">幂用 ^（如 x^2），开方 sqrt(x)，绝对值 Abs(x)</div>
      <div class="hint">自然对数 log(x)（即 ln），指数 exp(x)，正弦 sin(x) 等</div>
      <div class="hint">求极限点可填数字、oo（+∞）或 -oo（-∞）</div>
    </div>
  </div>

</main>
<script>
const BASICS = [
  ["x","x"],["x²","x^2"],["x³","x^3"],["1/x","1/x"],["√x","sqrt(x)"],
  ["|x|","Abs(x)"],["eˣ","exp(x)"],["aˣ","2^x"],["ln(x)","log(x)"],
  ["sin(x)","sin(x)"],["cos(x)","cos(x)"],["tan(x)","tan(x)"],
  ["sin(x)/x","sin(x)/x"],["e^(-x²)","exp(-x^2)"],["x+1/x","x+1/x"]
];
const OPS = [["+","+"],["−","-"],["×","*"],["÷","/"],["xʸ","^"],["(","("],[")",")"]];

function buildButtons(){
  const box = document.getElementById("exprBuilder");
  box.innerHTML = "";
  BASICS.forEach(([label,val])=>{
    const b = document.createElement("button");
    b.type = "button"; b.className = "bkey"; b.textContent = label;
    b.onclick = ()=>insertAtCursor(val);
    box.appendChild(b);
  });
  OPS.forEach(([label,val])=>{
    const b = document.createElement("button");
    b.type = "button"; b.className = "bkey op"; b.textContent = label;
    b.onclick = ()=>insertAtCursor(val);
    box.appendChild(b);
  });
  const bk = document.createElement("button");
  bk.type = "button"; bk.className = "bkey act"; bk.textContent = "⌫";
  bk.onclick = ()=>{ const el=document.getElementById("expr"); const p=el.selectionStart||0; if(p>0){ el.value = el.value.slice(0,p-1)+el.value.slice(p); el.setSelectionRange(p-1,p-1);} el.focus(); onExprChanged(); };
  box.appendChild(bk);
  const cl = document.createElement("button");
  cl.type = "button"; cl.className = "bkey act"; cl.textContent = "C";
  cl.onclick = ()=>{ const el=document.getElementById("expr"); el.value=""; el.focus(); onExprChanged(); };
  box.appendChild(cl);
}

function insertAtCursor(val){
  const el = document.getElementById("expr");
  const s = el.selectionStart ?? el.value.length;
  const e = el.selectionEnd ?? el.value.length;
  el.value = el.value.slice(0,s) + val + el.value.slice(e);
  const pos = s + val.length;
  el.setSelectionRange(pos,pos);
  el.focus();
  onExprChanged();
}

let previewTimer = null, plotTimer = null;
function onExprChanged(){
  clearTimeout(previewTimer);
  const el = document.getElementById("exprPreview");
  const expr = document.getElementById("expr").value.trim();
  if(!expr){ el.textContent=""; el.className="preview"; return; }
  previewTimer = setTimeout(async ()=>{
    const res = await post("/api/parse", {expr});
    if(res.ok){ el.textContent = "解析结果：f(x) = " + res.simplified; el.className = "preview ok"; }
    else { el.textContent = "（表达式暂无法解析）"; el.className = "preview"; }
  }, 250);
  clearTimeout(plotTimer);
  plotTimer = setTimeout(doPlot, 700);
}

document.querySelectorAll("nav button").forEach(b=>{
  b.onclick = ()=>{
    document.querySelectorAll("nav button").forEach(x=>x.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(x=>x.classList.remove("active"));
    b.classList.add("active");
    document.getElementById(b.dataset.tab).classList.add("active");
  };
});

async function post(url, body){
  const r = await fetch(url, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(body)});
  return r.json();
}

buildButtons();
document.getElementById("expr").addEventListener("input", onExprChanged);
onExprChanged();
fetch("/api/url").then(r=>r.json()).then(d=>{ document.getElementById("lanUrl").textContent = "访问地址：" + d.url; }).catch(()=>{});

async function doPlot(){
  const body = {expr:document.getElementById("expr").value, xmin:document.getElementById("xmin").value, xmax:document.getElementById("xmax").value};
  const res = await post("/api/plot", body);
  const img = document.getElementById("plotImg");
  if(res.ok){ img.src = "data:image/png;base64,"+res.png; img.style.display="block"; }
  else { alert(res.error); }
}

async function doReport(){
  const body = {expr:document.getElementById("expr").value, xmin:document.getElementById("xmin").value, xmax:document.getElementById("xmax").value};
  const res = await post("/api/report", body);
  const el = document.getElementById("reportResult");
  el.style.display = res.ok ? "block" : "none";
  el.textContent = res.ok ? res.lines.join("\\n") : res.error;
}

async function doLimit(){
  const body = {expr:document.getElementById("expr").value, point:document.getElementById("limitPoint").value};
  const res = await post("/api/limit", body);
  const el = document.getElementById("limitResult");
  el.style.display = res.ok ? "block" : "none";
  el.textContent = res.ok ? res.lines.join("\\n") : res.error;
}

async function doRootLocus(){
  const body = {num:document.getElementById("num").value, den:document.getElementById("den").value, kmin:document.getElementById("kmin").value, kmax:document.getElementById("kmax").value};
  const res = await post("/api/rootlocus", body);
  const img = document.getElementById("rlImg");
  const el = document.getElementById("rlResult");
  if(res.ok){ img.src="data:image/png;base64,"+res.png; img.style.display="block"; el.style.display="block"; el.textContent = res.lines.join("\\n"); }
  else { img.style.display="none"; el.style.display="block"; el.textContent = res.lines.join("\\n"); }
}

let messages = [];
async function doChat(){
  const input = document.getElementById("chatInput");
  const text = input.value.trim();
  if(!text) return;
  input.value = "";
  const box = document.getElementById("chatBox");
  box.innerHTML += `<div class="bubble user">${escapeHtml(text)}</div>`;
  messages.push({role:"user", content:text});
  box.scrollTop = box.scrollHeight;
  const body = {
    base_url:document.getElementById("baseUrl").value,
    api_key:document.getElementById("apiKey").value,
    model:document.getElementById("model").value,
    messages:messages
  };
  const res = await post("/api/chat", body);
  const reply = res.ok ? res.reply : ("错误：" + res.error);
  box.innerHTML += `<div class="bubble ai">${escapeHtml(reply)}</div>`;
  if(res.ok) messages.push({role:"assistant", content:reply});
  box.scrollTop = box.scrollHeight;
}
function escapeHtml(s){ return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/\\n/g,"<br>"); }
</script>
</body>
</html>
"""


def get_lan_ip():
    """获取本机局域网 IP，供本地手机访问时使用。"""
    try:
        import socket
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except Exception:
            return "127.0.0.1"
        finally:
            s.close()
    except Exception:
        return "127.0.0.1"


def public_url():
    """返回对外访问地址：优先用当前请求的 Host，其次环境变量，最后局域网 IP。"""
    try:
        host = request.host
        if host:
            scheme = "https" if (request.is_secure or "pythonanywhere.com" in host or "onrender.com" in host) else "http"
            return f"{scheme}://{host}"
    except RuntimeError:
        pass
    env = os.environ.get("APP_URL") or os.environ.get("RENDER_EXTERNAL_URL")
    if env:
        return env.rstrip("/")
    return f"http://{get_lan_ip()}:5000"


if __name__ == "__main__":
    lan_ip = get_lan_ip()
    url = f"http://{lan_ip}:5000"
    print("=" * 56)
    print("  移动端 Web 版已启动")
    print("  【手机访问】确保手机与电脑连同一 WiFi，浏览器打开：")
    print(f"      {url}")
    print("  【本机访问】http://127.0.0.1:5000")
    print("  按 Ctrl+C 停止服务")
    print("=" * 56)

    # 生成二维码图片，方便手机扫码打开
    try:
        qr_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "访问二维码.png")
        with open(qr_path, "wb") as f:
            f.write(qr_png_bytes(url))
        print(f"  已生成二维码：{qr_path}")
    except Exception as e:
        print(f"  二维码生成失败：{e}")

    # 自动在本机浏览器打开页面（页面顶部/「访问」标签里有二维码）
    try:
        import threading
        import webbrowser
        threading.Timer(1.0, lambda: webbrowser.open("http://127.0.0.1:5000")).start()
    except Exception:
        pass

    app.run(host="0.0.0.0", port=5000, debug=False)
