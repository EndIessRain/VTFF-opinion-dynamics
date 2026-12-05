# -*- coding: utf-8 -*-
"""
VTFF 论文统一绘图样式
======================
参照 Nature Computational Science / Nature Human Behaviour 的绘图习惯：
  - 颜色：Okabe–Ito 六色（蓝、橙、绿、朱红、紫红、天蓝），热力图 viridis，发散 RdBu_r
  - 字体：Arial 7 pt，轴标题 8 pt，面板字母 9 pt 粗体；公式里的变量也用 Arial（不用花体）
  - 只保留左、下两条轴；网格线浅灰实线；误差棒带帽
  - 分组背景带：同色 6% 透明度

用法：
    import sys; sys.path.insert(0, "<repo>/figures/style")
    from vtff_style import *          # 导入即生效
    fig, ax = plt.subplots(figsize=SINGLE)
    panel_label(ax, "a")
    band(ax, 0.5, 5.5, PALETTE[0])   # 背景带
    save(fig, "out/fig1", sources=["results/x.csv"])   # 同时写 PDF、PNG 和数据来源清单

颜色使用规则（重要）：
  1. 一张面板里最多比较 3 个"带颜色"的系列。更多系列时拆面板，或把非重点系列画成灰色。
  2. 颜色用来区分"分组"；同一分组内的不同系列用标记形状区分
     （圆 o、方 s、三角 ^），不要只靠颜色。Okabe–Ito 本身色盲安全，但形状仍要配。
  3. 同一个变量在全文里永远是同一个颜色（见下面几个字典）。
  4. 文字永远用黑/深灰，不用数据颜色写字。
  5. 论文主图的固定对应关系：
       - VTFF 永远是红色；8 个基线模型在与 VTFF 同图时一律深灰（MODEL_COLOR）。
         依据：Nature Methods "Points of View: Salience"——让重点对象在颜色上与周围明显不同。
       - 5 个数据集各有固定颜色 + 固定标记形状（DATASET_COLOR / DATASET_MARKER），
         红色留给 VTFF，所以数据集只用蓝、橙、绿、紫红、天蓝。
       - 全局方差 = 蓝，局部方差 = 橙；共识 = 蓝，裂变 = 红；阈值线 = 红。
  6. 线宽三档：重点数据线 1.4（LW_MAIN），次要/基线 0.9（LW_SECONDARY），参考线 0.8（LW_REF）。
     面板内小字注释统一用 note()（6.5 pt 深灰）；面板字母统一用 panel_labels()（按毫米对齐）。
  7. "数据 vs 拟合"的约定：只有一组数据时用蓝色；同时画数据和拟合线时，数据点用深灰、拟合线用蓝。
  8. 热力图是唯一例外：面板内关掉网格线、保留四条边框（用 heatmap_axes(ax)）。
     顺序量用 viridis；离散的"群体数"用 discrete_cmap()；有正负/两端含义的量用 RdBu_r。
"""
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

# ---------- 颜色 ----------
# 两套主色，用环境变量 VTFF_PALETTE 切换。默认 okabe：
#   okabe  Okabe–Ito 色盲安全配色（Nature 图表指南推荐的 Color Universal Design）：
#          蓝 #0072B2、橙 #E69F00、绿 #009E73、朱红 #D55E00、紫红 #CC79A7、天蓝 #56B4E9
#   tab10  Matplotlib 默认六色，保留作对照
PALETTES = {
    "tab10": ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"],
    "okabe": ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"],
}
PALETTE_NAME = os.environ.get("VTFF_PALETTE", "okabe")   # 2026-09-18 起默认 Okabe–Ito
PALETTE = PALETTES[PALETTE_NAME]
BLUE, ORANGE, GREEN, RED, PURPLE, BROWN = PALETTE   # 第六色在 okabe 里是天蓝，变量名沿用
GRAY = "#7F7F7F"
LIGHT_GRAY = "#BFBFBF"
INK = "#000000"
INK2 = "#404040"
GRID = "#E6E6E6"
BAND_ALPHA = 0.06        # 分组背景带
FILL_ALPHA = 0.15        # 置信带 / 密度填充
LINE_ALPHA = 0.6         # 多条同类曲线叠画时的透明度（如 20 条分岔轨迹）
MARKERS = ["o", "s", "^", "D", "v"]
LW_MAIN = 1.4            # 重点数据线（VTFF、拟合线）
LW_SECONDARY = 0.9       # 次要数据线（基线模型）
LW_REF = 0.8             # 参考线（阈值、零线、均值线）
FS_NOTE = 6.5            # 面板内小字注释（种子数、参数、n）

SEQ_CMAP = "viridis"     # 热力图（顺序）
DIV_CMAP = "RdBu_r"      # 发散（有正负 / 意见 0→1）

# 固定变量 → 颜色。全文不变。
COLOR = {
    # 人格（问卷实验）
    "agreeable": BLUE, "neurotic": RED, "assertive": GREEN,
    "curious": ORANGE, "conformist": PURPLE,
    # 极化三大类
    "无极化": GREEN, "中等极化": ORANGE, "重度极化": RED,
    "low": GREEN, "mid": ORANGE, "high": RED,
    # 分裂前后 / 整体 vs 局部
    "before": BLUE, "after": ORANGE,
    "global": BLUE, "local": ORANGE,
    # 屏蔽 / 关注
    "blocked": RED, "followed": BLUE, "neither": GRAY,
    # 参考
    "overall": GRAY, "fit": BLUE, "threshold": RED,
    # 论文主图
    "vtff": RED, "baseline": INK2, "initial": LIGHT_GRAY,
    "consensus": BLUE, "fragmentation": RED,
    "no_fission": GRAY,
}

PERSONA_NAME_EN = {
    "agreeable": "Agreeable", "neurotic": "Neurotic", "assertive": "Assertive",
    "curious": "Curious", "conformist": "Conformist",
}

# ---------- 论文主图：模型与数据集 ----------
# 9 个模型的固定顺序（图、表都按这个顺序排）
MODEL_ORDER = ["VTFF", "DW", "HK", "HN", "KB", "FJ", "Baumann", "Sasahara", "Sasahara+field"]
MODEL_LABEL = {
    "VTFF": "VTFF", "DW": "DW", "HK": "HK", "HN": "HN", "KB": "KB",
    "FJ": "FJ", "Baumann": "Baumann (static)", "Sasahara": "Sasahara",
    "Sasahara+field": "Sasahara + field",
}
# VTFF 红，其余全部深灰
MODEL_COLOR = {m: (COLOR["vtff"] if m == "VTFF" else COLOR["baseline"]) for m in MODEL_ORDER}
# 只在"同一面板里必须区分多个基线"时使用：颜色不变，靠线型区分
MODEL_LINESTYLE = {
    "VTFF": "-", "DW": "-", "HK": "--", "HN": ":", "KB": "-.",
    "FJ": "-", "Baumann": "--", "Sasahara": ":", "Sasahara+field": "-.",
}

# 5 个数据集：固定顺序、名字、颜色、标记
DATASET_ORDER = ["reddit2016", "reddit2015", "covid", "bluesky2024_backbone", "synthetic_hk"]
DATASET_LABEL = {
    "reddit2016": "Reddit 2016",
    "reddit2015": "Reddit 2015",
    "covid": "COVID-19",
    "bluesky2024_backbone": "Bluesky (backbone)",
    "bluesky2024": "Bluesky (dense)",
    "synthetic_hk": "Synthetic HK",
}
DATASET_COLOR = {
    "reddit2016": BLUE,
    "reddit2015": ORANGE,
    "covid": GREEN,
    "bluesky2024_backbone": PURPLE,
    "bluesky2024": PURPLE,
    "synthetic_hk": BROWN,
}
DATASET_MARKER = {
    "reddit2016": "o",
    "reddit2015": "s",
    "covid": "^",
    "bluesky2024_backbone": "D",
    "bluesky2024": "d",
    "synthetic_hk": "v",
}

# ---------- rcParams ----------
_FONT_STACK = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": _FONT_STACK,
    "font.size": 7,
    # 公式：变量用 Arial 斜体，不用默认的衬线花体
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.default": "it",
    "axes.titlesize": 8,
    "axes.titleweight": "normal",
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "legend.handletextpad": 0.5,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.grid": True,
    "axes.grid.axis": "both",
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "grid.linestyle": "-",
    "axes.axisbelow": True,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.color": INK,
    "ytick.color": INK,
    "lines.linewidth": 1.2,
    "lines.markersize": 4,
    "lines.markeredgewidth": 0.6,
    "lines.markeredgecolor": "white",
    "errorbar.capsize": 2,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})


# ---------- 误差棒帽与误差棒同色 ----------
# matplotlib 3.10 起 errorbar 自己把帽的描边色设为 ecolor；更早的版本（如 3.9）帽的描边色
# 取 rcParams["lines.markeredgecolor"]，在本样式里是白色，帽会看不见。这里统一成 3.10 的做法。
def _caps_in_bar_color():
    from matplotlib.axes import Axes
    if tuple(int(v) for v in mpl.__version__.split(".")[:2]) >= (3, 10):
        return
    if getattr(Axes.errorbar, "_vtff_caps", False):
        return
    _errorbar = Axes.errorbar

    def errorbar(self, *args, **kwargs):
        container = _errorbar(self, *args, **kwargs)
        for cap in container.lines[1]:
            cap.set_markeredgecolor(cap.get_color())
        return container

    errorbar._vtff_caps = True
    errorbar.__doc__ = _errorbar.__doc__
    Axes.errorbar = errorbar


_caps_in_bar_color()

# ---------- 尺寸（英寸） ----------
MM = 1 / 25.4
SINGLE = (89 * MM, 62 * MM)       # 单栏
DOUBLE = (183 * MM, 80 * MM)      # 双栏，一行面板
DOUBLE_TALL = (183 * MM, 150 * MM)  # 双栏，两行面板
DOUBLE_SQUARE = (183 * MM, 160 * MM)  # 双栏，2×2 热力图
DOUBLE_ROW4 = (183 * MM, 55 * MM)   # 双栏，一行 4 个小面板（网络快照）
DOUBLE_GRID3 = (183 * MM, 170 * MM)  # 双栏，顶部一条 + 3×3 小面板（意见分布）


# ---------- 小工具 ----------
def panel_label(ax, letter, x=-0.12, y=1.06):
    """面板字母，左上角，粗体小写"""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight="bold",
            va="bottom", ha="left")


def note(ax, text, loc="upper right", color=INK2):
    """面板内的小字注释（种子数、参数值、样本量），四角之一，统一 6.5 pt 深灰"""
    pos = {"upper right": (0.97, 0.96, "right", "top"), "upper left": (0.03, 0.96, "left", "top"),
           "lower right": (0.97, 0.04, "right", "bottom"), "lower left": (0.03, 0.04, "left", "bottom")}[loc]
    ax.text(pos[0], pos[1], text, transform=ax.transAxes, ha=pos[2], va=pos[3],
            fontsize=FS_NOTE, color=color)


def panel_labels(fig, axes, letters=None, dx_mm=7.0, dy_mm=1.5):
    """把面板字母放在每个面板坐标框的左上角外侧：向左 dx_mm 毫米、向上 dy_mm 毫米。
    用毫米而不是坐标轴比例，所以不同大小的面板字母位置一致。要在布局定好之后调用。"""
    fig.canvas.draw()
    letters = letters or "abcdefghijklmnopqrstuvwxyz"
    w_in, h_in = fig.get_size_inches()
    for ax, letter in zip(axes, letters):
        bb = ax.get_position()
        x = bb.x0 - dx_mm * MM / w_in
        y = bb.y1 + dy_mm * MM / h_in
        fig.text(max(x, 0.002), y, letter, fontsize=9, fontweight="bold", va="bottom", ha="left")


def band(ax, x0, x1, color, alpha=BAND_ALPHA, axis="x"):
    """分组背景带（浅色块）"""
    if axis == "x":
        ax.axvspan(x0, x1, color=color, alpha=alpha, lw=0, zorder=0)
    else:
        ax.axhspan(x0, x1, color=color, alpha=alpha, lw=0, zorder=0)


def errorbar_I(ax, x, y, err, color, marker="o", label=None, **kw):
    """'I' 形误差棒 + 点（白描边）"""
    ax.errorbar(x, y, yerr=err, fmt="none", ecolor=color, elinewidth=0.8,
                capsize=2, capthick=0.8, zorder=3)
    ax.plot(x, y, marker, color=color, markeredgecolor="white",
            markeredgewidth=0.6, label=label, zorder=4, linestyle="none", **kw)


def heatmap_axes(ax):
    """热力图面板的例外：关网格、保留四条边框、刻度朝外"""
    ax.grid(False)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
        ax.spines[side].set_linewidth(0.6)


def discrete_cmap(n, base=SEQ_CMAP):
    """把 viridis 切成 n 档，用于"群体数"这类整数热力图。
    返回 (cmap, norm)，颜色边界落在整数的正中间。"""
    from matplotlib.colors import BoundaryNorm, ListedColormap
    base_cmap = plt.get_cmap(base)
    cmap = ListedColormap(base_cmap(np.linspace(0, 1, n)))
    norm = BoundaryNorm(np.arange(0.5, n + 1.5, 1), cmap.N)
    return cmap, norm


def threshold_line(ax, y, label=None, axis="y", color=None, label_pos=0.99):
    """阈值参考线：默认红色细虚线，标签用灰字。
    面板里红色已经被别的东西占用时（如 Fig5 的裂变曲线），传 color=INK2 改成深灰。
    label_pos 是标签沿着线的位置（0–1，坐标轴比例）。"""
    kw = dict(color=color or COLOR["threshold"], lw=LW_REF, ls="--", zorder=1)
    if axis == "y":
        ax.axhline(y, **kw)
        if label:
            ax.text(label_pos, y, label, transform=ax.get_yaxis_transform(),
                    ha="right" if label_pos > 0.5 else "left", va="bottom", fontsize=FS_NOTE, color=INK2)
    else:
        ax.axvline(y, **kw)
        if label:
            ax.text(y, label_pos, label, transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=FS_NOTE, color=INK2, rotation=90)


def sem(a):
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    return a.std(ddof=1) / np.sqrt(len(a)) if len(a) > 1 else np.nan


def ci95(a):
    return 1.96 * sem(a)


def save(fig, path_no_ext, sources=None):
    """同时导出 PNG 和 PDF。
    传入 sources（这张图用到的数据文件列表）时，再写一个 <path>.sources.json，
    以后回头查"这张图用了哪些文件"直接看它。"""
    fig.savefig(path_no_ext + ".png")
    fig.savefig(path_no_ext + ".pdf")
    if sources is not None:
        with open(path_no_ext + ".sources.json", "w", encoding="utf-8") as f:
            json.dump({"figure": os.path.basename(path_no_ext),
                       "sources": [str(s) for s in sources]},
                      f, ensure_ascii=False, indent=2)
