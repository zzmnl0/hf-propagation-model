"""Publication figures for the two-case one-way study, China-localized labels."""
import os
from pathlib import Path
import subprocess
import json
import sys

import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib import font_manager as fm
from matplotlib.ticker import MaxNLocator
from .link import OUTPUT, STUDY

REPORT = Path(__file__).resolve().parents[2]/"word"/"AH3D_10MHz_单程反射散射_V1.0"
ART = REPORT/"figures"
DATA = REPORT/"data"
QA = OUTPUT/"figure_checks"
for path in (ART, DATA, QA):
    path.mkdir(parents=True, exist_ok=True)
TOOLS = os.environ.get("AH_FIGURE_AUDIT")
if TOOLS:
    sys.path.insert(0, TOOLS)
    from audit_panel_alignment import require_matplotlib_panel_alignment

INK = "#17304A"
MUTED = "#47637B"
BLUE = "#105B98"
RED = "#C7411A"
TEAL = "#037866"
VIOLET = "#7754A5"
GOLD = "#DB8D20"
GRID = "#D4DEE6"
CASE1 = '案例 1  分层背景'
CASE2 = '案例 2  泡与局部体'
CJK = next((n for n in ('Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans CN', 'SimHei')
            if n in fm.get_font_names()), "sans-serif")
mpl.rcParams.update({
    "font.family": ["Arial", CJK, "DejaVu Sans"], "font.sans-serif": ["Arial", CJK, "DejaVu Sans"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
    "axes.labelcolor": INK, "axes.edgecolor": MUTED, "text.color": INK, "axes.titlecolor": INK,
    "axes.labelpad": 5., "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.labelsize": 10, "axes.titlesize": 11.2, "axes.unicode_minus": True,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "font.size": 10., "legend.fontsize": 9.5,
    "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "dejavusans", "lines.solid_capstyle": "round",
    "savefig.facecolor": "white", "figure.facecolor": "white", "axes.facecolor": "white",
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.axisbelow": True})


def axes_style(ax, grid='y'):
    ax.grid(which='major', axis=grid, color=GRID, lw=.55, alpha=.72)
    ax.tick_params(direction='out')


def panel(ax, letter, title, pad=11):
    return ax.set_title(f"{letter}   {title}", loc='left', pad=pad, weight='bold', color=INK)


def pair_legend(extra=()):
    return [Line2D([], [], color=BLUE, lw=2.4, label=CASE1),
            Line2D([], [], color=RED, lw=2.1, dashes=(5, 2), label=CASE2), *extra]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def export(fig, name, **alignment):
    """PNG for the report; preserve text and run optional preflight on the matching PDF."""
    fig.canvas.draw()
    if TOOLS:
        require_matplotlib_panel_alignment(fig, json_out=QA/f"{name}.alignment.json",
            overlay_svg=QA/f"{name}.alignment.svg", tolerance_pt=1.5,
            gutter_tolerance_pt=1.5, strict=True, **alignment)
    fig.savefig(ART/f"{name}.png", dpi=300)
    fig.savefig(QA/f"{name}.preview.png", dpi=140)
    pdf = QA/f"{name}.pdf"
    fig.savefig(pdf, dpi=300)
    plt.close(fig)
    if TOOLS:
        for tool, args in (
            ('audit_pdf_text.py', [str(pdf), '--json']),
            ('audit_figure_collisions.py', [str(pdf), '--json-out', str(QA/f"{name}.collision.json"),
                                            '--overlay-pdf', str(QA/f"{name}.collision.pdf")])):
            job = subprocess.run([sys.executable, str(Path(TOOLS)/tool), *args], text=True,
                                 encoding='utf-8', errors='replace', capture_output=True)
            (QA/f"{name}.{tool}.txt").write_text(job.stdout+'\n'+job.stderr, encoding='utf-8')
            print(name, tool, job.returncode, job.stdout[:85], flush=True)
    print(name, 'rendered', flush=True)
