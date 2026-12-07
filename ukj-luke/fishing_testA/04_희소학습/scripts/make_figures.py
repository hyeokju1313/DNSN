#!/usr/bin/env python3
"""04 결과 차트 -> figures/*.png (reports/results.json, data/predictions.parquet)
실행: DNSN .venv python
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
REP, DATA, FIG = (os.path.join(ROOT, d) for d in ("reports", "data", "figures"))
os.makedirs(FIG, exist_ok=True)

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
C_NEW, C_OLD, C_CHECK = "#2a78d6", "#b4b2ab", "#1baf7a"
MAJ = 0.4951
plt.rcParams.update({
    "font.family": "AppleGothic", "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False})


def clean(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def fig_main(rows):
    rows = [r for r in rows if not r["model"].startswith("R")]
    names = [r["model"] for r in rows][::-1]
    keys = [("희소모의_정확도", "희소 모의 정확도 (실제 Test A처럼 기록을 줄인 시험 선박)"),
            ("전체기록_모의채점", "모의채점 (전체 기록, Test A 기록 수 분포로 가중)")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (k, lab) in zip(axes, keys):
        vals = [r[k] for r in rows][::-1]
        cols = [C_CHECK if "점검" in n else (C_OLD if n.startswith("A.") else C_NEW) for n in names]
        y = np.arange(len(names))
        ax.barh(y, vals, height=0.66, color=cols, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + 0.002, yi, f"{v:.3f}", va="center", fontsize=9, bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
        ax.axvline(MAJ if k == "희소모의_정확도" else 0.5254, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=0.5)
        ax.set_yticks(y, names)
        ax.set_xlim(0.45, 0.61)
        ax.set_xlabel(lab, fontsize=9)
        clean(ax)
    axes[0].set_title("Test A: 보완 단계별 성능 (선박 단위 5-fold, 7,372척)", loc="left")
    hs = [Patch(color=C_OLD, label="03 기준선"), Patch(color=C_NEW, label="보완 모델"), Patch(color=C_CHECK, label="점검 실험"),
          Line2D([], [], color=INK2, linestyle=(0, (4, 3)), label="전부 연안복합 (왼쪽 0.495, 오른쪽 0.525)")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.03), ncol=4, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "x축은 0.45에서 시작함. 출처: reports/results.json", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "01_보완단계별_성능.png"), dpi=150)
    plt.close(fig)


def fig_bins(pred, pick):
    bins = [0, 1, 2, 5, 10, 20, 40, 80, 160, 320, 640, 10 ** 9]
    labels = ["1", "2", "3~5", "6~10", "11~20", "21~40", "41~80", "81~160", "161~320", "321~640", "641+"]
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    styles = [(C_OLD, "-", "o"), (INK2, (0, (5, 3)), "s"), (C_NEW, "-", "o")]
    hs = []
    for (name, short), (c, ls, mk) in zip(pick, styles):
        d = pred[pred.model == name]
        acc = (d.pred == d.y).groupby(pd.cut(d.n_rows, bins, labels=labels), observed=False).mean().reindex(labels)
        ax.plot(range(len(labels)), acc.values, color=c, linestyle=ls, marker=mk, linewidth=2, markersize=6,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        hs.append(Line2D([], [], color=c, linestyle=ls, marker=mk, lw=2, label=short))
    ax.axhline(MAJ, color=INK2, linestyle=(0, (4, 3)), linewidth=1)
    hs.append(Line2D([], [], color=INK2, linestyle=(0, (4, 3)), lw=1, label="전부 연안복합 0.495"))
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_xlabel("시험 표본의 시간대 기록 수")
    ax.set_ylabel("정확도 (희소 모의)")
    ax.set_title("기록 수 구간별 정확도: 기록이 적은 구간에서 개선", loc="left")
    clean(ax, "y")
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=len(hs), frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "출처: data/predictions.parquet", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(FIG, "02_기록수구간별.png"), dpi=150)
    plt.close(fig)


def fig_region(rows):
    r = {x["model"]: x for x in rows}
    pairs = [("C. 희소 증강", "C. B + 희소 증강", "R1. 미학습 지역 폴드: C"),
             ("G. 규제 선택 + 증강 2배", "G. F + 희소 증강 2배", "R2. 미학습 지역 폴드: G"),
             ("G, 위치 거칠게", None, "R3. 미학습 지역 폴드: G, 위치 거칠게")]
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    y = np.arange(len(pairs))[::-1]
    for yi, (lab, a, b) in zip(y, pairs):
        vb = r[b]["희소모의_정확도"]
        if a:
            va = r[a]["희소모의_정확도"]
            ax.plot([vb, va], [yi, yi], color=GRID, linewidth=3, zorder=1)
            ax.scatter([va], [yi], s=70, color=C_NEW, edgecolor=SURFACE, linewidth=2, zorder=3)
            ax.text(va + 0.003, yi, f"{va:.3f}", va="center", fontsize=9)
        ax.scatter([vb], [yi], s=70, color=C_OLD, edgecolor=SURFACE, linewidth=2, zorder=3)
        ax.text(vb - 0.004, yi, f"{vb:.3f}", va="center", ha="right", fontsize=9, zorder=4, bbox=dict(boxstyle="square,pad=0.2", fc=SURFACE, ec="none"))
    ax.axvline(MAJ, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2, zorder=0.5)
    ax.set_yticks(y, [p[0] for p in pairs])
    ax.set_xlim(0.44, 0.6)
    ax.set_ylim(-0.6, 2.6)
    ax.set_xlabel("희소 모의 정확도")
    ax.set_title("학습에 없던 지역(모항 1도 격자)으로 시험하면", loc="left")
    clean(ax)
    hs = [Line2D([], [], marker="o", color="none", markerfacecolor=C_NEW, markersize=9, label="일반 폴드 (선박 단위)"),
          Line2D([], [], marker="o", color="none", markerfacecolor=C_OLD, markersize=9, label="미학습 지역 폴드"),
          Line2D([], [], color=INK2, linestyle=(0, (4, 3)), label="전부 연안복합 0.495")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.02), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "출처: reports/results.json", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(os.path.join(FIG, "03_미학습지역.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    res = json.load(open(os.path.join(REP, "results.json"), encoding="utf-8"))
    rows = res["결과"]
    pred = pd.read_parquet(os.path.join(DATA, "predictions.parquet"))
    fig_main(rows)
    fig_bins(pred, [("A. 03 기준선 (균형 가중치)", "A. 03 기준선"), ("C. B + 희소 증강", "C. 희소 증강"),
                    ("G. F + 희소 증강 2배", "G. 규제 선택 + 증강 2배")])
    fig_region(rows)
    print("ok")
