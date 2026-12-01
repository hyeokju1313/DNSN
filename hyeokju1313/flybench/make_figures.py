"""발표·공유용 그림 → reports/figures/*.png

입력은 comp_report.py, error_analysis.py, calibrate.py, opt_report.py가 만든 CSV다. 다시 그리려면 네 스크립트를 먼저 돌린다.
색은 모델에 고정한다: ② GRU 파랑, ③ 커넥톰 주황, ④ 재배선 청록, ①·①ᵇ(기준) 회색.

실행: ../../.venv/bin/python make_figures.py
"""
from __future__ import annotations

import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fblib import HERE  # noqa: E402

sys.path.insert(0, str(HERE.parent))
from flycns.plotstyle import GRID, INK, INK2, SERIES, SURFACE  # noqa: E402

REP = HERE / "reports"
OUT = REP / "figures"
SIZES = ["k1500", "k10000", "full"]
SIZE_LABEL = {"k1500": "k1500\n(뉴런 1,500)", "k10000": "k10000\n(뉴런 10,000)", "full": "full\n(뉴런 165,122)"}
M = {"②": ("② GRU(예산 맞춤)", "② 같은 크기 GRU", SERIES[0]),
     "③": ("③ 커넥톰(학습)", "③ 커넥톰", SERIES[1]),
     "④": ("④ 재배선(학습)", "④ 재배선", SERIES[2])}
REF = "#8a8984"

plt.rcParams.update({
    "font.family": "Pretendard", "axes.unicode_minus": False, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
    "grid.linewidth": 0.8, "font.size": 10, "axes.titlesize": 11, "axes.titlelocation": "left", "legend.frameon": False,
})


def pct(s):
    return float(str(s).rstrip("%"))


def line(ax, xs, ys, key, label_end=True, fmt="{:.0f}%"):
    name, short, c = M[key]
    ax.plot(xs, ys, color=c, lw=2, marker="o", ms=8, mec=SURFACE, mew=2, label=short, zorder=3)
    if label_end:
        ax.annotate(fmt.format(ys[-1]), (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)


def end_labels(ax, x, items, gap, fmt="{:.0f}%"):
    """끝점 라벨을 겹치지 않게 위아래로 벌린다. items: 끝점 y 값 목록(데이터 단위), gap: 최소 간격."""
    order = sorted(range(len(items)), key=lambda i: items[i])
    pos = [items[i] for i in order]
    for _ in range(10):
        for j in range(1, len(pos)):
            if pos[j] - pos[j - 1] < gap:
                mid = (pos[j] + pos[j - 1]) / 2
                pos[j - 1], pos[j] = mid - gap / 2, mid + gap / 2
    for i, p in zip(order, pos):
        ax.annotate(fmt.format(items[i]), (x, p), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK2)


def header(fig, title, sub):
    fig.text(0.02, 0.975, title, fontsize=14, color=INK, weight="bold", va="top")
    fig.text(0.02, 0.925, sub, fontsize=9.5, color=INK2, va="top")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print("저장:", OUT / name)


def fig_recovery():
    panels = [("녹조 백테스트 2019~2025 (lRMSE)", "comp_algae_backtest.csv", "회수율"),
              ("녹조 대회 2026 평가 (lRMSE)", "comp_algae_2026.csv", "회수율"),
              ("어선 모의채점 (주 지표)", "comp_vessel.csv", "회수율"),
              ("어선 micro-F1 (리더보드 지표)", "comp_vessel.csv", "회수율(micro-F1)")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey=True)
    xs = np.arange(3)
    for ax, (title, f, col) in zip(axes.flat, panels):
        df = pd.read_csv(REP / f)
        ends = []
        for key in ("②", "③", "④"):
            ys = [pct(df[(df["모델"] == M[key][0]) & (df["크기"] == sz)][col].iloc[0]) for sz in SIZES]
            line(ax, xs, ys, key, label_end=False)
            ends.append(ys[-1])
        end_labels(ax, xs[-1], ends, gap=5)
        tb = df[df["모델"].str.startswith("①ᵇ")]
        tb_v = {r["크기"]: pct(r[col]) for _, r in tb.iterrows()}
        ref = [tb_v.get(sz, tb_v["free"]) for sz in SIZES]
        ax.plot(xs, ref, color=REF, lw=1.5, ls="--", zorder=2, label="①ᵇ 대회 모델 구조(같은 예산)")
        ax.axhline(100, color=INK2, lw=0.8)
        ax.annotate("① 대회 제출 모델 = 100%", (xs[0], 100), xytext=(0, -13), textcoords="offset points", fontsize=8.5, color=INK2)
        ax.set_title(title, color=INK)
        ax.set_xticks(xs, [SIZE_LABEL[s] for s in SIZES], fontsize=8.5)
        ax.set_xlim(-0.3, 2.45)
        ax.set_ylim(0, 105)
        ax.set_ylabel("회수율 (%)")
    axes[0, 0].legend(loc="lower left", fontsize=9, handlelength=3)
    header(fig, "커넥톰(③)은 같은 크기 GRU(②)보다 낮거나 같고, 배선을 섞은 망(④)과 비슷하다",
           "회수율: 단순 기준선 0%, 대회 제출 모델 100%. 시드 3개 평균. 어선 full의 ③④는 시드 2개(0·1).")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "fig1_recovery_by_size.png")


def fig_underfit():
    d = pd.read_csv(REP / "error_analysis_diag.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    xs = np.arange(3)
    for ax, (task, title, unit) in zip(axes, (("vessel", "어선: 최적 epoch의 학습 손실", "교차 엔트로피"),
                                              ("algae", "녹조: 최적 epoch의 학습 손실", "log 농도 제곱 오차"))):
        for key, nm in (("②", "② GRU"), ("③", "③ 커넥톰"), ("④", "④ 재배선")):
            ys = [d[(d["과제"] == task) & (d["크기"] == sz) & (d["모델"] == nm)]["학습 손실"].iloc[0] for sz in SIZES]
            line(ax, xs, ys, key, fmt="{:.3f}")
        ax.set_title(title, color=INK)
        ax.set_xticks(xs, [SIZE_LABEL[s] for s in SIZES], fontsize=8.5)
        ax.set_xlim(-0.3, 2.5)
        ax.set_ylabel(f"학습 손실 ({unit}, 낮을수록 잘 맞춤)")
    axes[0].legend(loc="upper left", fontsize=9)
    header(fig, "커넥톰은 학습 데이터부터 GRU보다 덜 맞춘다: 과적합보다 덜 학습된 쪽이다",
           "검증 손실로 고른 run의 최적 epoch 기준 평균. 녹조 k1500만 커넥톰과 GRU의 차이가 작다. 큰 회로에서는 재배선도 같아 배선보다 구조의 문제다. 어선 full ③④는 시드 2개.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig2_underfit_train_loss.png")


def grouped(ax, cats, series, width=0.2):
    n = len(series)
    xs = np.arange(len(cats))
    for i, (label, vals, color) in enumerate(series):
        ax.bar(xs + (i - (n - 1) / 2) * width, vals, width=width - 0.02, color=color, label=label, zorder=3)
    ax.set_xticks(xs, cats)
    return xs


def fig_class_recall():
    d = pd.read_csv(REP / "error_analysis_vessel_class.csv").set_index("모델")
    classes = ["연안복합", "자망", "통발", "채낚기연승낚시"]
    rows = [("① 대회 제출 모델", "① 제출 모델", REF), ("② GRU k10000", "② 같은 크기 GRU", SERIES[0]),
            ("③ 커넥톰 k10000", "③ 커넥톰", SERIES[1]), ("④ 재배선 k10000", "④ 재배선", SERIES[2])]
    rows = [(r[0].replace("① 대회 제출 모델", "① 제출 모델"), r[1], r[2]) for r in rows]
    series = [(lab, [100 * d.loc[k, f"재현율 {c}"] for c in classes], col) for k, lab, col in rows]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = grouped(ax, [f"{c}\n(정답 {n})" for c, n in zip(classes, ["49.5%", "34.2%", "14.2%", "2.1%"])], series)
    for i, v in enumerate(series[2][1]):
        ax.annotate(f"{v:.0f}%" if v >= 1 else f"{v:.1f}%", (xs[i] + 0.1, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.set_ylabel("재현율 (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="upper right", fontsize=9, ncols=2)
    header(fig, "어선: 신경망은 다수 업종으로 쏠리고, 커넥톰이 소수 업종을 가장 못 맞춘다",
           "업종별 재현율(그 업종 선박 중 맞힌 비율), 선박 단위 개발 검증 7,372척, k10000 시드 3개 평균. 숫자는 ③ 커넥톰.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig3_vessel_class_recall.png")


def fig_algae_bias():
    d = pd.read_csv(REP / "error_analysis_algae_conc.csv")
    rows = [("① 제출 모델", "① 제출 모델", REF), ("② GRU full", "② 같은 크기 GRU", SERIES[0]),
            ("③ 커넥톰 full", "③ 커넥톰", SERIES[1]), ("④ 재배선 full", "④ 재배선", SERIES[2])]
    series = [(lab, list(d[f"{k} 치우침"]), col) for k, lab, col in rows]
    cats = [f"{c}\n({n}건)" for c, n in zip(d["실제 농도(세포/mL)"], d["건수"])]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    xs = grouped(ax, cats, series)
    for i, v in enumerate(series[2][1]):
        ax.annotate(f"{v:+.2f}", (xs[i] + 0.1, v), xytext=(0, -11 if v < 0 else 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK2)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(-1.35, 0.42)
    ax.set_ylabel("치우침 (예측 − 정답, log10 세포수)")
    ax.set_xlabel("실제 농도 (세포/mL)")
    ax.legend(loc="lower left", fontsize=9, ncols=2)
    header(fig, "녹조: 모든 모델이 고농도를 낮게 예측하고, 전체 커넥톰이 가장 심하다",
           "백테스트 2019~2025 968건, full 크기 시드 3개 평균. 음수면 실제보다 낮게 예측. 숫자는 ③ 커넥톰.")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig4_algae_bias_by_concentration.png")


def fig_calibration():
    d = pd.read_csv(REP / "calibration.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (c0, c1, title) in zip(axes, (("_mf0", "_mf1", "macro-F1 (업종 평균)"), ("_acc0", "_acc1", "micro-F1 (대회 지표)"))):
        for key in ("②", "③", "④"):
            r = d[(d["모델"] == M[key][0]) & (d["크기"] == "k10000")].iloc[0]
            line(ax, [0, 1], [r[c0], r[c1]], key, fmt="{:.3f}")
        ax.set_xticks([0, 1], ["보정 전", "보정 후"])
        ax.set_xlim(-0.25, 1.35)
        ax.set_title(title, color=INK)
    axes[0].legend(loc="upper left", fontsize=9)
    header(fig, "업종 사전확률 보정: 소수 업종은 더 맞히지만 대회 지표와 커넥톰의 격차는 그대로다",
           "어선 k10000 시드 3개 평균. 평가 fold의 보정값은 나머지 fold로만 정함. 보정 뒤에도 ② → ③ micro-F1 −0.020(95% 구간 0 미포함).")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig5_calibration.png")


def fig_cost():
    d = pd.read_csv(REP / "comp_vessel.csv")
    fig, ax = plt.subplots(figsize=(8, 4.6))
    xs = np.arange(3)
    for key in ("②", "③"):
        ys = [float(d[(d["모델"] == M[key][0]) & (d["크기"] == sz)]["run당 시간(분)"].iloc[0]) for sz in SIZES]
        line(ax, xs, ys, key, fmt="{:.1f}분")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(xs, [SIZE_LABEL[s] for s in SIZES], fontsize=8.5)
    ax.set_xlim(-0.3, 2.5)
    ax.set_ylabel("run 하나 학습 시간 (분, 로그 눈금)")
    ax.legend(loc="upper left", fontsize=9)
    header(fig, "커넥톰 학습은 같은 크기 GRU보다 7~22배 느리다",
           "어선, Kaggle T4 한 장 기준 run당 평균. full 커넥톰은 run 하나에 약 3시간, 메모리 7GB. ④ 재배선은 ③과 거의 같아 생략.")
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    save(fig, "fig6_cost_vessel.png")


def fig_lr_ceiling():
    d = pd.read_csv(REP / "opt_experiments.csv")
    arms = ["기존", "실험 2: 학습률 3e-3 추가"]
    names = {"②": "② GRU", "③": "③ 커넥톰", "④": "④ 재배선"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    for ax, (col, title, fmt) in zip(axes, (("micro-F1", "micro-F1 (대회 지표)", "{:.3f}"), ("최적 epoch 학습 손실", "최적 epoch 학습 손실 (낮을수록 잘 맞춤)", "{:.3f}"))):
        for key in ("②", "③", "④"):
            ys = [float(d[(d["조건"] == a) & (d["모델"] == names[key])][col].iloc[0]) for a in arms]
            line(ax, [0, 1], ys, key, fmt=fmt)
        ax.set_xticks([0, 1], ["기존 후보\n(1e-3, 3e-4, 1e-4)", "3e-3 추가"])
        ax.set_xlim(-0.3, 1.4)
        ax.set_title(title, color=INK)
    axes[1].legend(loc="center left", fontsize=9)
    header(fig, "학습률 후보 상한을 넓히자 커넥톰이 더 학습되고, k1500에서 GRU와 차이가 유의하지 않게 됐다",
           "어선 k1500 시드 3개 평균. 3e-3을 고른 run: ② 4/15, ③ 11/15, ④ 9/15. ③ micro-F1 +0.0055(95% 구간 0 미포함). 3e-3 추가 뒤 ② → ③ 차이 −0.0040(구간 0 포함).")
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save(fig, "fig7_lr_ceiling.png")


def main():
    fig_recovery()
    fig_underfit()
    fig_class_recall()
    fig_algae_bias()
    fig_calibration()
    fig_cost()
    fig_lr_ceiling()


if __name__ == "__main__":
    main()
