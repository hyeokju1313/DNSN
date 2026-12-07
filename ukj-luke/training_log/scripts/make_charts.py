#!/usr/bin/env python3
"""학습로그_통합.md 수치로 차트 생성 -> ../../{fishing_gpu,algae,fly_connectome}/charts/*.png

수치는 모두 aix/학습로그_통합.md(실행 2026-11-16)의 표에서 옮겨 적은 값임.
실행: /usr/bin/python3 make_charts.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UKJ = os.path.dirname(os.path.dirname(HERE))      # ukj-luke/
DEST = {"01": "fishing_gpu", "02": "fishing_gpu", "03": "fishing_gpu", "04": "fishing_gpu",
        "05": "algae", "06": "algae", "07": "algae", "08": "fly_connectome"}


def chart_path(name):
    d = os.path.join(UKJ, DEST[name[:2]], "charts")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)

# ---- 스타일 (dataviz 기준 팔레트, 라이트 모드 검증 통과) ----
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e6e5e1"
C_FULL = "#2a78d6"    # 모델 전체 학습
C_RES = "#eb6834"     # 출력층만 학습 (reservoir)
C_CHECK = "#1baf7a"   # 점검 실험
C_RULE = "#b4b2ab"    # 학습 없음 (규칙·기준선)
TYPE_COLOR = {"전체 학습": C_FULL, "출력층만 학습": C_RES, "점검 실험": C_CHECK, "학습 없음": C_RULE}

plt.rcParams.update({
    "font.family": "AppleGothic", "axes.unicode_minus": False,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False,
})


def clean(ax, axis="x"):
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def legend_types(fig, axes, types):
    """학습유형 색 + 기준선을 그림 아래 한 줄 범례로"""
    from matplotlib.patches import Patch
    hs = [Patch(color=TYPE_COLOR[t], label=t) for t in types]
    for ax in axes:
        hs += [l for l in ax.get_lines() if not l.get_label().startswith("_")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=len(hs), frameon=False, fontsize=9)


def hbar(ax, rows, xlim, fmt="{:.3f}", ref=None, ref_label=None, lower_better=False):
    """rows: [(라벨, 값, 학습유형)] 위에서부터 순서대로"""
    labels = [r[0] for r in rows][::-1]
    vals = [r[1] for r in rows][::-1]
    cols = [TYPE_COLOR[r[2]] for r in rows][::-1]
    y = np.arange(len(rows))
    ax.barh(y, vals, height=0.68, color=cols, edgecolor=SURFACE, linewidth=2)
    span = xlim[1] - xlim[0]
    for yi, v in zip(y, vals):
        ax.text(v + span * 0.008, yi, fmt.format(v), va="center", fontsize=9, color=INK,
                bbox=dict(boxstyle="square,pad=0.15", fc=SURFACE, ec="none"))
    ax.set_yticks(y, labels)
    ax.set_xlim(*xlim)
    if ref is not None:
        ax.axvline(ref, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2, label=f"기준선: {ref_label}", zorder=0.5)
    clean(ax)


# ---------------------------------------------------------------- 1. 어선 Test A 정확도
def chart_fishing_testA():
    rows = [
        ("① CatBoost + 희소 증강 (제출)", 0.584, "전체 학습"),
        ("① CatBoost", 0.580, "전체 학습"),
        ("② GRU", 0.547, "전체 학습"),
        ("④ 재배선", 0.555, "출력층만 학습"),
        ("무작위 망", 0.549, "출력층만 학습"),
        ("③ 커넥톰", 0.542, "출력층만 학습"),
        ("가중치 섞기", 0.535, "출력층만 학습"),
        ("저장소 없음 (선형만)", 0.522, "출력층만 학습"),
        ("점검: 위치 특징만", 0.575, "점검 실험"),
        ("점검: 행동 특징만", 0.536, "점검 실험"),
        ("점검: 미학습 지역 폴드", 0.515, "점검 실험"),
        ("점검: 라벨 뒤섞기", 0.493, "점검 실험"),
        ("모항 kNN (k=50)", 0.565, "학습 없음"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    hbar(ax, rows, (0.45, 0.61), ref=0.495, ref_label="전부 연안복합 0.495")
    ax.set_xlabel("선박 단위 정확도 (= micro-F1, 대회 지표) · 높을수록 좋음")
    ax.set_title("어선 Test A: 모델별 정확도 (선박 단위 5-fold, 7,372척)", loc="left")
    legend_types(fig, [ax], ["전체 학습", "출력층만 학습", "점검 실험", "학습 없음"])
    fig.text(0.01, 0.005, "x축은 0.45에서 시작함. 출처: 학습로그_통합.md 2.1·4.2절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(chart_path("01_어선_TestA_정확도.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 2. 분할 방식·암기 점검
def chart_fishing_memorization():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1, 1.15]})
    rows = [
        ("누수 분할 (같은 배 다른 날 섞음)", 0.841, "점검 실험"),
        ("선박 단위 분할 (정상)", 0.584, "전체 학습"),
        ("미학습 지역 폴드", 0.515, "점검 실험"),
        ("라벨 뒤섞기", 0.493, "점검 실험"),
    ]
    hbar(a1, rows, (0, 1.0), ref=0.495, ref_label="다수 클래스 0.495")
    a1.set_title("① CatBoost: 분할 방식에 따른 정확도", loc="left")
    a1.set_xlabel("선박 단위 정확도")

    # 같은 배를 학습에 넣었을 때 vs 뺐을 때 (dumbbell)
    models = ["① CatBoost", "④ 재배선", "③ 커넥톰", "저장소 없음"]
    out_ = [0.593, 0.560, 0.538, 0.505]
    in_ = [0.637, 0.571, 0.527, 0.527]
    y = np.arange(len(models))[::-1]
    for yi, o, i in zip(y, out_, in_):
        a2.plot([o, i], [yi, yi], color=GRID, linewidth=3, zorder=1)
    a2.scatter(out_, y, s=70, color=C_RULE, edgecolor=SURFACE, linewidth=2, zorder=2, label="그 배를 학습에서 뺌")
    a2.scatter(in_, y, s=70, color=C_FULL, edgecolor=SURFACE, linewidth=2, zorder=3, label="그 배를 학습에 넣음")
    for yi, o, i in zip(y, out_, in_):
        a2.text(max(o, i) + 0.004, yi, f"{(i - o) * 100:+.1f}%p", va="center", fontsize=9, color=INK)
    a2.set_yticks(y, models)
    a2.set_xlim(0.49, 0.665)
    a2.set_xlabel("대리 정확도 (1027판 Test A 중 학습셋과 같은 배 91척)")
    a2.set_title("같은 배를 외우는가: 넣음 vs 뺌", loc="left")
    clean(a2)
    hs = [l for l in a1.get_lines() if not l.get_label().startswith("_")] + a2.collections[-2:]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.035), ncol=3, frameon=False, fontsize=9)
    fig.text(0.01, 0.005, "출처: 학습로그_통합.md 1절·2.7절·4.4절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(chart_path("02_어선_암기점검.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. 기록 수 구간별
def chart_fishing_bins():
    bins = ["1", "2", "3~5", "6~10", "11~20", "21~40", "41~80", "81~160", "161~320", "321~640", "641+"]
    testA = [17, 10, 9, 6, 4, 7, 15, 8, 5, 11, 8]
    cb = [0.591, 0.514, 0.579, 0.536, 0.563, 0.597, 0.590, 0.579, 0.560, 0.593, 0.589]
    gru = [0.545, 0.505, 0.550, 0.528, 0.496, 0.557, 0.578, 0.556, 0.531, 0.568, 0.556]
    x = np.arange(len(bins))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    a1.bar(x, testA, width=0.7, color=C_RULE, edgecolor=SURFACE, linewidth=2)
    for xi, v in zip(x, testA):
        a1.text(xi, v + 0.4, str(v), ha="center", fontsize=8.5, color=INK)
    a1.set_ylabel("Test A 선박 수")
    a1.set_title("실제 Test A(100척)는 기록 1~2시간짜리 배가 27척", loc="left")
    clean(a1, "y")
    a2.plot(x, cb, color=C_FULL, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a2.plot(x, gru, color=INK2, linewidth=2, linestyle=(0, (5, 3)), marker="s", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5)
    a2.text(x[-1] + 0.15, cb[-1], "① CatBoost+증강", color=INK, fontsize=9, va="center")
    a2.text(x[-1] + 0.15, gru[-1], "② GRU", color=INK, fontsize=9, va="center")
    a2.axhline(0.495, color=INK2, linestyle=(0, (4, 3)), linewidth=1.2)
    a2.text(2.6, 0.497, "전부 연안복합 0.495", color=INK2, fontsize=8.5, va="bottom")
    a2.set_ylim(0.48, 0.62)
    a2.set_ylabel("정확도 (시드 0)")
    a2.set_xticks(x, bins, rotation=30, ha="right")
    a2.set_xlabel("선박의 시간대 기록 수")
    a2.set_title("기록 수 구간별 정확도 (학습 선박 5-fold)", loc="left")
    a2.set_xlim(-0.5, len(bins) + 1.2)
    from matplotlib.lines import Line2D
    a2.legend(handles=[Line2D([], [], color=C_FULL, lw=2, marker="o", label="① CatBoost+증강"),
                       Line2D([], [], color=INK2, lw=2, ls=(0, (5, 3)), marker="s", label="② GRU")],
              loc="lower right", frameon=False, fontsize=9, ncol=2)
    clean(a2, "y")
    fig.text(0.01, 0.005, "② GRU는 절대 위치 없이 시간대 행동만 사용. 출처: 학습로그_통합.md 2.3절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(chart_path("03_어선_기록수구간별.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 4. Test B
def chart_fishing_testB():
    names = ["저장소 없음 (선형)", "③ 커넥톰", "④ 재배선", "비지도 규칙 점수", "무작위 망", "① CatBoost (약지도)"]
    types = ["출력층만 학습", "출력층만 학습", "출력층만 학습", "학습 없음", "출력층만 학습", "전체 학습"]
    auc = [0.808, 0.781, 0.760, 0.733, 0.729, 0.667]
    hit = [0.032, 0.048, 0.032, 0.048, 0.048, 0.032]
    lo = [0.000, 0.016, 0.000, 0.016, 0.016, 0.000]
    hi = [0.063, 0.095, 0.079, 0.095, 0.095, 0.063]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.3), sharey=True)
    hbar(a1, list(zip(names, auc, types)), (0.4, 0.86), ref=0.5, ref_label="무작위 0.5")
    a1.set_title("사고 선박을 가려내는가 (선박 AUC)", loc="left")
    a1.set_xlabel("선박 AUC · 높을수록 좋음")
    y = np.arange(len(names))[::-1]
    cols = [TYPE_COLOR[t] for t in types]
    a2.hlines(y, lo, hi, color=GRID, linewidth=4, zorder=1)
    a2.scatter(hit, y, s=70, color=cols, edgecolor=SURFACE, linewidth=2, zorder=2)
    for yi, h in zip(y, hit):
        a2.text(h, yi + 0.22, f"{h:.3f}", ha="center", fontsize=8.5, color=INK)
    a2.axvline(0.016, color=INK2, linestyle=(0, (5, 1.5, 1, 1.5)), linewidth=1.2, label="기준선: 무작위 시각 0.016", zorder=0.5)
    a2.set_xlim(-0.005, 0.11)
    a2.set_title("사고 시각을 맞히는가 (±6시간 적중률, 90% 구간)", loc="left")
    a2.set_xlabel("적중률 (사고 선박 63척 중) · 높을수록 좋음")
    clean(a2)
    legend_types(fig, [a1, a2], ["전체 학습", "출력층만 학습", "학습 없음"])
    fig.text(0.01, 0.005, "같은 표본(사고 63척 + 미사고 1,000척) 비교. 적중률 구간은 모두 무작위 기준과 겹침. 출처: 4.5절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(chart_path("04_어선_TestB.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 5. 녹조 2026
def chart_algae_2026():
    rows = [
        ("② GRU + 편향 보정", 0.7242, "전체 학습"),
        ("①+② 평균", 0.7310, "전체 학습"),
        ("① CatBoost + 편향 보정", 0.7323, "전체 학습"),
        ("② GRU", 0.7327, "전체 학습"),
        ("① CatBoost", 0.7502, "전체 학습"),
        ("④ 재배선 + 보정", 0.7681, "출력층만 학습"),
        ("③ 커넥톰 + 보정", 0.7817, "출력층만 학습"),
        ("④ 재배선", 0.7973, "출력층만 학습"),
        ("무작위 망", 0.8126, "출력층만 학습"),
        ("저장소 없음 (선형만)", 0.8132, "출력층만 학습"),
        ("③ 커넥톰", 0.8225, "출력층만 학습"),
        ("가중치 섞기", 0.8277, "출력층만 학습"),
        ("기준일 값 유지", 0.9022, "학습 없음"),
        ("지점×주차 기후값", 1.0243, "학습 없음"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    hbar(ax, rows, (0.6, 1.08), fmt="{:.3f}", ref=0.9022, ref_label="기준일 값 유지 0.902")
    ax.set_xlabel("lRMSE (log10 오차) · 낮을수록 좋음")
    ax.set_title("유해남조류 2026 평가 124건 lRMSE (1회 계산)", loc="left")
    legend_types(fig, [ax], ["전체 학습", "출력층만 학습", "학습 없음"])
    fig.text(0.01, 0.005, "x축은 0.6에서 시작함. 출처: 학습로그_통합.md 3절·4.4절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(chart_path("05_녹조_2026_lRMSE.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 6. 녹조 연도별
def chart_algae_years():
    years = [2019, 2020, 2021, 2022, 2023, 2024, 2025]
    series = [
        ("기준일 값 유지", [1.004, 0.976, 0.967, 0.828, 0.959, 0.775, 0.697], C_RULE),
        ("① CatBoost", [0.896, 0.858, 0.785, 0.830, 0.833, 0.633, 0.610], C_FULL),
        ("③ 커넥톰", [0.876, 1.499, 0.864, 0.946, 0.845, 0.710, 0.637], C_RES),
    ]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for name, v, c in series:
        ax.plot(years, v, color=c, linewidth=2, marker="o", markersize=6, markeredgecolor=SURFACE, markeredgewidth=1.5, label=name)
        nudge = {"③ 커넥톰": 0.018, "① CatBoost": -0.018}.get(name, 0)
        ax.text(years[-1] + 0.12, v[-1] + nudge, name, color=INK, fontsize=9, va="center")
    ax.annotate("물금·매리 지점 첫 등장\n(학습 자료에 없음)", xy=(2020, 1.499), xytext=(2021.0, 1.42),
                fontsize=8.5, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    ax.set_xlim(2018.7, 2026.4)
    ax.set_ylim(0.5, 1.6)
    ax.set_xticks(years)
    ax.set_ylabel("lRMSE · 낮을수록 좋음")
    ax.set_title("유해남조류 롤링 백테스트: 연도별 lRMSE (시드 평균)", loc="left")
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    clean(ax, "y")
    fig.text(0.01, 0.005, "② GRU는 ①과 거의 겹쳐 생략(표 참고). 출처: 2.1절·4.3절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(chart_path("06_녹조_연도별.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 7. 녹조 정보원 점검
def chart_algae_features():
    rows = [
        ("① 전체 특징", 0.781, "전체 학습"),
        ("조류·수질 이력만", 0.809, "점검 실험"),
        ("지점·계절만", 0.871, "점검 실험"),
        ("기상·수문만", 0.880, "점검 실험"),
        ("기준일 값 유지", 0.887, "학습 없음"),
        ("지점×주차 기후값", 0.975, "학습 없음"),
        ("정답 뒤섞기", 1.418, "점검 실험"),
    ]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    hbar(ax, rows, (0, 1.6), ref=0.887, ref_label="기준일 값 유지 0.887")
    ax.set_xlabel("백테스트 연평균 lRMSE · 낮을수록 좋음")
    ax.set_title("유해남조류: 어느 정보가 점수를 내는가 (① CatBoost)", loc="left")
    legend_types(fig, [ax], ["전체 학습", "점검 실험", "학습 없음"])
    fig.text(0.01, 0.005, "출처: 학습로그_통합.md 1절·2절", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(chart_path("07_녹조_정보원점검.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 8. 커넥톰 신호 전달
def chart_signal():
    nets = ["무작위 망", "④ 재배선", "가중치 섞기", "③ 커넥톰"]
    fish = [0.1382, 0.1103, 0.0111, 0.0067]
    alg = [0.0627, 0.0642, 0.0052, 0.0036]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, vals, title, lab in [(a1, fish, "어선: 출력 뉴런 상태의 표본 간 표준편차", "표준편차 (rho 1.2, 시드 0)"),
                                 (a2, alg, "녹조: 출력 뉴런 상태의 평균 크기", "평균 크기 (rho 1.2, a 0.1)")]:
        y = np.arange(len(nets))[::-1]
        ax.barh(y, vals, height=0.62, color=C_RES, edgecolor=SURFACE, linewidth=2)
        for yi, v in zip(y, vals):
            ax.text(v + max(vals) * 0.015, yi, f"{v:.4f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(y, nets)
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(lab)
        clean(ax)
    fig.suptitle("실제 초파리 배선(③)은 입력 신호가 출력 뉴런까지 거의 전달되지 않음", x=0.01, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.005, "값이 작을수록 입력이 바뀌어도 출력 뉴런 상태가 거의 변하지 않음. 출처: 4.3절(어선)·4.2절(녹조)", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    fig.savefig(chart_path("08_커넥톰_신호전달.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    for f in [chart_fishing_testA, chart_fishing_memorization, chart_fishing_bins, chart_fishing_testB,
              chart_algae_2026, chart_algae_years, chart_algae_features, chart_signal]:
        f()
        print("ok", f.__name__)
