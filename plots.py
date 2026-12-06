"""results/*.csv 를 읽어 보고서에 넣을 그림 6장을 figures/ 에 그린다. 단독 실행: python plots.py"""
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter

BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#888888"
BLACK = "#191919"
# 4, 8, 12, 16 처럼 순서가 있는 값은 같은 색의 밝기로 구분한다
SHADES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
ALGORITHM_COLORS = {
    "Bloom Filter": BLUE,
    "Count-Min Sketch": ORANGE,
    "HyperLogLog": AQUA,
    "Reservoir Sampling": YELLOW,
}
THEORY_LINE = dict(color=GRAY, linestyle="--", linewidth=1.3)

plt.rcParams.update({
    "font.family": "AppleGothic",
    "axes.unicode_minus": False,
    "font.size": 9,
    "figure.dpi": 200,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2",
    "axes.grid": True,
    "grid.color": "#e7e7e7",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelcolor": "#666666",
    "xtick.color": "#666666",
    "ytick.color": "#666666",
    "text.color": BLACK,
    "lines.linewidth": 2,
    "lines.markersize": 5.5,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "savefig.bbox": "tight",
})


def load(name):
    return pd.read_csv(f"results/{name}.csv")


def save_figure(fig, name):
    # AppleGothic 에는 지수에 쓰는 빼기 기호가 없어서 로그 축 눈금을 10^-1 대신 0.1 로 적는다
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if axis.get_scale() == "log" and axis.get_transform().base == 10:
                axis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:,g}"))
    fig.tight_layout()
    fig.savefig(f"figures/{name}.png")
    plt.close(fig)


def plot_bloom():
    """그림 1: 해시 함수 개수와 FPR, 메모리와 FPR."""
    sweep, by_memory = load("bloom_sweep"), load("bloom_memory")
    n_insert = load("basic_params").n_ins[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.3))

    for color, (bits, group) in zip(SHADES, sweep.groupby("c")):
        label = f"원소당 {bits}비트 (최적 k≈{bits * math.log(2):.1f})"
        left.plot(group.k, group.fpr_pct, "o-", color=color, label=label)
        left.plot(group.k, group.theory_fpr_pct, color=BLACK, linestyle="--", linewidth=0.9, zorder=3)
        best = group.loc[group.fpr_pct.idxmin()]
        left.plot(best.k, best.fpr_pct, "o", ms=11, mfc="none", mec=BLACK, mew=1.2)
    left.plot([], [], color=BLACK, linestyle="--", linewidth=0.9, label="이론값 (1 - e^(-kn/m))^k")
    left.plot([], [], "o", ms=9, mfc="none", mec=BLACK, label="측정 FPR 최소")
    left.set(
        yscale="log",
        xlabel="해시 함수 개수 k",
        ylabel="False Positive Rate (%)",
        xticks=sorted(sweep.k.unique()),
        title="k 를 늘리면 FPR 이 줄다가 최적값을 넘으면 다시 늘어난다",
    )
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=7.5)

    right.plot(by_memory.bits_per_item, by_memory.theory_fpr_pct, **THEORY_LINE, label="이론값")
    right.plot(by_memory.bits_per_item, by_memory.fpr_pct, "o", color=BLUE, label="측정값 (k = 최적값)")
    right.set(
        yscale="log",
        xlabel=f"원소당 비트 수 m/n  (n = {n_insert:,})",
        ylabel="False Positive Rate (%)",
        title="메모리를 늘릴수록 FPR 은 지수적으로 줄어든다",
    )
    right.legend()
    save_figure(fig, "fig1_bloom")


def plot_cms():
    """그림 2: width·depth 와 오차, 같은 메모리를 나누는 방법."""
    sweep = load("cms_sweep")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))

    for color, depth in zip(SHADES, (1, 2, 4, 8)):
        group = sweep[sweep.d == depth]
        # 오차가 0인 점은 로그 축에 그릴 수 없어서 뺀다
        errors = group.mean_abs_err.where(group.mean_abs_err > 0)
        left.plot(group.w, errors, "o-", color=color, label=f"depth d={depth}")
    group = sweep[sweep.d == 1]
    left.plot(group.w, group.bound, **THEORY_LINE, label="오차 상한 (e/w)·N")
    left.set(
        yscale="log",
        xlabel="width w (열 수)",
        ylabel="평균 절대오차 (회, 0 은 표시 안 됨)",
        title="w 를 2배로 하면 오차는 절반 이하로 줄어든다",
    )
    left.set_xscale("log", base=2)
    left.legend()

    for color, counters in zip(SHADES[1:], (2 ** 10, 2 ** 12, 2 ** 14)):
        group = sweep[(sweep.counters == counters) & sweep.d.isin([1, 2, 4, 8])].sort_values("d")
        label = f"카운터 {counters:,}개 ({4 * counters // 1024}KB)"
        right.plot(group.d.astype(str), group.mean_abs_err, "o-", color=color, label=label)
    right.set(
        yscale="log",
        xlabel="depth d  (width w = 카운터 수 / d)",
        ylabel="평균 절대오차 (회)",
        title="메모리가 같을 때: 행을 늘리는 것이 항상 이득은 아니다",
    )
    right.legend()
    save_figure(fig, "fig2_cms")


def plot_hll():
    """그림 3: 레지스터 개수와 오차, Flajolet-Martin 과의 비교."""
    sweep, ratios = load("hll_sweep"), load("hll_seeds")
    seeds = load("basic_params").hll_seeds[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))

    targets = [("users", "고유 사용자", BLUE, "o"), ("movies", "고유 영화", ORANGE, "s"), ("pairs", "고유 쌍", AQUA, "^")]
    for target, name, color, marker in targets:
        group = sweep[sweep.target == target]
        label = f"{name} ({group.true.iloc[0]:,})"
        left.plot(group.m, group.rmse_pct, marker + "-", color=color, label=label)
    group = sweep[sweep.target == "pairs"]
    left.plot(group.m, group.theory_se_pct, **THEORY_LINE, label="이론 표준 오차 1.04/√m")
    left.set(
        yscale="log",
        xlabel="레지스터 개수 m = 2^b",
        ylabel=f"상대오차 RMS (%, 해시 시드 {seeds}개)",
        title="m 을 4배로 하면 오차는 절반이 된다",
    )
    left.set_xscale("log", base=2)
    left.legend()

    # b=0 은 Flajolet-Martin
    shown_b = (0, 4, 8, 12, 16)
    for x, b in enumerate(shown_b):
        group = ratios[(ratios.target == "pairs") & (ratios.b == b)]
        # 점이 겹치지 않게 가로로 조금씩 흩어 놓는다
        xs = [x + (i % 5 - 2) * 0.06 for i in range(len(group))]
        color = GRAY if b == 0 else AQUA
        right.plot(xs, group.ratio, "o", ms=4.5, color=color, alpha=0.75, mec="white", mew=0.5)
    right.axhline(1, color=BLACK, linewidth=1)
    right.set(
        yscale="log",
        xticks=range(len(shown_b)),
        xticklabels=["FM\n(1개)"] + [f"HLL\nm={2 ** b:,}" for b in shown_b[1:]],
        ylabel="추정값 / 실제값 (1 = 정확)",
        title=f"고유 쌍 수 추정: 시드 {seeds}개의 흩어짐",
    )
    save_figure(fig, "fig3_hll")


def plot_reservoir():
    """그림 4: 표본 크기와 오차, 표본이 뽑힌 위치."""
    sweep, deciles = load("reservoir_sweep"), load("reservoir_deciles")
    params = load("basic_params")
    k, seeds = params.res_k[0], params.res_seeds[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.9))

    left.plot(sweep.k, sweep.theory_se, **THEORY_LINE, label="이론 표준 오차")
    left.plot(sweep.k, sweep.rmse, "o-", color=YELLOW, label="Reservoir Sampling (스트림 1회 통과)")
    left.plot(sweep.k, sweep.full_rmse, "s", color=GRAY, mfc="none", ms=8, label="전체 데이터에서 random.sample")
    left.set(
        xscale="log",
        yscale="log",
        xlabel="표본 크기 k",
        ylabel=f"평균 평점 추정의 RMSE (점, {seeds}회 반복)",
        title="k 를 100배로 해야 오차가 1/10 이 된다",
    )
    left.legend()

    counts = deciles.표본_수
    right.bar(range(10), [100 * count / sum(counts) for count in counts], color=YELLOW, width=0.72)
    right.axhline(10, **THEORY_LINE, label="균등일 때 기대값 10%")
    right.set(
        xticks=range(10),
        xticklabels=[f"{10 * i}~{10 * i + 10}" for i in range(10)],
        ylim=(0, 12),
        xlabel="스트림에서의 위치 (%)",
        ylabel=f"표본 비율 (%, k={k:,} × {seeds}회)",
        title="표본은 스트림의 앞·뒤에서 고르게 뽑힌다",
    )
    right.tick_params(axis="x", labelsize=7)
    right.legend()
    save_figure(fig, "fig4_reservoir")


def plot_time_vs_param():
    """그림 5: 파라미터를 바꿨을 때의 처리 시간."""
    bloom, cms, hll = load("bloom_sweep"), load("cms_sweep"), load("hll_sweep")
    read_seconds = load("timing").시간_s[0]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3))

    group = bloom[bloom.c == 8]
    axes[0].plot(group.k, group.t_total, "o-", color=BLUE)
    axes[0].set(
        xlabel="해시 함수 개수 k",
        ylabel="처리 시간 (초)",
        title="Bloom: 삽입+조회 (원소당 8비트)",
        xticks=[1, 4, 8, 12, 16],
    )
    group = cms[cms.w == 2048]
    axes[1].plot(group.d, group.t_update, "o-", color=ORANGE)
    axes[1].set(xlabel="depth d", title="CMS: 갱신 (w = 2,048)")
    group = hll[hll.target == "pairs"]
    axes[2].plot(group.b, group.t_add, "o-", color=AQUA)
    axes[2].set(xlabel="b  (레지스터 m = 2^b)", title="HLL: 추가 (고유 쌍)")

    # 세 그림을 같은 눈금으로 맞추고, 읽기만 했을 때의 시간을 기준선으로 그린다
    top = max(ax.get_ylim()[1] for ax in axes)
    for ax in axes:
        ax.set_ylim(0, top)
        ax.axhline(read_seconds, **THEORY_LINE)
        ax.annotate("스트림 읽기만", (ax.get_xlim()[1], read_seconds),
                    ha="right", va="bottom", fontsize=7.5, color="#666666")
    save_figure(fig, "fig5_time_vs_param")


def plot_memory_and_speed():
    """그림 6: Ground Truth 대비 메모리, 처리량."""
    memory, timing = load("memory"), load("timing")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw=dict(width_ratios=[1.15, 1]))

    for y, row in enumerate(memory.itertuples()):
        color = next(c for name, c in ALGORITHM_COLORS.items() if row.알고리즘.startswith(name))
        left.plot([row.실측_KB, row.GT_KB], [y, y], color="#c2c2c2", linewidth=1.5, zorder=1)
        truth_label = "Ground Truth (set / dict / list)" if y == 0 else None
        left.plot(row.GT_KB, y, "s", color=GRAY, ms=7, label=truth_label)
        left.plot(row.실측_KB, y, "o", color=color, ms=8)
        saving = f"{row.절감_배수:,.0f}배" if row.절감_배수 >= 10 else f"{row.절감_배수:.1f}배"
        middle = math.sqrt(row.실측_KB * row.GT_KB)
        left.annotate(saving, (middle, y), ha="center", va="bottom", fontsize=8,
                      xytext=(0, 3), textcoords="offset points")
    left.set(
        xscale="log",
        yticks=range(len(memory)),
        yticklabels=memory.알고리즘,
        xlabel="메모리 (KB, 로그 눈금)",
        title="같은 질문에 답하는 데 필요한 메모리",
    )
    left.plot([], [], "o", color=BLACK, mfc="none", ms=8, label="스트리밍 알고리즘")
    left.set_ylim(len(memory) - 0.5, -0.6)
    left.grid(axis="y", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7.5)

    timing = timing.iloc[::-1]
    throughput = timing.처리량_건_per_s / 1e4
    colors = [ALGORITHM_COLORS.get(group, "#c2c2c2" if group == "기준선" else GRAY) for group in timing.구분]
    right.barh(timing.구분 + " · " + timing.작업, throughput, height=0.62, color=colors)
    for y, value in enumerate(throughput):
        right.annotate(f"{value:,.0f}", (value, y), xytext=(3, 0), textcoords="offset points",
                       va="center", fontsize=7.5)
    right.set(xlabel="처리량 (만 건/초)", title="처리량 (스트림 읽기 포함)")
    right.tick_params(axis="y", labelsize=7.5)
    right.grid(axis="y", visible=False)
    save_figure(fig, "fig6_memory_time")


def draw_all():
    plot_bloom()
    plot_cms()
    plot_hll()
    plot_reservoir()
    plot_time_vs_param()
    plot_memory_and_speed()


if __name__ == "__main__":
    draw_all()
