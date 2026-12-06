"""파라미터 비교 실험: 파라미터를 바꿔 가며 정확도·메모리·시간이 어떻게 달라지는지 본다."""
import math
import statistics

from dataset import TARGET_KEYS, stream
from experiments import (
    HLL_SEEDS,
    RESERVOIR_K,
    RESERVOIR_SEEDS,
    log,
    rms,
    run_bloom,
    run_cms,
    run_hll,
    run_reservoir,
    sample_mean_se,
    save,
)
from sketches import FlajoletMartin, HyperLogLog

BLOOM_BITS_PER_ITEM = (4, 8, 12, 16)
BLOOM_HASH_COUNTS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
CMS_WIDTHS = [2 ** i for i in range(6, 15)]
CMS_DEPTHS = (1, 2, 3, 4, 5, 6, 8)
RESERVOIR_SIZES = (100, 1_000, 10_000, 100_000)


def bloom_sweep(truth):
    n = truth.n_insert
    rows = []
    for bits in BLOOM_BITS_PER_ITEM:
        for k in BLOOM_HASH_COUNTS:
            rows.append(dict(c=bits, k_opt=bits * math.log(2), **run_bloom(truth, bits * n, k)))
    save("bloom_sweep", rows)

    # 메모리만 바꿔 볼 때는 해시 개수를 그 크기의 최적값에 맞춘다
    rows = []
    for bits in range(2, 21, 2):
        best_k = max(1, round(bits * math.log(2)))
        rows.append(dict(c=bits, **run_bloom(truth, bits * n, best_k)))
    save("bloom_memory", rows)


def cms_sweep(truth):
    rows = []
    for w in CMS_WIDTHS:
        for d in CMS_DEPTHS:
            result = run_cms(truth, w, d)
            del result["_errors"]
            rows.append(result)
    save("cms_sweep", rows)


def hll_ratios_for_seed(truth, seed):
    """시드 하나로 스트림을 한 번 읽고, 레지스터 수별 (추정값 / 실제값) 을 구한다.

    레지스터 수마다 스트림을 다시 읽으면 너무 오래 걸려서, b=16 스케치를 하나 만든 뒤
    fold 로 줄여 가며 b=15, ..., 4 의 추정값을 얻는다.
    """
    sketches = {target: HyperLogLog(16, seed=seed) for target in TARGET_KEYS}
    baselines = {target: FlajoletMartin(seed) for target in TARGET_KEYS}
    for user, movie, _ in stream():
        for target, make_key in TARGET_KEYS.items():
            key = make_key(user, movie)
            sketches[target].add(key)
            baselines[target].add(key)

    rows = []
    for target, hll in sketches.items():
        true = truth.cardinality[target]
        # b=0 인 행은 Flajolet-Martin 의 결과
        rows.append(dict(seed=seed, target=target, b=0, m=1, ratio=baselines[target].estimate() / true))
        while hll.b >= 4:
            rows.append(dict(seed=seed, target=target, b=hll.b, m=hll.m, ratio=hll.estimate() / true))
            hll = hll.fold()
    return rows


def hll_sweep(truth):
    rows = []
    for seed in range(HLL_SEEDS):
        rows += hll_ratios_for_seed(truth, seed)
    ratios = save("hll_seeds", rows)
    add_seconds = {b: run_hll(truth, b, "pairs")["t_add"] for b in range(4, 17)}

    rows = []
    for (target, b, m), group in ratios[ratios.b > 0].groupby(["target", "b", "m"]):
        true = truth.cardinality[target]
        rows.append(dict(
            target=target,
            b=b,
            m=m,
            mem_kb=m / 1024,
            true=true,
            rmse_pct=100 * rms(group.ratio - 1),
            bias_pct=100 * (group.ratio.mean() - 1),
            max_abs_pct=100 * (group.ratio - 1).abs().max(),
            theory_se_pct=104 / math.sqrt(m),
            small_range=bool(true <= 2.5 * m),
            t_add=add_seconds[b] if target == "pairs" else None,
        ))
    save("hll_sweep", rows)

    rows = []
    for target, group in ratios[ratios.b == 0].groupby("target"):
        rows.append(dict(
            target=target,
            true=truth.cardinality[target],
            rmse_pct=100 * rms(group.ratio - 1),
            min_ratio=group.ratio.min(),
            max_ratio=group.ratio.max(),
        ))
    save("fm_baseline", rows)


def reservoir_sweep(truth):
    rows = []
    for k in RESERVOIR_SIZES:
        runs = [run_reservoir(truth, k, seed) for seed in range(RESERVOIR_SEEDS)]
        rows.append(dict(
            k=k,
            mem_kb=runs[0]["_mem"] / 1024,
            rmse=rms(run["err"] for run in runs),
            full_rmse=rms(run["full_err"] for run in runs),
            theory_se=sample_mean_se(truth, k),
            tv_pct=100 * statistics.mean(run["tv"] for run in runs),
            full_tv_pct=100 * statistics.mean(run["full_tv"] for run in runs),
            chi2=statistics.mean(run["chi2"] for run in runs),
            t_run=statistics.mean(run["t_run"] for run in runs),
        ))
        if k == RESERVOIR_K:
            deciles = [sum(run["_deciles"][i] for run in runs) for i in range(10)]
            save("reservoir_deciles", [
                dict(구간=f"{10 * i}~{10 * i + 10}%", 표본_수=count, 비율_pct=100 * count / sum(deciles))
                for i, count in enumerate(deciles)
            ])
    save("reservoir_sweep", rows)


def parameter_experiments(truth):
    bloom_sweep(truth)
    log("Bloom Filter: 비트 수 × 해시 함수 개수 완료")
    cms_sweep(truth)
    log("Count-Min Sketch: width × depth 완료")
    hll_sweep(truth)
    log("HyperLogLog: 레지스터 개수 완료")
    reservoir_sweep(truth)
    log("Reservoir Sampling: 표본 크기 완료")
