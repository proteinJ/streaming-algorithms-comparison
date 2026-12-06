"""알고리즘을 한 번 실행해 정답과 비교하는 함수들과 기본 실험. 결과는 results/*.csv 에 저장한다."""
import math
import random
import statistics
import sys
import time
from itertools import islice

import pandas as pd

from dataset import DATA_DIR, REPEAT, TARGET_KEYS, deep_size, pair_key, stream
from sketches import BloomFilter, CountMinSketch, HyperLogLog, reservoir_sample

# 기본 실험의 파라미터
BLOOM_TARGET_FPR = 0.01
CMS_EPS, CMS_DELTA = 0.001, 0.01
HLL_B = 14
RESERVOIR_K = 10_000

# HLL 과 Reservoir 는 결과가 해시·난수에 따라 달라지므로 시드를 바꿔 여러 번 실행한다
HLL_SEEDS = 30
RESERVOIR_SEEDS = 50

TARGET_NAMES = {"users": "사용자", "movies": "영화", "pairs": "쌍"}


def save(name, rows):
    table = pd.DataFrame(rows)
    table.to_csv(f"results/{name}.csv", index=False)
    return table


def log(message):
    print(time.strftime("[%H:%M:%S]"), message, flush=True)


def rms(values):
    return math.sqrt(statistics.mean(v ** 2 for v in values))


def run_bloom(truth, m, k):
    """스트림 앞 절반을 넣고 전체를 조회해서 set 의 답과 비교한다."""
    bloom = BloomFilter(m, k)
    start = time.perf_counter()
    for user, movie, _ in islice(stream(), truth.n_insert):
        bloom.add(pair_key(user, movie))
    inserted = time.perf_counter()
    answers = bytearray(pair_key(user, movie) in bloom for user, movie, _ in stream())
    queried = time.perf_counter()

    false_neg = sum(1 for real, said in zip(truth.member, answers) if real and not said)
    false_pos = sum(1 for real, said in zip(truth.member, answers) if said and not real)
    assert false_neg == 0, "Bloom Filter 에 False Negative 가 있으면 구현이 틀린 것"
    return dict(
        m=m,
        k=k,
        bits_per_item=m / truth.n_insert,
        mem_bytes=sys.getsizeof(bloom.bits),
        mem_kb=len(bloom.bits) / 1024,
        fn=false_neg,
        fp=false_pos,
        fpr_pct=100 * false_pos / truth.n_negative,
        theory_fpr_pct=100 * BloomFilter.theory_fpr(m, k, truth.n_insert),
        fill_pct=100 * bloom.fill_ratio(),
        t_insert=inserted - start,
        t_query=queried - inserted,
        t_total=queried - start,
    )


def run_cms(truth, w, d):
    """영화별 평점 수를 세고 dict 로 센 값과 비교한다."""
    cms = CountMinSketch(w, d)
    start = time.perf_counter()
    for _, movie, _ in stream():
        cms.add(movie)
    updated = time.perf_counter()
    estimates = {movie: cms.estimate(movie) for movie in truth.movie_counts}
    queried = time.perf_counter()

    counts = truth.movie_counts
    errors = {movie: estimates[movie] - count for movie, count in counts.items()}
    assert min(errors.values()) >= 0, "Count-Min Sketch 가 실제보다 작게 추정하면 구현이 틀린 것"
    bound = math.e / w * truth.n
    estimated_top20 = set(sorted(estimates, key=estimates.get, reverse=True)[:20])
    return dict(
        w=w,
        d=d,
        counters=w * d,
        mem_bytes=sys.getsizeof(cms.table),
        mem_kb=4 * w * d / 1024,
        mean_abs_err=statistics.mean(errors.values()),
        max_err=max(errors.values()),
        mean_rel_err_pct=100 * statistics.mean(errors[movie] / count for movie, count in counts.items()),
        top20_rel_err_pct=100 * statistics.mean(errors[movie] / counts[movie] for movie in truth.top20_movies),
        exact_pct=100 * sum(e == 0 for e in errors.values()) / len(errors),
        bound=bound,
        within_bound_pct=100 * sum(e <= bound for e in errors.values()) / len(errors),
        guarantee_pct=100 * (1 - math.exp(-d)),
        top20_match=len(truth.top20_movies & estimated_top20),
        t_update=updated - start,
        us_per_query=1e6 * (queried - updated) / len(estimates),
        _errors=errors,
    )


def run_hll(truth, b, target):
    """사용자·영화·쌍 중 하나의 고유 개수를 세고 set 의 크기와 비교한다."""
    make_key = TARGET_KEYS[target]
    hll = HyperLogLog(b)
    start = time.perf_counter()
    for user, movie, _ in stream():
        hll.add(make_key(user, movie))
    added = time.perf_counter()

    true = truth.cardinality[target]
    estimate = hll.estimate()
    return dict(
        target=target,
        b=b,
        m=hll.m,
        mem_bytes=sys.getsizeof(hll.M),
        mem_kb=hll.m / 1024,
        true=true,
        estimate=estimate,
        rel_err_pct=100 * (estimate / true - 1),
        theory_se_pct=104 / math.sqrt(hll.m),
        t_add=added - start,
    )


def sample_quality(truth, ratings):
    """표본의 평균 평점 오차와, 평점 분포(1~5점 비율)가 전체와 얼마나 다른지(총변동거리)."""
    k = len(ratings)
    mean_error = statistics.mean(ratings) - truth.mean_rating
    shares = [ratings.count(r) / k for r in range(1, 6)]
    distance = 0.5 * sum(abs(share - true) for share, true in zip(shares, truth.rating_dist))
    return mean_error, distance


def run_reservoir(truth, k, seed):
    """표본 k개를 뽑아 전체 평균과 비교하고, 전체 데이터에서 직접 뽑은 표본과도 비교한다."""
    start = time.perf_counter()
    sample = reservoir_sample(enumerate(stream()), k, random.Random(seed))
    finished = time.perf_counter()

    err, tv = sample_quality(truth, [record[2] for _, record in sample])
    full_sample = random.Random(seed).sample(truth.records, k)
    full_err, full_tv = sample_quality(truth, [record[2] for record in full_sample])

    # 표본이 스트림의 어느 위치에서 뽑혔는지 10구간으로 센다
    deciles = [0] * 10
    for position, _ in sample:
        deciles[position * 10 // truth.n] += 1
    chi2 = sum((count - k / 10) ** 2 / (k / 10) for count in deciles)
    return dict(
        k=k,
        seed=seed,
        err=err,
        tv=tv,
        full_err=full_err,
        full_tv=full_tv,
        chi2=chi2,
        t_run=finished - start,
        _deciles=deciles,
        _mem=deep_size([record for _, record in sample]),
    )


def sample_mean_se(truth, k):
    """비복원 표본 k개의 평균이 갖는 표준 오차."""
    return truth.sd_rating * math.sqrt((truth.n - k) / (k * (truth.n - 1)))


def repeated(fn, *args):
    """REPEAT 번 실행해서 시간 항목(t_로 시작)을 평균으로 바꾸고 표준편차(_sd)를 붙인다."""
    runs = [fn(*args) for _ in range(REPEAT)]
    result = dict(runs[-1])
    for key in [key for key in result if key.startswith("t_")]:
        result[key] = statistics.mean(run[key] for run in runs)
        result[key + "_sd"] = statistics.pstdev(run[key] for run in runs)
    return result


def find_heavy_hitters(w, d, top_k=10):
    """스트림을 읽으면서 CMS 추정값이 큰 영화 top_k 개만 따로 기억한다."""
    cms = CountMinSketch(w, d)
    top = {}
    for _, movie, _ in stream():
        cms.add(movie)
        estimate = cms.estimate(movie)
        if movie in top or len(top) < top_k:
            top[movie] = estimate
        else:
            smallest = min(top, key=top.get)
            if estimate > top[smallest]:
                del top[smallest]
                top[movie] = estimate
    return top


def load_movie_titles():
    path = DATA_DIR / "movies.dat"
    if not path.exists():
        return {}
    with open(path, encoding="latin-1") as f:
        return dict(line.split("::")[:2] for line in f)


def top10_rows(truth, top):
    titles = load_movie_titles()
    true_rank = {movie: i + 1 for i, movie in enumerate(truth.ranked_movies)}
    rows = []
    for i, movie in enumerate(sorted(top, key=top.get, reverse=True)):
        true = truth.movie_counts[movie]
        rows.append(dict(
            순위=i + 1,
            영화=titles.get(movie, movie),
            CMS_추정=top[movie],
            실제=true,
            오차=top[movie] - true,
            실제_순위=true_rank[movie],
        ))
    return rows


def error_by_frequency_rows(truth, errors):
    """CMS 오차를 영화의 실제 평점 수 구간별로 나눠 본다."""
    counts = truth.movie_counts
    bins = [(1, 9, "1~9회"), (10, 99, "10~99회"), (100, 999, "100~999회"), (1000, 10 ** 9, "1,000회 이상")]
    rows = []
    for low, high, label in bins:
        movies = [movie for movie, count in counts.items() if low <= count <= high]
        if not movies:
            continue
        rows.append(dict(
            실제_빈도=label,
            영화_수=len(movies),
            평균_실제_빈도=statistics.mean(counts[movie] for movie in movies),
            평균_절대오차=statistics.mean(errors[movie] for movie in movies),
            평균_상대오차_pct=100 * statistics.mean(errors[movie] / counts[movie] for movie in movies),
            정확히_맞춘_비율_pct=100 * sum(errors[movie] == 0 for movie in movies) / len(movies),
        ))
    return rows


def accuracy_rows(truth, bloom, cms, hll, reservoir):
    def row(algorithm, metric, measured, theory=None):
        if theory is None:
            return dict(알고리즘=algorithm, 지표=metric, 측정값=measured)
        return dict(알고리즘=algorithm, 지표=metric, 측정값=measured, 이론값=theory)

    rows = [
        row("Bloom Filter", "False Positive Rate (%)", bloom["fpr_pct"], bloom["theory_fpr_pct"]),
        row("Bloom Filter", "False Negative (건)", bloom["fn"], 0),
        row("Count-Min Sketch", "평균 절대오차 (회)", cms["mean_abs_err"], cms["bound"]),
        row("Count-Min Sketch", "오차 ≤ εN 인 키의 비율 (%)", cms["within_bound_pct"], cms["guarantee_pct"]),
        row("Count-Min Sketch", "상위 20개 영화의 평균 상대오차 (%)", cms["top20_rel_err_pct"]),
        row("Count-Min Sketch", "전체 영화의 평균 상대오차 (%)", cms["mean_rel_err_pct"]),
    ]
    for target, name in TARGET_NAMES.items():
        result = hll[target]
        metric = f"상대오차 (%) - 고유 {name} (실제 {result['true']:,} → 추정 {result['estimate']:,.0f})"
        rows.append(row("HyperLogLog", metric, abs(result["rel_err_pct"]), result["theory_se_pct"]))
    rows.append(row("Reservoir Sampling", "평균 평점 오차 (점)", abs(reservoir["err"]),
                    sample_mean_se(truth, RESERVOIR_K)))
    rows.append(row("Reservoir Sampling", "평점 분포 총변동거리 (%)", 100 * reservoir["tv"]))
    return rows


def memory_rows(truth, bloom, cms, hll, reservoir):
    def row(algorithm, structure, measured_bytes, truth_name, truth_bytes, theory_kb=None):
        result = dict(알고리즘=algorithm, 자료구조=structure)
        if theory_kb is not None:
            result["이론_KB"] = theory_kb
        result["실측_KB"] = measured_bytes / 1024
        result["Ground_Truth"] = truth_name
        result["GT_KB"] = truth_bytes / 1024
        return result

    rows = [
        row("Bloom Filter", f"비트 배열 m={bloom['m']:,}", bloom["mem_bytes"],
            f"set (쌍 {truth.n_insert:,}개)", truth.memory["bloom"], theory_kb=bloom["m"] / 8 / 1024),
        row("Count-Min Sketch", f"4바이트 카운터 {cms['d']}×{cms['w']:,}", cms["mem_bytes"],
            f"dict (영화 {len(truth.movie_counts):,}개)", truth.memory["cms"], theory_kb=4 * cms["counters"] / 1024),
    ]
    registers = hll["pairs"]["m"]
    for target, name in TARGET_NAMES.items():
        rows.append(row(f"HyperLogLog ({name})", f"1바이트 레지스터 {registers:,}개", hll[target]["mem_bytes"],
                        f"set ({truth.cardinality[target]:,}개)", truth.memory[target], theory_kb=registers / 1024))
    rows.append(row("Reservoir Sampling", f"레코드 {RESERVOIR_K:,}개", reservoir["_mem"],
                    f"list (레코드 {truth.n:,}개)", truth.memory["reservoir"]))
    for result in rows:
        result["절감_배수"] = result["GT_KB"] / result["실측_KB"]
    return rows


def timing_rows(truth, bloom, cms, hll, reservoir):
    read_seconds = truth.times["read"][0]

    def row(group, task, count, seconds, sd):
        # 파일을 읽고 줄을 나누는 시간을 뺀 건당 시간(마이크로초)
        net_us = 1e6 * (seconds - read_seconds * count / truth.n) / count
        return dict(구분=group, 작업=task, 건수=count, 시간_s=seconds, 표준편차_s=sd,
                    처리량_건_per_s=count / seconds, 읽기_제외_us_per_건=round(net_us, 3))

    n, half = truth.n, truth.n_insert
    pairs = hll["pairs"]
    return [
        row("기준선", "스트림 읽기만 (아무것도 안 함)", n, *truth.times["read"]),
        row("Bloom Filter", "삽입 add", half, bloom["t_insert"], bloom["t_insert_sd"]),
        row("Bloom Filter", "조회 in", n, bloom["t_query"], bloom["t_query_sd"]),
        row("Count-Min Sketch", "갱신 add", n, cms["t_update"], cms["t_update_sd"]),
        row("HyperLogLog", "추가 add (쌍)", n, pairs["t_add"], pairs["t_add_sd"]),
        row("Reservoir Sampling", f"표본 추출 k={RESERVOIR_K:,}", n, reservoir["t_run"], reservoir["t_run_sd"]),
        row("Ground Truth", "set 삽입", half, *truth.times["set_insert"]),
        row("Ground Truth", "set 조회", n, *truth.times["set_query"]),
        row("Ground Truth", "dict 빈도 집계", n, *truth.times["dict_count"]),
        row("Ground Truth", "set 으로 고유 쌍 세기", n, *truth.times["set_unique"]),
        row("Ground Truth", "list 에 전부 저장", n, *truth.times["list_store"]),
    ]


def basic_params_row(truth, bloom, cms, hll, reservoir, top):
    """보고서 본문에서 인용하는 기본 실험의 설정값과 결과."""
    return dict(
        n_ins=truth.n_insert,
        n_neg=truth.n_negative,
        bloom_m=bloom["m"],
        bloom_k=bloom["k"],
        bloom_bits_per_item=bloom["bits_per_item"],
        bloom_fill_pct=bloom["fill_pct"],
        bloom_fp=bloom["fp"],
        cms_w=cms["w"],
        cms_d=cms["d"],
        cms_counters=cms["counters"],
        cms_bound=cms["bound"],
        cms_max_err=cms["max_err"],
        cms_exact_pct=cms["exact_pct"],
        cms_top20_match=cms["top20_match"],
        cms_us_per_query=cms["us_per_query"],
        hll_b=HLL_B,
        hll_m=hll["pairs"]["m"],
        res_k=RESERVOIR_K,
        hll_seeds=HLL_SEEDS,
        res_seeds=RESERVOIR_SEEDS,
        res_mean=truth.mean_rating + reservoir["err"],
        gt_sample_ms=1000 * truth.times["list_sample"][0],
        stream_top10_match=len(set(top) & set(truth.ranked_movies[:10])),
    )


def basic_experiment(truth):
    """이론식으로 정한 기본 파라미터로 네 알고리즘을 한 번씩 돌려 정확도·메모리·시간을 잰다."""
    save("dataset", truth.summary_rows())

    sized = BloomFilter.for_capacity(truth.n_insert, BLOOM_TARGET_FPR)
    bloom = repeated(run_bloom, truth, sized.m, sized.k)
    sized = CountMinSketch.from_error(CMS_EPS, CMS_DELTA)
    cms = repeated(run_cms, truth, sized.w, sized.d)
    hll = {target: repeated(run_hll, truth, HLL_B, target) for target in TARGET_KEYS}
    reservoir = repeated(run_reservoir, truth, RESERVOIR_K, 0)
    top = find_heavy_hitters(cms["w"], cms["d"])

    save("cms_top10", top10_rows(truth, top))
    save("cms_by_freq", error_by_frequency_rows(truth, cms["_errors"]))
    save("accuracy", accuracy_rows(truth, bloom, cms, hll, reservoir))
    save("memory", memory_rows(truth, bloom, cms, hll, reservoir))
    save("timing", timing_rows(truth, bloom, cms, hll, reservoir))
    save("basic_params", [basic_params_row(truth, bloom, cms, hll, reservoir, top)])
    log("기본 실험 완료")
