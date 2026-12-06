"""MovieLens 1M 평점 로그를 스트림으로 읽는 함수와, 비교 기준이 되는 정답(Ground Truth)."""
import random
import statistics
import sys
import time
from itertools import islice
from pathlib import Path

DATA_DIR = Path("data/ml-1m")
RATINGS_FILE = DATA_DIR / "ratings.dat"
REPEAT = 3  # 시간 측정 반복 횟수


def stream():
    """ratings.dat 를 한 줄씩 읽어 (userId, movieId, rating) 을 내보낸다."""
    with open(RATINGS_FILE, encoding="latin-1") as f:
        for line in f:
            user, movie, rating, _ = line.split("::")
            yield user, movie, int(rating)


def pair_key(user, movie):
    return user + ":" + movie


# HyperLogLog 로 세는 세 가지 대상과, 레코드에서 키를 만드는 함수
TARGET_KEYS = {
    "users": lambda user, movie: user,
    "movies": lambda user, movie: movie,
    "pairs": pair_key,
}


def timed(fn):
    """fn 을 REPEAT 번 실행하고 (마지막 결과, 평균 시간, 표준편차) 를 돌려준다."""
    times = []
    for _ in range(REPEAT):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, statistics.mean(times), statistics.pstdev(times)


def deep_size(obj):
    """컨테이너와 그 안에 든 객체의 크기 합(바이트)."""
    size = sys.getsizeof(obj)
    if isinstance(obj, dict):
        size += sum(deep_size(k) + deep_size(v) for k, v in obj.items())
    elif isinstance(obj, (list, tuple, set)):
        size += sum(map(deep_size, obj))
    return size


class GroundTruth:
    """스트림 전체를 메모리에 저장해서 구한 정답.

    times 에는 각 작업에 걸린 (평균 시간, 표준편차) 를 남겨서 처리 시간 비교에 쓴다.
    """

    def __init__(self):
        self.times = {}
        self.n = self._timed("read", lambda: sum(1 for _ in stream()))
        assert self.n >= 100_000
        # Bloom Filter 실험: 앞 절반만 넣고 전체를 조회한다
        self.n_insert = self.n // 2

        self.seen = self._timed("set_insert", self._insert_pairs)
        self.member = self._timed("set_query", self._query_pairs)
        self.n_negative = self.n - sum(self.member)

        self.movie_counts = self._timed("dict_count", self._count_movies)
        self.ranked_movies = sorted(self.movie_counts, key=self.movie_counts.get, reverse=True)
        self.top20_movies = set(self.ranked_movies[:20])

        self.unique = {target: set() for target in TARGET_KEYS}
        self.unique["pairs"] = self._timed("set_unique", lambda: {pair_key(u, m) for u, m, _ in stream()})
        for user, movie, _ in stream():
            self.unique["users"].add(user)
            self.unique["movies"].add(movie)
        self.cardinality = {target: len(keys) for target, keys in self.unique.items()}

        # 전체 데이터에서 표본을 뽑으려면 레코드를 전부 저장해야 한다
        self.records = self._timed("list_store", lambda: list(stream()))
        self._timed("list_sample", lambda: random.Random(0).sample(self.records, 10_000))
        ratings = [rating for _, _, rating in self.records]
        self.mean_rating = statistics.mean(ratings)
        self.sd_rating = statistics.pstdev(ratings)
        self.rating_dist = [ratings.count(r) / self.n for r in range(1, 6)]

        self.memory = {
            "bloom": deep_size(self.seen),
            "cms": deep_size(self.movie_counts),
            "reservoir": deep_size(self.records),
        }
        for target, keys in self.unique.items():
            self.memory[target] = deep_size(keys)

    def _timed(self, name, fn):
        result, mean, sd = timed(fn)
        self.times[name] = (mean, sd)
        return result

    def _insert_pairs(self):
        seen = set()
        for user, movie, _ in islice(stream(), self.n_insert):
            seen.add(pair_key(user, movie))
        return seen

    def _query_pairs(self):
        return bytearray(pair_key(user, movie) in self.seen for user, movie, _ in stream())

    def _count_movies(self):
        counts = {}
        for _, movie, _ in stream():
            counts[movie] = counts.get(movie, 0) + 1
        return counts

    def summary_rows(self):
        """보고서의 데이터셋 설명에 쓰는 요약."""
        counts = sorted(self.movie_counts.values(), reverse=True)
        top10_share = 100 * sum(counts[:len(counts) // 10]) / self.n
        return [
            dict(항목="레코드 수 N", 값=self.n),
            dict(항목="고유 사용자 수", 값=self.cardinality["users"]),
            dict(항목="고유 영화 수", 값=self.cardinality["movies"]),
            dict(항목="고유 (사용자, 영화) 쌍 수", 값=self.cardinality["pairs"]),
            dict(항목="파일 크기(MB)", 값=round(RATINGS_FILE.stat().st_size / 1e6, 1)),
            dict(항목="평균 평점", 값=round(self.mean_rating, 4)),
            dict(항목="평점 표준편차", 값=round(self.sd_rating, 4)),
            dict(항목="영화별 평점 수: 최대", 값=counts[0]),
            dict(항목="영화별 평점 수: 중앙값", 값=statistics.median(counts)),
            dict(항목="영화별 평점 수: 최소", 값=counts[-1]),
            dict(항목="상위 10% 영화가 차지하는 평점 비율(%)", 값=round(top10_share, 1)),
        ]
