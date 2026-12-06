"""스트리밍 알고리즘 4종: Bloom Filter, Count-Min Sketch, HyperLogLog, Reservoir Sampling.

표준 라이브러리만 사용했다. python sketches.py 로 실행하면 수업 예제로 구현을 검증한다.
"""
import math
import random
import struct
from array import array
from hashlib import blake2b


def make_hasher(n, seed=0):
    """문자열을 받아 32비트 해시값 n개를 돌려주는 함수를 만든다.

    해시를 n번 계산하면 느려서, BLAKE2b 를 한 번만 계산하고 결과를 32비트씩 잘라 쓴다.
    """
    assert 1 <= n <= 16, "BLAKE2b 출력은 최대 64바이트라 32비트 해시는 16개까지"
    unpack, size, salt = struct.Struct(f"<{n}I").unpack, 4 * n, struct.pack("<Q", seed)
    return lambda item: unpack(blake2b(item.encode(), digest_size=size, salt=salt).digest())


class BloomFilter:
    """비트 m개와 해시 함수 k개."""

    def __init__(self, m, k, seed=0):
        assert m <= 1 << 32
        self.m, self.k = m, k
        self.bits = bytearray((m + 7) // 8)
        self._hash = make_hasher(k, seed)

    @classmethod
    def for_capacity(cls, n, p):
        """원소 n개를 넣었을 때 FPR 이 p 가 되는 크기로 만든다."""
        m = math.ceil(-n * math.log(p) / math.log(2) ** 2)
        return cls(m, max(1, round(m / n * math.log(2))))

    def add(self, item):
        bits, m = self.bits, self.m
        for h in self._hash(item):
            i = h % m
            bits[i >> 3] |= 1 << (i & 7)

    def __contains__(self, item):
        bits, m = self.bits, self.m
        for h in self._hash(item):
            i = h % m
            if not bits[i >> 3] >> (i & 7) & 1:
                return False  # 하나라도 0이면 확실히 없다
        return True

    def fill_ratio(self):
        """1인 비트의 비율."""
        return int.from_bytes(self.bits, "little").bit_count() / self.m

    @staticmethod
    def theory_fpr(m, k, n):
        return (1 - math.exp(-k * n / m)) ** k


class CountMinSketch:
    """카운터 d행 w열. 행마다 해시 함수를 하나씩 쓴다."""

    def __init__(self, w, d, seed=0):
        self.w, self.d, self.n = w, d, 0
        # 2차원 표를 1차원 배열에 저장한다. (행 i, 열 j) 는 i * w + j 번째 칸
        self.table = array("I", bytes(4 * w * d))
        self._hash = make_hasher(d, seed)

    @classmethod
    def from_error(cls, eps, delta):
        """허용 오차 eps, 실패 확률 delta 에 맞는 크기로 만든다."""
        return cls(math.ceil(math.e / eps), math.ceil(math.log(1 / delta)))

    def add(self, item, count=1):
        table, w, base = self.table, self.w, 0
        for h in self._hash(item):
            table[base + h % w] += count
            base += w
        self.n += count

    def estimate(self, item):
        # 충돌이 나면 값이 커지기만 하므로 가장 작은 값이 실제에 가장 가깝다
        table, w = self.table, self.w
        return min(table[i * w + h % w] for i, h in enumerate(self._hash(item)))


# 편향 보정 상수. m=4 는 수업 예제의 값이고 128 이상은 근사식을 쓴다
_ALPHA = {4: 0.532, 8: 0.626, 16: 0.673, 32: 0.697, 64: 0.709}


class HyperLogLog:
    """레지스터 2^b 개. 해시의 앞 b비트로 레지스터를 고르고, 나머지 비트의 (선행 0 개수 + 1) 을 저장한다."""

    def __init__(self, b, hash_bits=64, seed=0):
        self.b, self.m, self.rest = b, 1 << b, hash_bits - b
        self.M = bytearray(self.m)
        self._salt = struct.pack("<Q", seed)

    def add(self, item):
        self.add_hash(int.from_bytes(blake2b(item.encode(), digest_size=8, salt=self._salt).digest(), "big"))

    def add_hash(self, h):
        j = h >> self.rest
        rest = h & ((1 << self.rest) - 1)
        rho = self.rest - rest.bit_length() + 1  # 선행 0 개수 + 1
        if rho > self.M[j]:
            self.M[j] = rho

    def raw_estimate(self):
        """보정 전 추정값: alpha * m^2 / sum(2^-M[j])"""
        m = self.m
        alpha = _ALPHA[m] if m < 128 else 0.7213 / (1 + 1.079 / m)
        return alpha * m * m / sum(2.0 ** -x for x in self.M)

    def estimate(self):
        E, m, V = self.raw_estimate(), self.m, self.M.count(0)
        if E <= 2.5 * m and V:  # 작은 범위 보정
            return m * math.log(m / V)
        return E

    def fold(self):
        """레지스터 수를 절반으로 줄인 스케치를 돌려준다(b-1 로 처음부터 만든 것과 같은 결과).

        이웃한 두 레지스터를 합친다. 다음 비트가 0이던 쪽은 선행 0이 하나 늘고, 1이던 쪽은 1이 된다.
        """
        out = HyperLogLog(self.b - 1, self.b + self.rest)
        out._salt, M = self._salt, self.M
        out.M = bytearray(max(M[2 * j] + 1 if M[2 * j] else 0, 1 if M[2 * j + 1] else 0)
                          for j in range(out.m))
        return out


class FlajoletMartin:
    """비교용. 해시 끝자리 0 개수의 최댓값 R 로 2^R 을 추정값으로 쓴다."""

    def __init__(self, seed=0):
        self.R, self._salt = 0, struct.pack("<Q", seed)

    def add(self, item):
        h = int.from_bytes(blake2b(item.encode(), digest_size=8, salt=self._salt).digest(), "big")
        self.R = max(self.R, (h & -h).bit_length() - 1 if h else 64)

    def estimate(self):
        return 2 ** self.R


def reservoir_sample(stream, k, rng=random):
    """스트림에서 표본 k개를 뽑는다. 끝났을 때 모든 원소가 같은 확률로 남는다."""
    reservoir = []
    for i, item in enumerate(stream):
        if i < k:
            reservoir.append(item)
        else:
            j = rng.randrange(i + 1)  # j < k 일 확률이 k/(i+1)
            if j < k:
                reservoir[j] = item
    return reservoir


def self_test():
    # Bloom: 수업 손계산 예제 (m=10, k=2, h1=x%10, h2=(십의 자리+일의 자리)%10, 삽입 12·23·34)
    bf = BloomFilter(10, 2)
    bf._hash = lambda x: (x % 10, (x // 10 + x % 10) % 10)
    for x in (12, 23, 34):
        bf.add(x)
    assert {i for i in range(10) if bf.bits[i >> 3] >> (i & 7) & 1} == {2, 3, 4, 5, 7}
    assert 11 not in bf and all(x in bf for x in (13, 22, 32, 43))  # 11 은 확실히 없음, 나머지는 FP
    # Bloom: FN 은 없고, FPR 은 이론값 근처
    n = 20_000
    bf = BloomFilter.for_capacity(n, 0.01)
    for i in range(n):
        bf.add(f"in{i}")
    assert all(f"in{i}" in bf for i in range(n)), "False Negative 발생"
    fpr = sum(f"out{i}" in bf for i in range(50_000)) / 50_000
    assert 0.007 < fpr < 0.013, fpr
    assert abs(fpr - bf.fill_ratio() ** bf.k) < 0.003

    # CMS: 과대추정만, 각 행의 합 = 입력 건수(수업 검산법), 폭이 충분하면 정확
    rng = random.Random(0)
    data = [f"k{int(rng.paretovariate(1.2))}" for _ in range(30_000)]
    truth = {}
    for x in data:
        truth[x] = truth.get(x, 0) + 1
    cms = CountMinSketch(64, 4)
    for x in data:
        cms.add(x)
    assert all(cms.estimate(x) >= c for x, c in truth.items()), "과소추정 발생"
    assert all(sum(cms.table[i * 64:(i + 1) * 64]) == len(data) for i in range(4))
    big = CountMinSketch(1 << 20, 4)
    for x in data:
        big.add(x)
    assert all(big.estimate(x) == c for x, c in truth.items())
    c = CountMinSketch.from_error(0.01, 0.01)
    assert (c.w, c.d) == (272, 5)  # 수업 계산 예와 같은 값

    # HLL: 수업 실습 예제 (8비트 해시 = 앞 2비트 레지스터 번호 + 뒤 6비트)
    H = dict(A=0b01101101, B=0b11011010, C=0b00010110, D=0b10110001,
             E=0b01001110, F=0b11100111, G=0b00101011, H=0b10111000)
    hll = HyperLogLog(2, hash_bits=8)
    for x in "ABA":
        hll.add_hash(H[x])
    assert list(hll.M) == [0, 1, 0, 2]
    assert abs(hll.raw_estimate() - 3.10) < 0.01 and abs(hll.estimate() - 2.77) < 0.01  # 작은 범위 보정
    for x in "CDBEAFCGH":
        hll.add_hash(H[x])
    assert list(hll.M) == [2, 3, 1, 2] and abs(hll.raw_estimate() - 7.57) < 0.01  # 실제 8명
    hll.add_hash(0b10000101)  # 새 사용자 I: j=2, ρ=4
    assert list(hll.M) == [2, 3, 4, 2] and abs(hll.raw_estimate() - 12.38) < 0.01
    z = HyperLogLog(2, hash_bits=8)
    z.add_hash(0b01000000)
    assert z.M[1] == 7  # 뒤 6비트가 모두 0이면 ρ = 7
    # HLL: 64비트 해시에서 오차가 표준 오차의 3배 이내, 중복은 영향 없음, fold = 직접 만든 것
    h11, h10 = HyperLogLog(11, seed=7), HyperLogLog(10, seed=7)
    for i in range(100_000):
        h11.add(f"u{i}")
        h10.add(f"u{i}")
    assert abs(h11.estimate() / 100_000 - 1) < 3 * 1.04 / math.sqrt(h11.m)
    before = bytes(h11.M)
    for i in range(1000):
        h11.add(f"u{i}")
    assert bytes(h11.M) == before
    assert h11.fold().M == h10.M

    # Reservoir: k=2, n=4 를 여러 번 → 원소마다 뽑힐 확률 ≈ k/n = 0.5
    rng, hits, T = random.Random(1), [0] * 4, 20_000
    for _ in range(T):
        s = reservoir_sample(range(4), 2, rng)
        assert len(s) == 2
        for x in s:
            hits[x] += 1
    assert all(abs(h / T - 0.5) < 0.02 for h in hits), hits
    assert reservoir_sample(range(3), 5, rng) == [0, 1, 2]  # 스트림이 k보다 짧으면 전부
    print("자체 검증 통과: Bloom / Count-Min Sketch / HyperLogLog / Reservoir")


if __name__ == "__main__":
    self_test()
