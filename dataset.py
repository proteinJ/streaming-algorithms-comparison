"""MovieLens 1M 평점 로그를 스트림으로 읽는 함수."""
from pathlib import Path

DATA_DIR = Path("data/ml-1m")
RATINGS_FILE = DATA_DIR / "ratings.dat"


def stream():
    """ratings.dat 를 한 줄씩 읽어 (userId, movieId, rating) 을 내보낸다."""
    with open(RATINGS_FILE, encoding="latin-1") as f:
        for line in f:
            user, movie, rating, _ = line.split("::")
            yield user, movie, int(rating)


def pair_key(user, movie):
    return user + ":" + movie
