"""Split by seed (BRIEF §4.3): train 60 / val 20 / test 20. Every episode of one demo seed (nominal and its
failures) lands in the same split. Deterministic: a hash of the seed, no rng state."""
import hashlib


def split_of(seed: int) -> str:
    h = int(hashlib.sha256(f"yzm5110-{int(seed)}".encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else ("val" if h < 80 else "test")
