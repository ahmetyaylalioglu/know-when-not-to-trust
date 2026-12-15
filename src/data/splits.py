"""Split by seed (BRIEF §4.3): train 60 / val 20 / test 20. Every episode of one demo seed (nominal and its
failures) lands in the same split. Deterministic: a hash of the seed, no rng state.
Splitting by the scene seed (not the demo id) also keeps together the few demos that share a seed (24 seeds in the
1,000 official demos), i.e. identical initial scenes never cross splits. check_no_cross_split() asserts this."""
import hashlib


def split_of(seed: int) -> str:
    h = int(hashlib.sha256(f"yzm5110-{int(seed)}".encode()).hexdigest(), 16) % 100
    return "train" if h < 60 else ("val" if h < 80 else "test")


def check_no_cross_split(df):
    """df has columns demo_id, seed. Raises if a demo or a seed appears in more than one split."""
    sp = df["seed"].map(split_of)
    for key in ("demo_id", "seed"):
        n = int((sp.groupby(df[key]).nunique() > 1).sum())
        if n: raise AssertionError(f"{n} {key} values span more than one split")
    return sp.value_counts().to_dict()
