"""Split by seed (BRIEF §4.3): train 60 / val 20 / test 20. Every episode of one demo seed (nominal and its
failures) lands in the same split. Deterministic: a hash of the seed, no rng state.
Splitting by the scene seed (not the demo id) also keeps together the demos that share a seed: in the 1,000 official
demos 312 seeds appear twice with IDENTICAL actions (688 unique demos), so their nominal replays are identical files.
They never cross splits (check_no_cross_split asserts this); dedupe_nominal() keeps one nominal per seed. Failures
replayed from a duplicate demo differ (other failure type and rng), so they are kept."""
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


def dedupe_nominal(df):
    """Drop repeated nominal episodes of the same seed (identical replays); keep the first."""
    nom = df["failure_type"] == "nominal"
    dup = nom & df.duplicated(subset=["seed", "failure_type"], keep="first")
    return df[~dup].reset_index(drop=True)
