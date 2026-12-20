"""Train-seen vs held-out corruption types (BRIEF §5). Names are group-qualified: 'vision:<kind>', 'kin:<kind>',
'conflict:<group>'. The held-out set must never be loaded in train or val mode (EpisodeDataset raises).

STATUS: PROPOSED (BRIEF §5 example split). The calibration-offset assignment is still open; until decided it is
treated as held-out, so it cannot leak into training by accident."""
VISION_KINDS = ("blackout", "occlusion", "freeze", "blur", "noise")
KIN_KINDS = ("dropout", "freeze", "bias_drift", "noise", "spikes", "calibration_offset", "desync")

TRAIN_SEEN = {"vision:blackout", "vision:noise", "vision:blur", "kin:dropout", "kin:noise", "kin:spikes"}
HELD_OUT = {"vision:freeze", "vision:occlusion", "kin:freeze", "kin:bias_drift", "kin:calibration_offset", "kin:desync",
            "conflict:vision", "conflict:kin"}

assert not TRAIN_SEEN & HELD_OUT
assert TRAIN_SEEN | HELD_OUT == {f"vision:{k}" for k in VISION_KINDS} | {f"kin:{k}" for k in KIN_KINDS} | {"conflict:vision", "conflict:kin"}


class HeldOutLeak(RuntimeError):
    pass


def check_allowed(names, split):
    """Raise HeldOutLeak if any held-out corruption is requested for the train or val split."""
    if split in ("train", "val"):
        bad = sorted(set(names) & HELD_OUT)
        if bad: raise HeldOutLeak(f"held-out corruption(s) {bad} requested for split '{split}'")
    unknown = sorted(set(names) - TRAIN_SEEN - HELD_OUT)
    if unknown: raise ValueError(f"unknown corruption name(s) {unknown}")
