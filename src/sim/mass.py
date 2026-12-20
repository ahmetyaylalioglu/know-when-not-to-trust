"""Peg mass scaling for the "visually identical, physically different parts" question (docs/DECISIONS.md, 20 Dec).
Same geometry and visual material; only the peg's mass (and inertia, by the same factor) change. Applied right after
every reset, before the replay, through the injector's after_reset hook, so it composes with any failure injector.
The base mass is read once per rigid body and remembered, so scaling never compounds over episodes."""
_BASE = {}


def scale_peg_mass(u, s):
    for b in u.peg._bodies:
        key = id(b)
        if key not in _BASE: _BASE[key] = (float(b.mass), b.inertia.copy())
        m0, i0 = _BASE[key]
        b.set_mass(m0 * s)
        b.set_inertia(i0 * s)
    return m0, m0 * s


def with_mass(inj, s):
    """Wrap an injector so that after_reset also scales the peg mass by s; records it in inj.info."""
    if s == 1.0: return inj
    orig = inj.after_reset
    def after_reset(u):
        m0, m = scale_peg_mass(u, s)
        inj.info.update(mass_scale=s, peg_mass_kg=round(m, 4), peg_mass_base_kg=round(m0, 4))
        orig(u)
    inj.after_reset = after_reset
    return inj
