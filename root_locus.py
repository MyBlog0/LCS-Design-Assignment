"""Root-locus plotting and classical feature calculations for Compensator Design Lab."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment, root as solve_root

LOCUS_COLOR = "#1769aa"  # K > 0 branches (one colour per locus).
NEG_COLOR = "#C05A24"    # K < 0 (complementary) branches.


def _trim(p):
    p = np.asarray(p, dtype=float).ravel()
    p = np.trim_zeros(p, "f")
    return p if p.size else np.array([0.0])


def _roots_at_gain(num, den, gain):
    return np.roots(np.polyadd(_trim(den), gain * _trim(num)))


def _track(num, den, gains):
    """Track closed-loop roots between adjacent gains using minimum-distance assignment."""
    roots0 = np.asarray(np.roots(_trim(den)), dtype=complex)
    roots0 = roots0[np.lexsort((roots0.imag, roots0.real))]
    paths = np.empty((len(roots0), len(gains)), dtype=complex)
    paths[:, 0] = roots0
    previous = roots0
    for j, k in enumerate(gains[1:], start=1):
        current = _roots_at_gain(num, den, k)
        cost = np.abs(previous[:, None] - current[None, :])
        rows, cols = linear_sum_assignment(cost)
        ordered = np.empty_like(previous)
        ordered[rows] = current[cols]
        paths[:, j] = ordered
        previous = ordered
    return paths


def _angle_deg(v):
    return float(np.degrees(np.angle(v)))


def _departure_angles(poles, zeros, offset=180.0):
    out = []
    for i, pole in enumerate(poles):
        if abs(pole.imag) < 1e-7:
            continue
        zsum = sum(_angle_deg(pole - z) for z in zeros)
        psum = sum(_angle_deg(pole - p) for j, p in enumerate(poles) if j != i)
        out.append((pole, (offset + zsum - psum) % 360.0))
    return out


def _arrival_angles(poles, zeros, offset=180.0):
    out = []
    for i, zero in enumerate(zeros):
        if abs(zero.imag) < 1e-7:
            continue
        zsum = sum(_angle_deg(zero - z) for j, z in enumerate(zeros) if j != i)
        psum = sum(_angle_deg(zero - p) for p in poles)
        out.append((zero, (offset - zsum + psum) % 360.0))
    return out


def _break_points(num, den, gain_sign=1):
    # dK/ds = 0 for K(s) = -D(s)/N(s).
    numerator = np.polysub(np.polymul(np.polyder(den), num),
                           np.polymul(den, np.polyder(num)))
    candidates = np.roots(_trim(numerator)) if len(_trim(numerator)) > 1 else []
    valid = []
    for s in candidates:
        if abs(s.imag) > 1e-6:
            continue
        sv = float(s.real)
        nv, dv = np.polyval(num, sv), np.polyval(den, sv)
        if abs(nv) < 1e-10:
            continue
        kval = -dv / nv
        if np.isfinite(kval) and kval * gain_sign > 1e-8:
            valid.append((sv, float(kval)))
    return valid


def _jw_crossings(num, den, paths, gains, sign=1):
    """Find positive-frequency imaginary-axis crossings; refine sampled brackets numerically."""
    guesses = []
    for branch in paths:
        for j in range(len(gains) - 1):
            a, b = branch[j], branch[j + 1]
            if a.real == 0 or a.real * b.real < 0:
                frac = 0.0 if a.real == 0 else abs(a.real) / (abs(a.real) + abs(b.real))
                pole_guess = a + frac * (b - a)
                gain_guess = gains[j] + frac * (gains[j + 1] - gains[j])
                if pole_guess.imag > 1e-5:
                    guesses.append((float(pole_guess.imag), float(gain_guess)))
    unique = []
    for w0, k0 in sorted(guesses):
        if unique and abs(w0 - unique[-1][0]) < 1e-2 and abs(k0 - unique[-1][1]) < 1e-1:
            continue
        # Solve Re[D(jw)+K*N(jw)] = Im[...] = 0 for (w, K).
        def equations(v):
            w, k = v
            value = np.polyval(den, 1j * w) + k * np.polyval(num, 1j * w)
            return [value.real, value.imag]
        refined = solve_root(equations, [w0, k0])
        if refined.success and refined.x[0] > 0 and refined.x[1] * sign > 0:
            unique.append((float(refined.x[0]), float(refined.x[1])))
        else:
            unique.append((w0, k0))
    return unique


def _real_axis_segments(poles, zeros, xmin, xmax, negative=False):
    points = sorted([float(p.real) for p in poles if abs(p.imag) < 1e-6] +
                    [float(z.real) for z in zeros if abs(z.imag) < 1e-6])
    bounds = [xmin] + points + [xmax]
    segments = []
    for left, right in zip(bounds[:-1], bounds[1:]):
        if right - left < 1e-7:
            continue
        mid = (left + right) / 2
        count = sum(p.real > mid and abs(p.imag) < 1e-6 for p in poles) + \
                sum(z.real > mid and abs(z.imag) < 1e-6 for z in zeros)
        if (count % 2 == 0) if negative else (count % 2 == 1):
            segments.append((left, right))
    return segments


def _origin_gain(num, den):
    """Gain K at which a closed-loop root sits at s = 0 (None if impossible)."""
    n0, d0 = np.polyval(num, 0.0), np.polyval(den, 0.0)
    return None if abs(n0) < 1e-12 or abs(d0) < 1e-12 else float(-d0 / n0)


def _stable_text(paths, gains, sign, crit):
    """Gain interval (starting at K=0) over which every closed-loop pole has Re < 0."""
    stable = np.all(paths.real < -1e-9, axis=0)
    if not stable.any():
        return "No stable gain in the plotted range"
    a = int(stable.argmax())
    b = a
    while b + 1 < len(stable) and stable[b + 1]:
        b += 1
    lo, hi = (0.0 if a <= 1 else abs(gains[a])), abs(gains[b])
    snap = lambda v: next((c for c in crit if abs(c - v) / max(v, 1e-12) < 0.08), v)
    hi = snap(hi); lo = snap(lo) if lo else 0.0
    open_end = b == len(stable) - 1
    if sign > 0:
        return f"Stable for {lo:.4g} < K" + ("" if open_end else f" < {hi:.4g}") + (" (no limit in plotted range)" if open_end else "")
    return (f"Stable for K > −{hi:.4g}" if open_end else f"Stable for −{hi:.4g} < K < " + (f"−{lo:.4g}" if lo else "0")) + \
           (" (no limit in plotted range)" if open_end else "")


def _features(num, den, poles, zeros, paths, gains, sign):
    n, m, q = len(poles), len(zeros), len(poles) - len(zeros)
    asym = None
    if q > 0:
        centroid = (np.sum(poles) - np.sum(zeros)) / q
        angles = [((2 * k + 1) * 180.0 / q) if sign > 0 else (360.0 * k / q) for k in range(q)]
        asym = (float(centroid.real), angles)
    off = 180.0 if sign > 0 else 0.0
    jw = _jw_crossings(num, den, paths, gains, sign=sign)
    og = _origin_gain(num, den)
    og = og if (og is not None and og * sign > 0) else None
    crit = sorted([k for _, k in jw] + ([abs(og)] if og else []))
    return {"asymptotes": asym,
            "breakpoints": _break_points(num, den, gain_sign=sign),
            "departures": _departure_angles(poles, zeros, off),
            "arrivals": _arrival_angles(poles, zeros, off),
            "jw_crossings": jw, "origin_gain": og,
            "stable_text": _stable_text(paths, gains, sign, crit)}


def plot_root_locus(num, den, title="Root Locus", k_max=1e4, include_negative=False,
                    view=None, k_design=None):
    """Return (figure, summary).

    view: "positive" (K = 0 → +kmax), "negative" (K = 0 → −kmax) or "both".
    Defaults to "both" when include_negative else "positive".
    k_design: the actual loop gain of the design; its closed-loop poles are marked on
    whichever locus (K>0 or K<0) it belongs to.
    """
    num, den = _trim(num), _trim(den)
    view = view or ("both" if include_negative else "positive")
    signs = {"positive": [1], "negative": [-1], "both": [1, -1]}[view]
    poles, zeros = np.roots(den), np.roots(num) if len(num) > 1 else np.array([], dtype=complex)
    n, m = len(poles), len(zeros)
    if n == 0:
        raise ValueError("The open-loop denominator must have at least one pole.")

    k_max = max(float(k_max), 1e-3)
    gains_pos = np.r_[0.0, np.geomspace(max(k_max * 1e-7, 1e-7), k_max, 650)]
    gains = {sg: sg * gains_pos for sg in signs}
    paths = {sg: _track(num, den, gains[sg]) for sg in signs}
    color = {1: LOCUS_COLOR, -1: NEG_COLOR}

    fig, ax = plt.subplots(figsize=(10, 6))
    for sg in signs:
        for bi, branch in enumerate(paths[sg]):
            ax.plot(branch.real, branch.imag, color=color[sg], lw=2.2 if sg > 0 else 2.6,
                    ls="-" if sg > 0 else (0, (1.5, 2.0)), alpha=1.0, zorder=5 if sg < 0 else 4,
                    label=("Root locus, K > 0" if sg > 0 else "Root locus, K < 0") if bi == 0 else None)
            idx = int(0.58 * (len(branch) - 1))
            if idx + 2 < len(branch):
                ax.annotate("", xy=(branch[idx + 2].real, branch[idx + 2].imag),
                            xytext=(branch[idx].real, branch[idx].imag),
                            arrowprops=dict(arrowstyle="->", color=color[sg], lw=1.7))

    # Design poles (actual compensated loop) on the correct locus.
    design_pts = None
    if k_design is not None and np.sign(k_design) in signs:
        design_pts = _roots_at_gain(num, den, float(k_design))

    # Axis limits: K>0 view unchanged; views with K<0 ignore far-away asymptotic tails.
    anchors = np.r_[poles, zeros]
    pts = np.concatenate([paths[sg].ravel() for sg in signs])
    if True:
        R = 2.5 * max(np.ptp(anchors.real), np.ptp(anchors.imag), 2.0)
        pts = pts[np.abs(pts - anchors.mean()) <= R]
    if design_pts is not None:
        pts = np.r_[pts, design_pts]
    all_re = np.r_[pts.real, poles.real, zeros.real if len(zeros) else []]
    all_im = np.r_[pts.imag, poles.imag, zeros.imag if len(zeros) else []]
    span = max(np.ptp(all_re), np.ptp(all_im), 2.0)
    xmargin = max(0.5, 0.14 * max(np.ptp(all_re), 2.0))
    ymargin = max(0.5, 0.14 * max(np.ptp(all_im), 2.0))
    xmin, xmax = min(all_re.min(), -0.5) - xmargin, max(all_re.max(), 0.5) + xmargin
    ymin, ymax = min(all_im.min(), -0.5) - ymargin, max(all_im.max(), 0.5) + ymargin

    # Real-axis portions of each locus.
    for sg in signs:
        for seg_i, (left, right) in enumerate(_real_axis_segments(poles, zeros, xmin, xmax, negative=sg < 0)):
            off = 0.0 if sg > 0 else -0.0
            ax.plot([left, right], [off, off], color="#16a085" if sg > 0 else NEG_COLOR,
                    lw=3, ls="-" if sg > 0 else ":", alpha=0.25, solid_capstyle="butt",
                    label=(f"{'K > 0' if sg > 0 else 'K < 0'} real-axis segment") if seg_i == 0 else None)

    # Poles and zeros.
    ax.scatter(poles.real, poles.imag, marker="x", s=105, linewidths=2.5,
               color="#d62728", zorder=6, label="Open-loop poles")
    if len(zeros):
        ax.scatter(zeros.real, zeros.imag, marker="o", s=105, facecolors="none",
                   edgecolors="#9467bd", linewidths=2.2, zorder=6, label="Open-loop zeros")
    for i, p in enumerate(poles, 1):
        ax.annotate(f"p{i} = {p.real:.3g}{p.imag:+.3g}j", (p.real, p.imag),
                    xytext=(7, 8 + 12 * (i - 1)), textcoords="offset points",
                    fontsize=8, color="#a51c30")
    for i, z in enumerate(zeros, 1):
        ax.annotate(f"z{i} = {z.real:.3g}{z.imag:+.3g}j", (z.real, z.imag),
                    xytext=(7, -15), textcoords="offset points", fontsize=8, color="#6f42a5")
    if design_pts is not None:
        ax.scatter(design_pts.real, design_pts.imag, marker="o", s=70, color="#2e9e6b",
                   edgecolors="white", linewidths=1.2, zorder=10,
                   label=f"Design poles (K = {k_design:.4g})")

    # Per-sign construction features.
    feats = {sg: _features(num, den, poles, zeros, paths[sg], gains[sg], sg) for sg in signs}
    for sg in signs:
        f, c_asym = feats[sg], ("#e67e22" if sg > 0 else "#8d5a2b")
        if f["asymptotes"]:
            centroid, angles = f["asymptotes"]
            for ai, angle in enumerate(angles):
                rad = np.radians(angle)
                ax.plot([centroid, centroid + 0.9 * span * np.cos(rad)], [0, 0.9 * span * np.sin(rad)],
                        ls="--" if sg > 0 else "-.", lw=1.0, color=c_asym, alpha=0.55, zorder=2)
            ax.scatter([centroid], [0], marker="D", s=55, color=c_asym, zorder=7,
                       label="Asymptote centroid" if sg == signs[0] else None)
            ax.annotate(f"σ = {centroid:.3g}", (centroid, 0), xytext=(4, 12),
                        textcoords="offset points", color=c_asym, fontsize=9)
        for bi, (sbr, kval) in enumerate(f["breakpoints"]):
            ax.scatter([sbr], [0], marker="*", s=180, color="#f1c40f", edgecolors="#7d6608", zorder=8,
                       label="Breakaway / entry" if (sg == signs[0] and bi == 0) else None)
            ax.annotate(f"s={sbr:.3g}\nK={kval:.3g}", (sbr, 0), xytext=(5, 18),
                        textcoords="offset points", fontsize=8, color="#8a6d00")
        for p, angle in f["departures"]:
            ax.annotate(f"φdp={angle:.1f}°", (p.real, p.imag), xytext=(9, -20),
                        textcoords="offset points", fontsize=8, color="#008c95")
        for z, angle in f["arrivals"]:
            ax.annotate(f"φaz={angle:.1f}°", (z.real, z.imag), xytext=(9, 10),
                        textcoords="offset points", fontsize=8, color="#008c95")
        for ci, (w, kval) in enumerate(f["jw_crossings"]):
            ax.scatter([0, 0], [w, -w], marker="s", s=65, color="#ff7f0e", edgecolors="#7f3b08", zorder=9,
                       label="jω-axis crossing" if (sg == signs[0] and ci == 0) else None)
            ax.annotate(f"±j{w:.3g}\nKx≈{sg * kval:.3g}", (0, w), xytext=(8, 7),
                        textcoords="offset points", fontsize=8, color="#b45309")
        if f["origin_gain"] is not None:
            ax.scatter([0], [0], marker="s", s=65, color="#ff7f0e", edgecolors="#7f3b08", zorder=9)
            ax.annotate(f"s=0 at K={sg * f['origin_gain']:.3g}", (0, 0), xytext=(8, -26),
                        textcoords="offset points", fontsize=8, color="#b45309")

    ax.axhline(0, color="#94a3b8", lw=0.8, zorder=1)
    ax.axvline(0, color="#94a3b8", lw=0.8, ls=":", zorder=1)
    ax.set_xlim(xmin, xmax); ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Real axis, σ (1/s)"); ax.set_ylabel("Imaginary axis, jω (rad/s)")
    ax.set_title(title, fontsize=14, weight="bold")
    ax.grid(True, ls=":", alpha=0.55)
    ax.set_aspect("auto")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()

    primary = signs[0]
    summary = {
        "poles": poles, "zeros": zeros, "view": view, "by_sign": feats,
        "positive_gain_range": (0.0, k_max),
        "negative_gain_included": -1 in signs,
    }
    summary.update(feats[primary])
    return fig, summary
