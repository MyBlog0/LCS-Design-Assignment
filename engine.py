"""Compensator design engine (D5.11-D5.16). Pure numpy/scipy/sympy, no UI."""
import numpy as np, sympy as sp
from scipy import signal
from scipy.optimize import minimize_scalar
from sympy.parsing.sympy_parser import (parse_expr, standard_transformations,
                                        implicit_multiplication_application, convert_xor)

TOL = 0.05  # settling band (book answers match 5%)
S = sp.Symbol("s")
_TR = standard_transformations + (implicit_multiplication_application, convert_xor)
PRESETS = {"(a)": ("1/(s*(s+2))", 2.0),
           "(b)": ("1/(s*(s+2)*(s+4))", 5.2),
           "(c)": ("(s+8)/((s+1)*(s+2)*(s+6))", 1.64)}
BOOK = {("(a)", "PI"): 0.37, ("(b)", "PI"): 0.251, ("(c)", "PI"): 0.98,
        ("(a)", "Lag"): 0.392, ("(b)", "Lag"): 0.267, ("(c)", "Lag"): 0.995,
        ("(a)", "Lead"): 2.32, ("(b)", "Lead"): 2.36, ("(c)", "Lead"): 2.03,
        ("(a)", "Rate feedback"): 0.50, ("(b)", "Rate feedback"): 0.50, ("(c)", "Rate feedback"): 0.453}
DESIGNS = ["PI", "PD", "PID", "Lead", "Lag", "Lead-Lag", "Rate feedback"]


def parse_tf(expr):
    e = sp.together(parse_expr(expr, local_dict={"s": S}, transformations=_TR))
    n, d = sp.fraction(e)
    co = lambda p: np.array([float(c) for c in sp.Poly(sp.expand(p), S).all_coeffs()])
    return co(n), co(d)


def trim(p):
    p = np.trim_zeros(np.atleast_1d(np.asarray(p, float)), "f")
    return p if p.size else np.zeros(1)


def _tz(p):
    tol, n = 1e-9 * np.abs(p).max(), 0
    for c in p[::-1]:
        if abs(c) <= tol: n += 1
        else: break
    return n


def err_consts(N, D):
    """(K0, K1) of open loop N/D (unity-equivalent)."""
    N, D = trim(N), trim(D)
    m, k = _tz(N), _tz(D)
    c = N[:len(N) - m][-1] / D[:len(D) - k][-1]
    net = k - m
    if net < 0: return 0.0, 0.0
    if net == 0: return c, 0.0
    if net == 1: return np.inf, c
    return np.inf, np.inf


def step_info(N, D, tol=None):
    tol = tol or TOL
    poles = np.roots(D)
    if poles.real.max() >= -1e-9: return None, None, None, np.nan
    T = float(np.clip(12 / -poles.real.max(), 5, 3000))
    t, y = signal.step(signal.TransferFunction(N, D), T=np.linspace(0, T, 20000))
    yf = np.polyval(N, 0) / np.polyval(D, 0)
    out = np.where(np.abs(y - yf) > tol * max(abs(yf), 1e-12))[0]
    ts = 0.0 if out.size == 0 else (t[out[-1] + 1] if out[-1] + 1 < len(t) else np.nan)
    return t, y, yf, ts


def _fac(roots):
    out, used, r = [], set(), list(roots)
    for i, x in enumerate(r):
        if i in used: continue
        if abs(x) < 1e-9: out.append("s")
        elif abs(x.imag) < 1e-4: out.append(f"(s{-x.real:+.4g})")
        else:
            j = next((j for j in range(i + 1, len(r)) if j not in used and abs(r[j] - x.conjugate()) < 1e-6), None)
            if j is not None: used.add(j)
            out.append(f"(s²{-2 * x.real:+.4g}s{abs(x) ** 2:+.4g})")
    return "".join(out)


def tf_str(N, D):
    N, D = trim(N), trim(D)
    num, den = _fac(np.roots(N)), _fac(np.roots(D))
    k = N[0] / D[0]
    return f"{k:.4g}·{num or '1'}" + (f" / {den}" if den else "")


def fmt_poles(p):
    out, used = [], set()
    p = sorted(p, key=lambda z: (z.real, -z.imag))
    for i, x in enumerate(p):
        if i in used: continue
        if abs(x.imag) < 1e-4: out.append(f"{x.real:.3f}")
        else:
            for j in range(i + 1, len(p)):
                if j not in used and abs(p[j] - x.conjugate()) < 1e-6: used.add(j)
            out.append(f"{x.real:.3f}±j{abs(x.imag):.3f}")
    return ", ".join(out)


def optimize(dcl_fn, lo=1e-3, hi=50, n=800):
    """Parameter minimising the largest closed-loop pole real part (max relative stability)."""
    g = np.geomspace(lo, hi, n)
    f = lambda p: np.roots(dcl_fn(p)).real.max()
    v = np.array([f(p) for p in g]); i = int(v.argmin())
    r = minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, n - 1)]),
                        method="bounded", options={"xatol": 1e-10})
    return (r.x if r.fun <= v[i] else g[i]), (g, v)


def cl(Np, Dp, Nc, Dc):
    return np.polyadd(np.polymul(Dc, Dp), np.polymul(Nc, Np))


def _case(label, Nl, Dl, Dcl, K, par, gc, sweep=None):
    Ko, K1 = err_consts(Nl, Dl)
    t, y, yf, ts = step_info(Nl, Dcl)
    Nz = trim(Nl)
    return dict(label=label, K=K, par=par, gc=gc, poles=np.roots(Dcl),
                zeros=np.roots(Nz) if len(Nz) > 1 else np.array([]),
                Ko=Ko, K1=K1, ts=ts, t=t, y=y, yf=yf, sweep=sweep,
                rl_num=None, rl_den=None)


def _cascade(label, Np, Dp, Nc, Dc, K, par, sweep=None):
    Nl, Dl = np.polymul(Nc, Np), np.polymul(Dc, Dp)
    case = _case(label, Nl, Dl, np.polyadd(Dl, Nl), K, par, tf_str(Nc, Dc), sweep)
    # Factor the scalar gain out so the root locus varies K from zero upward.
    case["rl_num"] = np.asarray(Nl, dtype=float) / float(K)
    case["rl_den"] = np.asarray(Dl, dtype=float)
    return case


def _rate(label, Np, Dp, K, A, sweep=None):
    KN = K * np.asarray(Np, float)
    Dl = np.polyadd(Dp, np.polymul(KN, [A, 0]))        # equivalent unity-feedback loop
    Dcl = np.polyadd(Dp, np.polymul(KN, [A, 1]))       # 1 + K Gp (1+As)
    case = _case(label, KN, Dl, Dcl, K, f"A={A:.4g}", f"K={K:.4g}, rate fb H=1+{A:.4g}s", sweep)
    # Rate-feedback characteristic equation: Dp + K*Np*(A*s + 1) = 0.
    case["rl_num"] = np.polymul(np.asarray(Np, dtype=float), [A, 1.0])
    case["rl_den"] = np.asarray(Dp, dtype=float)
    return case


def analyze(design, Np, Dp, Ku, d=10.0, mults=(2, 4), manual_a=0.0):
    Np, Dp = np.asarray(Np, float), np.asarray(Dp, float)
    A_ = np.array
    B = {"PI": (lambda a: Ku * A_([1, a]), lambda a: A_([1., 0])),
         "Lag": (lambda a: Ku * A_([1, a]), lambda a: A_([1, a / d])),
         "Lead": (lambda a: Ku * d * A_([1, a]), lambda a: A_([1, a * d])),
         "PD": (lambda A: Ku * A_([A, 1.]), lambda A: A_([1.]))}

    def opt(name):
        Nc, Dc = B[name]
        return optimize(lambda x: cl(Np, Dp, Nc(x), Dc(x)))

    def opt_rate(K):
        return optimize(lambda A: np.polyadd(Dp, np.polymul(K * Np, [A, 1])))

    if design in ("PI", "Lag", "Lead", "PD"):
        p, sw = opt(design); Nc, Dc = B[design]
        K = Nc(p)[0] if design != "PD" else Ku
        nm = "A" if design == "PD" else "a"
        Kv = Ku * d if design == "Lead" else Ku
        return [_cascade(f"{design}, K={Kv:.4g}", Np, Dp, Nc(p), Dc(p), Kv, f"{nm}={p:.4g}", sw)]
    if design == "Rate feedback":
        K = mults[0] * Ku; A, sw = opt_rate(K)
        return [_rate(f"Rate fb, K={K:.4g}", Np, Dp, K, A, sw)]
    if design == "Lead-Lag":
        al, _ = opt("Lag"); ae, _ = opt("Lead"); cs = []
        for m in mults:
            K = m * Ku * d
            cs.append(_cascade(f"Lead-lag, K={K:.4g}", Np, Dp, K * np.polymul([1, al], [1, ae]),
                               np.polymul([1, al / d], [1, ae * d]), K, f"a_lag={al:.4g}, a_lead={ae:.4g}"))
        return cs
    if design == "PID":
        a = manual_a if manual_a > 0 else opt("PI")[0]
        A, _ = opt_rate(mults[0] * Ku if len(mults) else 2 * Ku); cs = []
        for m in mults:
            K = m * Ku
            cs.append(_cascade(f"PID, K={K:.4g}", Np, Dp, K * A_([A, 1, a]), A_([1., 0]), K, f"a={a:.4g}, A={A:.4g}"))
        return cs
    raise ValueError(design)
