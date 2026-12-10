"""Compensator design engine. Pure numpy/scipy/sympy, no UI."""
import re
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
DESIGNS = ["PI", "PD", "PID", "Lead", "Lag", "Lead-Lag", "Rate feedback", "Algebraic"]
DESIGN_LABELS = {"Algebraic": "Algebraic pole placement"}


def parse_tf(expr):
    if not re.fullmatch(r"[0-9sSeE+*/^().\s-]+", expr) or len(expr)>300:
        raise ValueError("Use a rational expression in s only.")
    e = sp.together(parse_expr(expr, local_dict={"s": S}, transformations=_TR))
    n, d = sp.fraction(e)
    co = lambda p: np.array([float(c) for c in sp.Poly(sp.expand(p), S).all_coeffs()])
    N,D = co(n),co(d)
    if not np.all(np.isfinite(N)) or not np.all(np.isfinite(D)) or not np.any(N) or len(N)>len(D) or len(D)<2 or len(D)>13:
        raise ValueError("Enter a nonzero proper dynamic plant of order 1–12.")
    return N,D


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
    poles = np.roots(Dcl)
    ramp = None if t is None else signal.step((np.polysub(Dcl,Nl),np.polymul(Dcl,[1,0])),T=t)[1]
    overshoot = np.nan if t is None or abs(yf)<1e-12 else max(0.,100*(np.max(y/yf)-1))
    return dict(closed_num=Nl, closed_den=Dcl, ramp_error=ramp, overshoot=overshoot,
                relative=-max(poles.real), system_type=_tz(trim(Dl))-_tz(trim(Nl)), label=label, K=K, par=par, gc=gc, poles=np.roots(Dcl),
                zeros=np.roots(Nz) if len(Nz) > 1 else np.array([]),
                Ko=Ko, K1=K1, ts=ts, t=t, y=y, yf=yf, sweep=sweep,
                rl_num=None, rl_den=None)


def _cascade(label, Np, Dp, Nc, Dc, K, par, sweep=None):
    Nl, Dl = np.polymul(Nc, Np), np.polymul(Dc, Dp)
    case = _case(label, Nl, Dl, np.polyadd(Dl, Nl), K, par, tf_str(Nc, Dc), sweep)
    # Factor the scalar gain out so the root locus varies K from zero upward.
    case["rl_num"] = np.asarray(Nl, dtype=float) / float(K)
    case["rl_den"] = np.asarray(Dl, dtype=float)
    case["Nc"], case["Dc"] = np.asarray(Nc, float), np.asarray(Dc, float)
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


def analyze(design, Np, Dp, Ku, d=10.0, mults=(2, 4), manual_a=0.0, alg=None):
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
    if design == "Algebraic":
        return [algebraic(Np, Dp, alg or {})]
    raise ValueError(design)


# =============================================================================
# Algebraic pole placement (book section 5.12)
# =============================================================================
def pretty_expr(expr):
    """'1/(s*(s+2))' -> '1/(s(s+2))' for display only."""
    return re.sub(r"\*(?=\()|(?<=\))\*", "", expr.replace(" ", ""))


def plant_tex(expr):
    try:
        return sp.latex(parse_expr(expr, local_dict={"s": S}, transformations=_TR))
    except Exception:
        return expr


def _clean(p):
    p = np.atleast_1d(np.asarray(p, float)).copy()
    if p.size and np.abs(p).max() > 0:
        p[np.abs(p) < 1e-12 * np.abs(p).max()] = 0.0
    return trim(p)


def poly_from_roots(r):
    r = np.asarray(r, complex)
    return np.array([1.0]) if r.size == 0 else np.atleast_1d(np.real(np.poly(r)))


def poly_tex(p, var="s"):
    p = trim(p); n = len(p) - 1; terms = []
    for i, c in enumerate(p):
        if abs(c) < 1e-12: continue
        e, a = n - i, abs(c)
        cs = f"{a:.4g}"
        body = cs if e == 0 else (var if e == 1 else f"{var}^{{{e}}}")
        if e and abs(a - 1) > 1e-12: body = cs + body
        terms.append(("-" if c < 0 else "+", body))
    if not terms: return "0"
    out = ("-" if terms[0][0] == "-" else "") + terms[0][1]
    for sg, b in terms[1:]: out += f" {sg} {b}"
    return out


def _fac_tex(roots):
    out, used, r = [], set(), list(roots)
    for i, x in enumerate(r):
        if i in used: continue
        if abs(x) < 1e-9: out.append("s")
        elif abs(x.imag) < 1e-4 * max(1, abs(x)):
            out.append(f"(s {'+' if -x.real >= 0 else '-'} {abs(x.real):.4g})")
        else:
            j = next((j for j in range(i + 1, len(r)) if j not in used and abs(r[j] - x.conjugate()) < 1e-6), None)
            if j is not None: used.add(j)
            out.append("(" + poly_tex([1, -2 * x.real, abs(x) ** 2]) + ")")
    return "".join(out)


def tf_tex(N, D):
    """Factored LaTeX of N/D."""
    N, D = trim(N), trim(D)
    k = N[0] / D[0]
    num, den = _fac_tex(np.roots(N)), _fac_tex(np.roots(D))
    num = (f"{k:.4g}" if (not num or abs(k - 1) > 1e-9) else "") + num
    return rf"\frac{{{num}}}{{{den}}}" if den else num


def mat_tex(M, b=None):
    rows = [" & ".join(f"{v:.4g}" for v in r) for r in np.atleast_2d(M)]
    if b is not None: rows = [r + f" & {v:.4g}" for r, v in zip(rows, b)]
    return r"\begin{bmatrix}" + r" \\ ".join(rows) + r"\end{bmatrix}"


def parse_roots(text):
    """'-2, -3±4j, -1+2j' -> list of roots; complex ones are completed to conjugate pairs."""
    out = []
    for tok in re.split(r"[;,]", text or ""):
        tok = tok.strip().replace(" ", "").replace("−", "-").replace("i", "j")
        if not tok: continue
        try:
            if "±" in tok:
                a, b = tok.split("±", 1)
                re_, im_ = (float(a) if a else 0.0), abs(complex(b if b.endswith("j") else b + "j").imag)
                out += [complex(re_, im_), complex(re_, -im_)]
            else:
                out.append(complex(tok))
        except ValueError:
            raise ValueError(f"Cannot read '{tok}' as a number (use e.g. -2, -3+4j or -3±4j).")
    res, pool = [], list(out)
    while pool:
        z = pool.pop(0)
        if abs(z.imag) < 1e-9:
            res.append(complex(z.real, 0)); continue
        j = next((i for i, w in enumerate(pool) if abs(w - z.conjugate()) < 1e-9), None)
        if j is not None: pool.pop(j)
        res += [z, z.conjugate()]
    return res


def zw_poles(zeta, wn):
    if zeta <= 0 or wn <= 0: raise ValueError("ζ and ωn must both be positive.")
    if zeta < 1: return [complex(-zeta * wn, wn * np.sqrt(1 - zeta ** 2)), complex(-zeta * wn, -wn * np.sqrt(1 - zeta ** 2))]
    r = wn * np.sqrt(zeta ** 2 - 1)
    return [complex(-zeta * wn + r, 0), complex(-zeta * wn - r, 0)]


def cancel_common(N, D, tol=1e-5):
    """Cancel common roots of N and D. Returns (N', D') with D' monic."""
    N, D = trim(N), trim(D)
    z, p = list(np.roots(N)), list(np.roots(D))
    for zi in list(z):
        j = next((j for j, pj in enumerate(p) if abs(zi - pj) < tol * max(1, abs(zi))), None)
        if j is not None:
            z.remove(zi); p.pop(j)
    k = N[0] / D[0]
    return k * poly_from_roots(z), poly_from_roots(p)


def _fmt_roots(r):
    return fmt_poles(np.asarray(r, complex)) if len(r) else "none"


def _fast_poles(poles, count):
    base = 3 * max(max(abs(p) for p in poles), 1.0)
    return [complex(-base * (1 + 0.5 * k), 0) for k in range(count)]


def _hidden_modes(Np, Dp, Nc, Dc, Dt):
    """Closed-loop modes that are NOT in T(s): char. poly (Dc·Dp + Nc·Np) divided by Dt."""
    q, r = np.polydiv(cl(Np, Dp, Nc, Dc), Dt)
    q = _clean(q)
    return np.roots(q) if len(q) > 1 else np.array([])


def algebraic(Np, Dp, cfg):
    method = cfg.get("method", "direct")
    if cfg.get("spec", "zeta") == "zeta":
        poles = zw_poles(cfg.get("zeta", 0.7), cfg.get("wn", 3.0)) + parse_roots(cfg.get("poles", ""))
    else:
        poles = parse_roots(cfg.get("poles", ""))
    if not poles: raise ValueError("Specify at least one desired closed-loop pole.")
    if method == "match":
        return _alg_match(np.asarray(Np, float), np.asarray(Dp, float), poles, cfg)
    return _alg_direct(np.asarray(Np, float), np.asarray(Dp, float), poles, cfg)


def _alg_direct(Np, Dp, poles, cfg):
    Np, Dp = trim(Np), trim(Dp)
    zeros = parse_roots(cfg.get("zeros", ""))
    type1, Kman, auto = cfg.get("type1", True), cfg.get("K", 1.0), cfg.get("auto_fast", True)
    spec_zw = cfg.get("spec", "zeta") == "zeta" and not parse_roots(cfg.get("poles", "")) and not zeros
    rel_p = len(Dp) - len(Np)
    need = rel_p - (len(poles) - len(zeros))
    added = []
    if need > 0:
        if not auto:
            raise ValueError(f"Gc would be improper: T(s) needs a pole excess of at least {rel_p} "
                             f"(same as Gp). Add {need} more pole(s) or tick auto-add.")
        added = _fast_poles(poles, need); poles = poles + added; spec_zw = False
    if len(zeros) >= len(poles): raise ValueError("T(s) must have more poles than zeros.")
    Dt = poly_from_roots(poles); Nz = poly_from_roots(zeros)
    if type1:
        if abs(Nz[-1]) < 1e-12:
            raise ValueError("T(s) has a zero at s = 0, so T(0) = 0: a type-1 T(s) is impossible.")
        K = Dt[-1] / Nz[-1]
    else:
        K = Kman
    Nt = K * Nz
    Dm = _clean(np.polysub(Dt, Nt))                     # Dt − Nt  (numerator of 1 − T)
    if len(Dm) == 1 and abs(Dm[0]) < 1e-12: raise ValueError("T(s) = 1 gives infinite compensator gain.")
    A, B = np.polymul(Nt, Dp), np.polymul(Np, Dm)       # Gc = Nt·Dp / (Np·(Dt − Nt))
    Nc, Dc = cancel_common(A, B)
    if len(Nc) > len(Dc):
        raise ValueError("Gc is improper (more zeros than poles). Add more poles to T(s).")
    hidden = _hidden_modes(Np, Dp, Nc, Dc, Dt)
    bad = [h for h in hidden if h.real >= -1e-9]
    warns = []
    if bad:
        warns.append("Unstable pole-zero cancellation between Gc and Gp at " + _fmt_roots(bad) +
                     ": the loop is internally unstable even though T(s) looks stable. Choose a different T(s).")
    Nl, Dl = Nt, Dm                                      # L = Gc·Gp = T / (1 − T)
    case = _case("Algebraic, Gc = T/[Gp(1−T)]", Nl, Dl, Dt, Nc[0] if len(Nc) else 0.0,
                 f"K={K:.4g}" + (" (T(0)=1)" if type1 else ""), tf_str(Nc, Dc))
    Ko, K1 = case["Ko"], case["K1"]
    case.update(Nc=Nc, Dc=Dc, hidden=hidden, warnings=warns, note="Pole placement:\nsee Derivation tab",
                rl_num=Nt / Nt[0], rl_den=Dm / Dm[0], k_design=float(Nt[0] / Dm[0]), Tn=Nt, Td=Dt)

    st_ = []
    st_.append(dict(h="Plant and goal",
        md="Unity feedback with Gc(s) in cascade. Closed loop T(s) = Gc·Gp / (1 + Gc·Gp). Solve for Gc.",
        tex=[r"G_p(s)=\frac{N_p}{D_p}=" + rf"\frac{{{poly_tex(Np)}}}{{{poly_tex(Dp)}}}",
             r"T=\frac{G_cG_p}{1+G_cG_p}\;\Rightarrow\;T+TG_cG_p=G_cG_p\;\Rightarrow\;G_c=\frac{T}{G_p\,(1-T)}"]))
    pz = [r"\text{Desired poles: }" + ",\\;".join(f"{p.real:.4g}{p.imag:+.4g}j" if abs(p.imag) > 1e-9 else f"{p.real:.4g}" for p in poles)]
    if spec_zw:
        zeta, wn = cfg.get("zeta", 0.7), cfg.get("wn", 3.0)
        pz.append(r"T(s)=\frac{\omega_n^2}{s^2+2\zeta\omega_n s+\omega_n^2}=" + rf"\frac{{{wn**2:.4g}}}{{s^2+{2*zeta*wn:.4g}s+{wn**2:.4g}}}")
    if added:
        pz.append(r"\text{Added fast poles so that } G_c \text{ is proper: }" + ",\\;".join(f"{p.real:.4g}" for p in added))
    pz.append(r"D_t(s)=\prod(s-p_i)=" + poly_tex(Dt))
    if zeros: pz.append(r"N_z(s)=\prod(s-z_i)=" + poly_tex(Nz))
    st_.append(dict(h="Write T(s) from its poles", tex=pz))
    if type1:
        st_.append(dict(h="Type-1 condition → find K",
            md="Zero steady-state step error needs T(0) = 1, i.e. the **numerator constant equals the last term of the denominator**.",
            tex=[r"T(0)=\frac{K\,N_z(0)}{D_t(0)}=1\;\Rightarrow\;K=\frac{D_t(0)}{N_z(0)}=" + rf"\frac{{{Dt[-1]:.4g}}}{{{Nz[-1]:.4g}}}={K:.4g}",
                 r"T(s)=\frac{N_t}{D_t}=" + rf"\frac{{{poly_tex(Nt)}}}{{{poly_tex(Dt)}}}"]))
    else:
        st_.append(dict(h="Numerator gain", tex=[r"K=" + f"{K:.4g}", r"T(s)=\frac{N_t}{D_t}=" + rf"\frac{{{poly_tex(Nt)}}}{{{poly_tex(Dt)}}}"]))
    st_.append(dict(h="Form 1 − T(s)",
        tex=[r"1-T=\frac{D_t-N_t}{D_t}", r"D_t-N_t=" + poly_tex(Dm)]
            + ([r"\text{The constant terms cancel, so } (D_t-N_t) \text{ contains a factor } s \Rightarrow \text{loop is type 1}"]
               if type1 and abs(Dm[-1]) < 1e-9 else [])))
    st_.append(dict(h="Substitute into Gc = T / (Gp(1 − T))",
        tex=[r"G_c=\frac{N_t/D_t}{(N_p/D_p)\,(D_t-N_t)/D_t}=\frac{N_t\,D_p}{N_p\,(D_t-N_t)}",
             r"G_c=" + rf"\frac{{({poly_tex(Nt)})({poly_tex(Dp)})}}{{({poly_tex(Np)})({poly_tex(Dm)})}}"]))
    st_.append(dict(h="Cancel common factors → compensator",
        tex=[r"G_c(s)=" + tf_tex(Nc, Dc), r"G_c(s)=" + rf"\frac{{{poly_tex(Nc)}}}{{{poly_tex(Dc)}}}"]))
    kv = r"K_v=\lim_{s\to0}sG_cG_p=\lim_{s\to0}\frac{sN_t}{D_t-N_t}=" + (f"{K1:.4g}" if np.isfinite(K1) else r"\infty")
    chk = [r"L(s)=G_cG_p=\frac{N_t}{D_t-N_t}=" + rf"\frac{{{poly_tex(Nt)}}}{{{poly_tex(Dm)}}}"]
    if kv and type1: chk.append(kv)
    if spec_zw and type1 and not added:
        chk.append(r"\text{(2nd-order prototype: } L=\frac{\omega_n^2}{s(s+2\zeta\omega_n)},\; K_v=\frac{\omega_n}{2\zeta}=" + f"{cfg.get('wn',3.0)/(2*cfg.get('zeta',0.7)):.4g})")
    st_.append(dict(h="Check", tex=chk))
    st_.append(dict(h="Hidden (cancelled) modes",
        md=("Closed-loop char. polynomial = Dc·Dp + Nc·Np = Dt × (hidden factor). Hidden modes: **" + _fmt_roots(hidden) + "**"
            + (" (all stable, cancellation acceptable)." if not bad and len(hidden) else "." if not len(hidden) else " ⚠ unstable."))))
    case["steps"] = st_
    return case


def _shift(p, k, L):
    q = np.polymul(p, [1.0] + [0.0] * k)
    if len(q) > L: raise ValueError("Internal size error.")
    return np.r_[np.zeros(L - len(q)), q]


def _alg_match(Np, Dp, poles, cfg):
    Np, Dp = trim(Np), trim(Dp)
    lead = Dp[0]; Np, Dp = Np / lead, Dp / lead
    n = len(Dp) - 1
    if n < 1: raise ValueError("Plant must have at least one pole.")
    if len(Np) > n: raise ValueError("Coefficient matching needs a strictly proper plant.")
    i = 1 if cfg.get("integrator", True) else 0
    qd, nc, ncl = n - 1, n + i, 2 * n - 1 + i
    added = []
    if len(poles) > ncl: raise ValueError(f"Too many poles: this design places exactly {ncl}.")
    if len(poles) < ncl:
        if not cfg.get("auto_fast", True): raise ValueError(f"Specify exactly {ncl} closed-loop poles (got {len(poles)}).")
        added = _fast_poles(poles, ncl - len(poles)); poles = poles + added
    Delta = poly_from_roots(poles); L = ncl + 1
    cols = [_shift(Dp, i + k, L) for k in range(qd - 1, -1, -1)] + [_shift(Np, k, L) for k in range(nc - 1, -1, -1)]
    rhs = Delta - _shift(Dp, i + qd, L)
    M = np.array(cols).T[1:, :] if cols else np.zeros((0, 0)); b = rhs[1:]
    try:
        if np.linalg.cond(M) > 1e12: raise np.linalg.LinAlgError
        x = np.linalg.solve(M, b)
    except np.linalg.LinAlgError:
        raise ValueError("Cannot solve: Np and Dp share a factor (not coprime), so poles cannot be placed arbitrarily.")
    e, c = x[:qd], x[qd:]
    Dc = np.r_[np.r_[1.0, e], np.zeros(i)]; Nc = trim(c)
    Nl, Dl = np.polymul(Nc, Np), np.polymul(Dc, Dp)
    Dcl = cl(Np, Dp, Nc, Dc)
    if not np.allclose(Dcl, Delta, rtol=1e-6, atol=1e-8): raise ValueError("Pole placement check failed.")
    kd = float(Nl[0] / Dl[0])
    case = _case("Algebraic, coefficient matching", Nl, Dl, Dcl, Nc[0], f"{'integrator, ' if i else ''}deg Gc={len(Dc)-1}", tf_str(Nc, Dc))
    case.update(Nc=Nc, Dc=Dc, hidden=np.array([]), warnings=[], note="Pole placement:\nsee Derivation tab",
                rl_num=Nl / Nl[0], rl_den=Dl, k_design=kd)
    unk = [f"e_{k}" for k in range(qd - 1, -1, -1)] + [f"c_{k}" for k in range(nc - 1, -1, -1)]
    st_ = [
        dict(h="Plant and compensator structure",
             tex=[r"G_p=\frac{N_p}{D_p}=" + rf"\frac{{{poly_tex(Np)}}}{{{poly_tex(Dp)}}}\quad(n={n})",
                  r"G_c=\frac{N_c}{D_c},\quad D_c=" + (r"s\,(" if i else "(") + (r"s^{%d}+" % qd if qd else "1") + r"\textstyle\sum e_ks^k),\quad N_c=\sum_{k=0}^{%d} c_ks^k" % (nc - 1)],
             md=f"Order of Gc chosen so the number of unknowns ({len(unk)}) equals the number of coefficients to match."
                + (" The factor s in Dc adds an integrator (type 1)." if i else "")),
        dict(h="Desired characteristic polynomial",
             tex=([r"\text{Added fast poles: }" + ",\\;".join(f"{p.real:.4g}" for p in added)] if added else [])
                 + [r"\Delta(s)=\prod(s-p_i)=" + poly_tex(Delta)]),
        dict(h="Characteristic equation and coefficient matching",
             tex=[r"1+G_cG_p=0\;\Rightarrow\;D_cD_p+N_cN_p=\Delta(s)",
                  r"\text{Unknowns }x=[" + ",".join(unk) + r"]^T"]),
        dict(h="Linear system  M x = b  (equate coefficients of s^k)",
             tex=[mat_tex(M) + r"\,x=" + mat_tex(b.reshape(-1, 1))]),
        dict(h="Solve",
             tex=[r"x=M^{-1}b=" + mat_tex(x.reshape(-1, 1)),
                  r"G_c(s)=" + rf"\frac{{{poly_tex(Nc)}}}{{{poly_tex(Dc)}}}"]),
        dict(h="Check", tex=[r"D_cD_p+N_cN_p=" + poly_tex(Dcl),
                             r"\text{poles: }" + _fmt_roots(case["poles"]).replace("±", r"\pm ")],
             md="Steady-state constants: K0 = %s, K1 = %s." % tuple(
                 "∞" if np.isinf(v) else "%.4g" % v for v in (case["Ko"], case["K1"]))),
    ]
    case["steps"] = st_
    return case


def baseline(N,D,Ku):
    return _cascade("Uncompensated",N,D,[Ku],[1],Ku,"Reference gain")


def find_ku(N,D,zeta=.7):
    from scipy.optimize import brentq
    def f(k):
        p=np.roots(np.polyadd(D,k*N)); c=[x for x in p if x.imag>1e-7]
        if not c: return np.nan
        x=max(c,key=lambda x:x.real)
        return -x.real/abs(x)-zeta
    g=np.geomspace(1e-5,1e5,1800)
    prev=f(g[0])
    for a,b in zip(g[:-1],g[1:]):
        cur=f(b)
        if np.isfinite(prev) and np.isfinite(cur) and prev*cur<=0:
            k=brentq(f,a,b)
            if max(np.roots(np.polyadd(D,k*N)).real)<0: return k
        prev=cur
    raise ValueError("No stable target-damping gain found in the search range; enter Ku manually.")
