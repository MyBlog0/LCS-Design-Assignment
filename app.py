import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
import engine as E

st.set_page_config(layout="wide", page_title="Compensator Design Lab")
st.title("Compensator Design Lab (D5.11 – D5.16)")

with st.sidebar:
    sel = st.multiselect("Compensator(s)", ["All"] + E.DESIGNS, default=["PI"])
    pc = st.selectbox("Plant", list(E.PRESETS) + ["Custom", "All three book plants"])
    if pc == "Custom":
        expr = st.text_input("Gp(s)", "1/(s*(s+2))")
        Ku = st.number_input("Ku (uncompensated gain, K = Ku)", value=2.0)
    d = st.number_input("d (lag/lead ratio)", value=10.0)
    m_pid = st.text_input("PID: K multipliers (x Ku)", "2,4")
    m_ll = st.text_input("Lead-lag: K multipliers (x Ku·d)", "1,2")
    m_rf = st.number_input("Rate feedback: K = m x Ku", value=2.0)
    man_a = st.number_input("PID: manual a (0 = auto from PI)", value=0.0,
                            help="Book's (c) PID uses a=1.64, not the PI optimum 0.98")
    E.TOL = st.radio("Settling band", [0.05, 0.02], format_func=lambda x: f"{int(x*100)}%") 

designs = E.DESIGNS if "All" in sel else sel
if pc == "Custom": plants = [("Custom", expr, Ku)]
elif pc.startswith("All"): plants = [(k, *v) for k, v in E.PRESETS.items()]
else: plants = [(pc, *E.PRESETS[pc])]
pm = lambda s: tuple(float(x) for x in s.split(",") if x.strip())


def plot(cases, title):
    fig, ax = plt.subplots(1, 3, figsize=(16, 3.8))
    for c in cases:
        if c["t"] is not None:
            ax[0].plot(c["t"], c["y"], label=c["label"])
        else:
            ax[0].text(.5, .5, "UNSTABLE", transform=ax[0].transAxes)
        ax[1].scatter(c["poles"].real, c["poles"].imag, marker="x", s=60, label=c["label"])
        if len(c["zeros"]): ax[1].scatter(c["zeros"].real, c["zeros"].imag, marker="o", facecolors="none", edgecolors="k")
    c0 = cases[0]
    if c0["t"] is not None:
        ax[0].axhline(c0["yf"] * (1 + E.TOL), ls="--", c="gray", lw=.8); ax[0].axhline(c0["yf"] * (1 - E.TOL), ls="--", c="gray", lw=.8)
        tl = [c["ts"] for c in cases if np.isfinite(c["ts"])]
        if tl: ax[0].set_xlim(0, 2.5 * max(tl))
    ax[0].set(title=f"Step response ({title})", xlabel="t (s)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)
    ax[1].axvline(0, c="k", lw=.5); ax[1].set(title="Closed-loop poles (x) / zeros (o)", xlabel="Re", ylabel="Im"); ax[1].grid(alpha=.3)
    if c0["sweep"] is not None:
        g, v = c0["sweep"]; ax[2].semilogx(g, v); p = float(c0["par"].split("=")[1].split(",")[0])
        ax[2].axvline(p, c="r", ls="--"); ax[2].set(title=f"Max Re(pole) vs parameter (opt {c0['par']})", xlabel="a or A", ylabel="max Re(p)")
        ax[2].set_ylim(max(min(v) - 1, -10), 0.5); ax[2].grid(alpha=.3)
    else:
        ax[2].axis("off"); ax[2].text(.05, .5, "a, A taken from the PI/lag/lead/\nrate-feedback optimisations", transform=ax[2].transAxes)
    fig.tight_layout(); return fig


rows = []
for pl, expr_, ku in plants:
    Np, Dp = E.parse_tf(expr_)
    st.header(f"Plant {pl}:  Gp(s) = {expr_},  Ku = {ku}")
    st.caption(f"Open-loop poles: {E.fmt_poles(np.roots(Dp))}")
    for dn in designs:
        mults = {"PID": pm(m_pid), "Lead-Lag": pm(m_ll), "Rate feedback": (m_rf,)}.get(dn, (2,))
        cs = E.analyze(dn, Np, Dp, ku, d, mults, man_a if (dn == "PID" and pl in ("(c)", "Custom")) else (man_a if dn == "PID" and man_a else 0.0))
        tab = []
        for c in cs:
            f = lambda x: "∞" if np.isinf(x) else f"{x:.3g}"
            tab.append({"Plant": pl, "Design": dn, "Case": c["label"], "Params": c["par"], "Book a/A": str(E.BOOK.get((pl, dn), "")),
                        "Gc(s)": c["gc"], "Closed-loop poles": E.fmt_poles(c["poles"]), "K0": f(c["Ko"]), "K1": f(c["K1"]),
                        f"ts ({int(E.TOL*100)}%)": "unstable" if np.isnan(c["ts"]) else f"{c['ts']:.2f}"})
        rows += tab
        with st.expander(f"{dn} — plant {pl}", expanded=len(designs) <= 2):
            st.dataframe(pd.DataFrame(tab).drop(columns=["Plant", "Design"]), hide_index=True, width="stretch")
            fig = plot(cs, f"{dn} {pl}"); st.pyplot(fig); plt.close(fig)

if rows:
    df = pd.DataFrame(rows)
    st.header("Summary"); st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download summary CSV", df.to_csv(index=False), "results.csv")
