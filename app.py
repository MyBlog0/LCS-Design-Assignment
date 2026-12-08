import numpy as np, pandas as pd, streamlit as st, matplotlib.pyplot as plt
import engine as E
import root_locus as RL

st.set_page_config(layout="wide", page_title="Compensator Design Lab")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #F5F8F6;
    --green: #438C78;
    --dark: #214B3E;
    --muted: #71877D;
    --mint: #E6F1EB;
    --border: #D9E6DE;
}

.stApp {
    background-color: var(--bg);
    font-family: 'Manrope', sans-serif;
}

.block-container {
    max-width: 1450px;
    padding-top: 2rem;
    padding-bottom: 4rem;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAF2ED;
    border-right: 1px solid var(--border);
}

/* Headings */
h1, h2, h3 {
    color: var(--dark);
    letter-spacing: -0.04em;
}

h1 {
    font-weight: 800;
}

h2 {
    font-weight: 750;
    margin-top: 1.5rem;
}

/* Expanders */
div[data-testid="stExpander"] {
    background: white;
    border: 1px solid var(--border);
    border-radius: 12px;
    margin-bottom: 12px;
}

/* Buttons */
.stButton button,
.stDownloadButton button {
    background: var(--green);
    color: white;
    border: 1px solid var(--green);
    border-radius: 8px;
    font-weight: 700;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background: var(--dark);
    color: white;
    border-color: var(--dark);
}

/* Input fields */
.stTextInput input,
.stNumberInput input {
    border-radius: 8px;
    border-color: var(--border);
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid var(--border);
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: var(--border);
}

/* Custom section labels */
.section-label {
    color: var(--green);
    text-transform: uppercase;
    letter-spacing: .15em;
    font-size: .72rem;
    font-weight: 800;
    margin-bottom: .35rem;
}

.section-heading {
    color: var(--dark);
    font-size: 1.5rem;
    font-weight: 800;
    letter-spacing: -.04em;
    margin-bottom: 1rem;
}

.hero {
    background: linear-gradient(115deg, #E1EFE7, #F9FBF9);
    border: 1px solid #CFE1D6;
    border-radius: 18px;
    padding: 2rem 2.2rem;
    margin-bottom: 2rem;
}

.hero h1 {
    font-size: 2.8rem;
    margin: .5rem 0;
}

.hero p {
    color: #58766A;
    font-size: 1rem;
    margin-bottom: 0;
}

.hero-tag {
    display: inline-block;
    background: white;
    border: 1px solid #CFE1D6;
    border-radius: 6px;
    padding: .35rem .7rem;
    margin: 1rem .35rem 0 0;
    color: var(--dark);
    font-size: .72rem;
    font-weight: 700;
}

</style>
""", unsafe_allow_html=True)

st.title("Compensator Design Lab")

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
    st.divider()
    st.subheader("Root locus settings")
    rl_kmax = st.number_input("Maximum root-locus gain K", min_value=1.0, value=1000.0, step=100.0,
                              help="The plotted positive-gain range is K = 0 to this value.")
    rl_negative = st.checkbox("Also show negative-gain locus (K < 0)", value=False)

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

            # Root locus for the selected compensated open-loop transfer function.
            # Every branch is intentionally drawn in one consistent blue color;
            # poles, zeros and classical construction annotations use distinct colors.
            for case in cs:
                if case.get("rl_num") is None or case.get("rl_den") is None:
                    continue
                st.markdown(f"#### Root locus — {case['label']}")
                st.caption("Closed-loop pole trajectories as scalar gain K varies. Solid blue = K ≥ 0; dashed blue = K < 0 (if enabled).")
                try:
                    rl_fig, rl_info = RL.plot_root_locus(
                        case["rl_num"], case["rl_den"],
                        title=f"Root Locus: {dn} | Plant {pl}",
                        k_max=rl_kmax, include_negative=rl_negative)
                    st.pyplot(rl_fig, use_container_width=True)
                    plt.close(rl_fig)
                    if rl_info["jw_crossings"]:
                        crossings_text = "; ".join(
                            f"ω = {w:.5g} rad/s at Kx = {k:.5g}" for w, k in rl_info["jw_crossings"])
                        st.info("Imaginary-axis crossing / critical gain: " + crossings_text)
                    else:
                        st.caption("No jω-axis crossing detected within the plotted positive-gain range; no positive-gain stability limit was found in this range.")

                    # Numerical companion to the annotated construction on the plot.
                    centroid = rl_info["asymptotes"]
                    summary_rows = [
                        {"Construction item": "Open-loop poles (K = 0)", "Calculated result": ", ".join(f"{p.real:.4g}{p.imag:+.4g}j" for p in rl_info["poles"]) or "None"},
                        {"Construction item": "Open-loop zeros (K → ∞)", "Calculated result": ", ".join(f"{z.real:.4g}{z.imag:+.4g}j" for z in rl_info["zeros"]) or "None"},
                    ]
                    if centroid:
                        summary_rows.append({"Construction item": "Asymptote centroid σ", "Calculated result": f"{centroid[0]:.5g}"})
                        summary_rows.append({"Construction item": "Asymptote angles θk", "Calculated result": ", ".join(f"{a:.3g}°" for a in centroid[1])})
                    else:
                        summary_rows.append({"Construction item": "Asymptotes", "Calculated result": "None (same number of poles and zeros)"})
                    summary_rows.append({"Construction item": "Breakaway / entry points", "Calculated result": "; ".join(f"s = {sbr:.5g}, K = {kg:.5g}" for sbr, kg in rl_info["breakpoints"]) or "None detected"})
                    summary_rows.append({"Construction item": "Departure angles", "Calculated result": "; ".join(f"at {p.real:.3g}{p.imag:+.3g}j: {a:.3g}°" for p, a in rl_info["departures"]) or "Not applicable"})
                    summary_rows.append({"Construction item": "Arrival angles", "Calculated result": "; ".join(f"at {z.real:.3g}{z.imag:+.3g}j: {a:.3g}°" for z, a in rl_info["arrivals"]) or "Not applicable"})
                    summary_rows.append({"Construction item": "jω-axis crossings / critical gain", "Calculated result": "; ".join(f"±j{w:.5g}, Kx = {kg:.5g}" for w, kg in rl_info["jw_crossings"]) or "None in plotted gain range"})
                    with st.expander("Root-locus construction data", expanded=False):
                        st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")
                except Exception as exc:
                    st.warning(f"Root-locus plot could not be generated for this case: {exc}")

if rows:
    df = pd.DataFrame(rows)
    st.header("Summary"); st.dataframe(df, hide_index=True, width="stretch")
    st.download_button("Download summary CSV", df.to_csv(index=False), "results.csv")
