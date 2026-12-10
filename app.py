import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import engine as E
import root_locus as RL

# -----------------------------------------------------------------------------
# Page configuration and visual theme
# -----------------------------------------------------------------------------
st.set_page_config(
    layout="wide",
    page_title="Control System Design & Analysis",
)

SEA = {"green":"#2563eb", "sage":"#64748b", "amber":"#b45309", "blue":"#0284c7", "purple":"#7c3aed", "muted":"#64748b"}
st.markdown("""<style>
.block-container {max-width: 1440px; padding-top: 3rem;}
[data-testid="stSidebar"] {border-right:1px solid #e2e8f0;}
[data-testid="stSidebar"] [data-baseweb="select"] {font-size: .82rem;}
.side-title {font-size:.95rem;font-weight:650;margin:1rem 0 .5rem;}
.section-title {font-size:1.2rem;font-weight:650;overflow-wrap:anywhere;}
.section-kicker {font-size:.78rem;color:#64748b;margin-top:1rem;}
.section-divider {border-bottom:1px solid #e2e8f0;margin:1.5rem 0;}
.metric-card {border:1px solid #e2e8f0;border-radius:6px;padding:.8rem;min-height:100px;}
.metric-label,.metric-sub {font-size:.78rem;color:#64748b;}
.metric-value {font-size:1.35rem;font-weight:650;overflow-wrap:anywhere;}
.metric-card.bad .metric-value {color:#b91c1c;}
.gc-card {margin-top:1rem;font-weight:600;}
.step {display:flex;gap:.6rem;margin-top:1rem;font-weight:600;}
.chips {display:flex;flex-wrap:wrap;gap:1rem;font-size:.82rem;color:#475569;margin-bottom:1rem;}
.chip b {margin-right:.4rem;}
</style>""", unsafe_allow_html=True)
st.title("Control System Design & Analysis")
st.caption("Compensator synthesis, root-locus analysis and closed-loop performance")

# -----------------------------------------------------------------------------
# Sidebar: design controls
# -----------------------------------------------------------------------------
def plant_option(key):
    """Selectbox text: the actual plant, never a/b/c."""
    if key == "Custom":
        return "Custom transfer function"
    if key.startswith("All"):
        return "All predefined plants"
    return f"Gp(s) = {E.PRESETS[key][0]} · Ku = {E.PRESETS[key][1]:g}"


def plant_display(key, expr):
    return "Custom: " + E.pretty_expr(expr) if key == "Custom" else "Gp(s) = " + E.pretty_expr(expr)


def side_title(text):
    st.markdown(f"<div class='side-title'><span class='dot'></span>{text}</div>", unsafe_allow_html=True)


with st.sidebar:
    side_title("1 · Design configuration")
    sel = st.multiselect(
        "Compensator(s)", ["All"] + E.DESIGNS, default=["PI"],
        format_func=lambda k: E.DESIGN_LABELS.get(k, k),
    )
    pc = st.selectbox("Plant", list(E.PRESETS) + ["Custom", "All predefined plants"], format_func=plant_option)

    if pc == "Custom":
        expr = st.text_input("Gp(s)", "1/(s*(s+2))")
        mode = st.radio("Reference gain", ["Manual", "Automatic (target damping)"])
        if mode == "Manual":
            Ku = st.number_input("Ku", min_value=0.0001, value=2.0)
        else:
            zeta = st.number_input("Target damping ratio", min_value=0.05, max_value=0.99, value=0.7)
            try:
                Ku = E.find_ku(*E.parse_tf(expr), zeta)
                st.caption(f"Computed Ku = {Ku:.5g}")
            except Exception as exc:
                st.error(str(exc)); st.stop()
    else:
        shown = list(E.PRESETS) if pc.startswith("All") else [pc]
        st.markdown("<div class='plant-preview'>", unsafe_allow_html=True)
        for k in shown:
            st.latex(r"G_p(s)=" + E.plant_tex(E.PRESETS[k][0]))
        st.markdown("</div>", unsafe_allow_html=True)

    side_title("2 · Controller parameters")
    d = st.number_input("d (lag/lead ratio)", value=10.0)
    m_pid = st.text_input("PID: K multipliers (× Ku)", "2,4")
    m_ll = st.text_input("Lead-lag: K multipliers (× Ku·d)", "1,2")
    m_rf = st.number_input("Rate feedback: K = m × Ku", value=2.0)
    man_a = st.number_input(
        "PID: manual a (0 = auto from PI)",
        value=0.0,
        help="Book's (c) PID uses a=1.64, not the PI optimum 0.98.",
    )

    alg_cfg = {}
    if "All" in sel or "Algebraic" in sel:
        side_title("3 · Algebraic pole placement")
        alg_cfg["method"] = "direct" if st.radio(
            "Method",
            ["Gc = T / (Gp(1 − T))", "Coefficient matching (Dc·Dp + Nc·Np = Δ)"],
            help="Direct: choose the closed-loop T(s) and solve for Gc from the numerators/denominators of T and Gp. "
                 "Matching: unknown Gc coefficients are found by equating polynomial coefficients.",
        ).startswith("Gc") else "match"
        alg_cfg["spec"] = "zeta" if st.radio(
            "Specify desired T(s) by", ["ζ and ωn (2nd-order)", "List of poles"], horizontal=False,
        ).startswith("ζ") else "poles"
        if alg_cfg["spec"] == "zeta":
            c1, c2 = st.columns(2)
            alg_cfg["zeta"] = c1.number_input("ζ", min_value=0.05, value=0.7, step=0.05)
            alg_cfg["wn"] = c2.number_input("ωn", min_value=0.1, value=3.0, step=0.5)
            alg_cfg["poles"] = st.text_input("Extra poles (optional)", "", help="e.g. -10 or -8, -12")
        else:
            alg_cfg["poles"] = st.text_input("Closed-loop poles", "-2+2j, -2-2j, -10",
                                             help="Comma-separated. Complex poles may be written -2±2j.")
        if alg_cfg["method"] == "direct":
            alg_cfg["zeros"] = st.text_input("Zeros of T(s) (optional)", "")
            alg_cfg["type1"] = st.checkbox("Force type-1 T(s): numerator constant = last term of denominator", value=True)
            alg_cfg["K"] = 1.0 if alg_cfg["type1"] else st.number_input("Numerator gain K", value=1.0)
        else:
            alg_cfg["integrator"] = st.checkbox("Include an integrator in Gc (type 1)", value=True)
        alg_cfg["auto_fast"] = st.checkbox("Auto-add fast poles if needed", value=True,
                                           help="Needed for Gc to be proper / for the right number of poles.")

    side_title("4 · Analysis settings")
    E.TOL = st.radio("Settling band", [0.05, 0.02], format_func=lambda x: f"{int(x * 100)}%", horizontal=True)
    st.number_input(
        "Maximum root-locus gain |K|",
        min_value=1.0,
        value=1000.0,
        step=100.0,
        key="rl_kmax",
        help="The plotted range is K = 0 to ±this value.",
    )
    st.checkbox(
        "Also show negative-gain locus (K < 0)", value=True, key="rl_negative",
        help="Adds a separate K < 0 plot and a combined K > 0 / K < 0 overlay next to the normal K > 0 locus.",
    )

rl_kmax = st.session_state.rl_kmax
rl_negative = st.session_state.rl_negative

designs = E.DESIGNS if "All" in sel else sel
if pc == "Custom":
    plants = [("Custom", expr, Ku)]
elif pc.startswith("All"):
    plants = [(k, *v) for k, v in E.PRESETS.items()]
else:
    plants = [(pc, *E.PRESETS[pc])]


def parse_multipliers(value):
    try:
        values = tuple(float(x.strip()) for x in value.split(",") if x.strip())
        if not values:
            raise ValueError
        return values
    except ValueError:
        st.sidebar.error("Enter comma-separated numeric multipliers, e.g. 2,4.")
        return (2.0, 4.0)


def style_figure(fig, axes):
    """Apply the light sea-green chart styling to Matplotlib figures."""
    fig.patch.set_facecolor("#FFFFFF")
    for axis in np.atleast_1d(axes):
        axis.set_facecolor("#FFFFFF")
        axis.tick_params(colors="#475569", labelsize=8)
        axis.xaxis.label.set_color("#334155")
        axis.yaxis.label.set_color("#334155")
        axis.title.set_color("#0f172a")
        for spine in axis.spines.values():
            spine.set_color("#e2e8f0")
        axis.grid(True, color="#cbd5e1", alpha=0.38, linestyle=":", linewidth=.8)


def performance_plot(cases, title, baseline):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    ax = ax.ravel()
    case = cases[0]
    for c, color, ls, label in [(baseline,"#64748b","--","Uncompensated"),(case,"#2563eb","-","Compensated")]:
        if c["t"] is None: continue
        t = c["t"]
        ax[0].plot(t,c["y"],color=color,ls=ls,label=label)
        ax[1].plot(t,c["ramp_error"],color=color,ls=ls,label=label)
        ax[2].scatter(c["poles"].real,c["poles"].imag,marker="x",color=color,label=label)
        ax[2].scatter(c["zeros"].real,c["zeros"].imag,marker="o",facecolors="none",edgecolors=color)
    valid = [c["ts"] for c in [case,baseline] if np.isfinite(c["ts"])]
    if valid:
        for a in ax[:2]: a.set_xlim(0,max(5,2.5*max(valid)))
    if case["t"] is not None:
        yf=case["yf"]; delta=abs(yf)*E.TOL
        ax[0].axhspan(yf-delta,yf+delta,color="#2563eb",alpha=.08,label="Settling band")
        if np.isfinite(case["ts"]): ax[0].axvline(case["ts"],color="#b45309",ls=":",label=f"Ts = {case['ts']:.3g} s")
        if case["K1"] != 0: ax[1].axhline(1/case["K1"],color="#b45309",ls=":",label="Final ramp error")
    ax[0].set(title="Unit-step response",xlabel="Time (s)",ylabel="Output")
    ax[1].set(title="Unit-ramp tracking error",xlabel="Time (s)",ylabel="r(t) − y(t)")
    ax[2].set(title="Closed-loop poles (×) and zeros (○)",xlabel="Real axis",ylabel="Imaginary axis")
    ax[2].axvline(0,color="#94a3b8",lw=.8)
    ax[2].axhline(0,color="#94a3b8",lw=.8)
    if case["sweep"] is not None:
        g,v=case["sweep"]; ax[3].semilogx(g,-v,color="#2563eb")
        ax[3].axhline(baseline["relative"],color="#64748b",ls="--",label="Uncompensated")
        ax[3].set(title="Relative stability vs design parameter",xlabel="Parameter",ylabel="−max Re(pole)")
    else:
        ax[3].axis("off")
        ax[3].text(.05,.9,f"Design parameters: {case['par']}\n\nOvershoot: {case['overshoot']:.3g}%\nRelative stability: {case['relative']:.3g}\nSystem type: {case['system_type']}",va="top",transform=ax[3].transAxes)
    for a in ax:
        if a.get_legend_handles_labels()[0]: a.legend(fontsize=8,frameon=False)
    style_figure(fig,ax)
    return fig


def metric_card(label, value, sub="", tone=""):
    st.markdown(
        f"<div class='metric-card {tone}'><div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div><div class='metric-sub'>{sub}</div></div>",
        unsafe_allow_html=True,
    )


def root_locus_summary(info):
    asymptotes = info["asymptotes"]
    summary = [
        {
            "Construction item": "Open-loop poles (K = 0)",
            "Calculated result": ", ".join(f"{p.real:.4g}{p.imag:+.4g}j" for p in info["poles"]) or "None",
        },
        {
            "Construction item": "Open-loop zeros (K → ±∞)",
            "Calculated result": ", ".join(f"{z.real:.4g}{z.imag:+.4g}j" for z in info["zeros"]) or "None",
        },
    ]
    if asymptotes:
        summary.extend([
            {"Construction item": "Asymptote centroid σ", "Calculated result": f"{asymptotes[0]:.5g}"},
            {"Construction item": "Asymptote angles θk", "Calculated result": ", ".join(f"{a:.3g}°" for a in asymptotes[1])},
        ])
    else:
        summary.append({"Construction item": "Asymptotes", "Calculated result": "None (same number of poles and zeros)"})

    cross = "; ".join(f"±j{w:.5g}, Kx = {info['sign'] * gain:.5g}" for w, gain in info["jw_crossings"])
    if info["origin_gain"] is not None:
        cross = (cross + "; " if cross else "") + f"s = 0 at K = {info['sign'] * info['origin_gain']:.5g}"
    summary.extend([
        {
            "Construction item": "Breakaway / entry points",
            "Calculated result": "; ".join(f"s = {point:.5g}, K = {gain:.5g}" for point, gain in info["breakpoints"]) or "None detected",
        },
        {
            "Construction item": "Departure angles",
            "Calculated result": "; ".join(f"at {p.real:.3g}{p.imag:+.3g}j: {angle:.3g}°" for p, angle in info["departures"]) or "Not applicable",
        },
        {
            "Construction item": "Arrival angles",
            "Calculated result": "; ".join(f"at {z.real:.3g}{z.imag:+.3g}j: {angle:.3g}°" for z, angle in info["arrivals"]) or "Not applicable",
        },
        {"Construction item": "Axis crossings / critical gain", "Calculated result": cross or "None in plotted gain range"},
        {"Construction item": "Stability", "Calculated result": info["stable_text"]},
    ])
    return pd.DataFrame(summary)


def render_steps(steps):
    for k, step in enumerate(steps, 1):
        st.markdown(
            f"<div class='step'><span class='step-num'>{k}</span><span class='step-title'>{step['h']}</span></div>",
            unsafe_allow_html=True,
        )
        if step.get("md"):
            st.markdown(step["md"])
        for tex in step.get("tex", []):
            st.latex(tex)


def locus_figure(case, title, view, k_design):
    fig, info = RL.plot_root_locus(
        case["rl_num"], case["rl_den"], title=title, k_max=rl_kmax, view=view, k_design=k_design,
    )
    style_figure(fig, fig.axes)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    return info


def locus_notes(info, sign):
    data = {**info, **info["by_sign"][sign], "sign": sign}
    if data["jw_crossings"]:
        st.info("Imaginary-axis crossing / critical gain: " + "; ".join(
            f"ω = {w:.5g} rad/s at Kx = {sign * g:.5g}" for w, g in data["jw_crossings"]))
    st.caption(data["stable_text"])
    with st.expander("Root-locus construction data (" + ("K > 0" if sign > 0 else "K < 0") + ")", expanded=False):
        st.dataframe(root_locus_summary(data), hide_index=True, use_container_width=True)


# -----------------------------------------------------------------------------
# Main analysis
# -----------------------------------------------------------------------------
if not designs:
    st.info("Choose at least one compensator design from the sidebar to begin.")
    st.stop()

chips = "".join(f"<span class='chip'><b>{k}</b>{v}</span>" for k, v in [
    ("Designs", ", ".join(designs)),
    ("Plants", "all three" if len(plants) > 1 else E.pretty_expr(plants[0][1])),
    ("Settling band", f"{int(E.TOL * 100)}%"),
    ("Locus", "K > 0 and K < 0" if rl_negative else "K > 0"),
])
st.markdown(f"<div class='chips'>{chips}</div>", unsafe_allow_html=True)
summary_slot = st.container()

all_rows, kpi = [], []
fmt = lambda value: "∞" if np.isinf(value) else f"{value:.3g}"

for plant_name, plant_expr, ku in plants:
    try:
        Np, Dp = E.parse_tf(plant_expr)
        baseline = E.baseline(Np, Dp, ku)
    except Exception as exc:
        st.error(f"Invalid plant: {exc}"); continue
    plant_disp = plant_display(plant_name, plant_expr)
    st.markdown(
        f"<div class='section-kicker'>01 / System configuration</div>"
        f"<div class='section-title'>{plant_disp}</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Ku = {ku:g}   ·   Open-loop poles: {E.fmt_poles(np.roots(Dp))}")

    for design_name in designs:
        multipliers = {
            "PID": parse_multipliers(m_pid),
            "Lead-Lag": parse_multipliers(m_ll),
            "Rate feedback": (m_rf,),
        }.get(design_name, (2.0,))

        manual_pid_a = man_a if design_name == "PID" and (plant_name in ("(c)", "Custom") or man_a) else 0.0
        try:
            cases = E.analyze(design_name, Np, Dp, ku, d, multipliers, manual_pid_a, alg_cfg)
        except ValueError as exc:
            with st.expander(f"{E.DESIGN_LABELS.get(design_name, design_name)}  ·  {plant_disp}", expanded=True):
                st.error(f"Design not possible: {exc}")
            continue
        table_rows = []

        for case in cases:
            row = {
                "Plant": E.pretty_expr(plant_expr),
                "Design": design_name,
                "Case": case["label"],
                "Params": case["par"],
                "Overshoot (%)": fmt(case["overshoot"]),
                "Relative stability": fmt(case["relative"]),
                "System type": case["system_type"],
                "Gc(s)": case["gc"],
                "Closed-loop poles": E.fmt_poles(case["poles"]),
                "K0": fmt(case["Ko"]),
                "K1": fmt(case["K1"]),
                f"ts ({int(E.TOL * 100)}%)": "unstable" if np.isnan(case["ts"]) else f"{case['ts']:.2f}",
            }
            table_rows.append(row)
            all_rows.append(row)
            kpi.append((case["label"], plant_disp, case["ts"], case["Ko"], case["K1"]))

        with st.expander(f"{E.DESIGN_LABELS.get(design_name, design_name)}  ·  {plant_disp}", expanded=len(designs) <= 2):
            for index, case in enumerate(cases):
                if len(cases) > 1:
                    st.markdown(f"**{case['label']}**  ·  {case['par']}")
                for warning in case.get("warnings", []):
                    st.warning(warning)

                names = ["Performance overview", "Root locus"] + (["Derivation"] if case.get("steps") else []) + ["Design data"]
                tabs = dict(zip(names, st.tabs(names)))

                with tabs["Performance overview"]:
                    col1, col2, col3, col4 = st.columns(4)
                    unstable = np.isnan(case["ts"])
                    ts_text = "Unstable" if unstable else f"{case['ts']:.3g} s"
                    with col1:
                        metric_card("Settling time", ts_text, f"{int(E.TOL * 100)}% band", "bad" if unstable else "")
                    with col2:
                        metric_card("Steady-state K0", fmt(case["Ko"]))
                    with col3:
                        metric_card("Steady-state K1", fmt(case["K1"]))
                    with col4:
                        metric_card("Closed-loop poles", str(len(case["poles"])))

                    if case.get("Nc") is not None:
                        try:
                            st.markdown("<div class='gc-card'><div class='metric-label'>Compensator</div></div>", unsafe_allow_html=True)
                            st.latex(r"G_c(s)=" + E.tf_tex(case["Nc"], case["Dc"]))
                        except Exception:
                            st.code(case["gc"])
                    else:
                        st.markdown(f"<div class='gc-card'><div class='metric-label'>Compensator</div>{case['gc']}</div>", unsafe_allow_html=True)

                    fig = performance_plot([case], design_name, baseline)
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                with tabs["Root locus"]:
                    if case.get("rl_num") is None or case.get("rl_den") is None:
                        st.info("Root-locus data is not available for this design case.")
                    else:
                        kd = case.get("k_design", case["K"])
                        neg_design = kd is not None and kd < 0
                        title = f"Root Locus · {design_name} · {E.pretty_expr(plant_expr)}"
                        st.caption(
                            "Closed-loop pole trajectories as the scalar gain K of the open loop varies; "
                            "green dots mark the poles of this actual design (K = %.4g)." % kd
                        )
                        try:
                            if rl_negative or neg_design:
                                if neg_design and not rl_negative:
                                    st.warning("This design's loop gain is negative (K = %.4g), so its poles lie on the "
                                               "K < 0 locus. Both loci are shown." % kd)
                                t_pos, t_neg, t_both = st.tabs(["K > 0  (0 → +∞)", "K < 0  (0 → −∞)", "Combined overlay"])
                                with t_pos:
                                    info = locus_figure(case, title + " · K > 0", "positive", kd)
                                    locus_notes(info, 1)
                                with t_neg:
                                    st.caption(
                                        "Complementary (0°) locus: same poles and zeros, but now the angle condition is "
                                        "∠L(s) = 0° (mod 360°), real-axis segments have an even count of poles + zeros to "
                                        "the right, asymptotes are at 360°·k/(n−m)."
                                    )
                                    info = locus_figure(case, title + " · K < 0", "negative", kd)
                                    locus_notes(info, -1)
                                with t_both:
                                    locus_figure(case, title + " · K > 0 (solid) and K < 0 (dashed)", "both", kd)
                            else:
                                info = locus_figure(case, title, "positive", kd)
                                locus_notes(info, 1)
                        except Exception as exc:
                            st.warning(f"Root-locus plot could not be generated for this case: {exc}")

                if "Derivation" in tabs:
                    with tabs["Derivation"]:
                        render_steps(case["steps"])

                with tabs["Design data"]:
                    st.markdown("**Closed-loop transfer function**")
                    st.latex(r"T(s)=" + E.tf_tex(case["closed_num"], case["closed_den"]))
                    st.latex(r"\Delta(s)=" + E.poly_tex(case["closed_den"]) + "=0")
                    st.caption(f"Uncompensated: Ts = {baseline['ts']:.3g} s; K0 = {fmt(baseline['Ko'])}; K1 = {fmt(baseline['K1'])}")
                    case_table = pd.DataFrame([row for row in table_rows if row["Case"] == case["label"]])
                    st.dataframe(case_table.drop(columns=["Plant", "Design"]), hide_index=True, use_container_width=True)

            if len(cases) > 1:
                st.markdown("**Cases at a glance**")
                st.dataframe(pd.DataFrame(table_rows).drop(columns=["Plant", "Design"]), hide_index=True, use_container_width=True)

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

# Summary strip (filled after the analysis so it can use the results).
with summary_slot:
    if kpi:
        stable = [k for k in kpi if not np.isnan(k[2])]
        best = min(stable, key=lambda k: k[2]) if stable else None
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            metric_card("Cases analysed", str(len(kpi)), f"{len(plants)} plant(s) · {len(designs)} design(s)")
        with c2:
            metric_card("Stable cases", f"{len(stable)} / {len(kpi)}", "closed loop", "" if len(stable) == len(kpi) else "warn")
        with c3:
            metric_card("Fastest settling", f"{best[2]:.3g} s" if best else "—", best[0] if best else "no stable case")
        with c4:
            t1 = [k for k in kpi if np.isinf(k[3]) and np.isfinite(k[4])]
            metric_card("Type-1 cases", str(len(t1)), "finite Kv, zero step error")
        st.markdown("<div style='height:.6rem'></div>", unsafe_allow_html=True)

if all_rows:
    st.markdown(
        "<div class='section-kicker'>02 / Comparative analysis</div>"
        "<div class='section-title'>Design comparison</div>",
        unsafe_allow_html=True,
    )
    results = pd.DataFrame(all_rows)
    st.dataframe(results, hide_index=True, use_container_width=True)
    st.download_button(
        "Download results as CSV",
        data=results.to_csv(index=False),
        file_name="control_design_results.csv",
        mime="text/csv",
    )

st.markdown(
    "<div class='section-divider'></div><div style='color:#71877F;font-size:.75rem;'>"
    "Control System Design & Analysis</div>",
    unsafe_allow_html=True,
)
