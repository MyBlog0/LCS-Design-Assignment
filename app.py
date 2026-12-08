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
    page_title="Pole Position | Compensator Design Lab",
    page_icon="〽️",
)

SEA = {
    "ink": "#193A32",
    "green": "#398873",
    "green_dark": "#246B59",
    "sage": "#78A995",
    "mint": "#DCEFE7",
    "bg": "#F4F8F6",
    "panel": "#FFFFFF",
    "soft": "#EAF3EF",
    "muted": "#71877F",
    "border": "#DCE8E2",
    "amber": "#D29B63",
    "blue": "#7395B5",
    "purple": "#A58BAF",
}

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {{
        --bg: {SEA['bg']};
        --surface: {SEA['panel']};
        --surface-soft: {SEA['soft']};
        --ink: {SEA['ink']};
        --muted: {SEA['muted']};
        --green: {SEA['green']};
        --green-dark: {SEA['green_dark']};
        --mint: {SEA['mint']};
        --border: {SEA['border']};
    }}

    html, body, [class*="css"] {{
        font-family: 'Manrope', sans-serif;
        color: var(--ink);
    }}
    .stApp {{ background: var(--bg); }}
    .block-container {{ max-width: 1500px; padding-top: 2rem; padding-bottom: 4rem; }}
    [data-testid="stHeader"] {{ background: rgba(244,248,246,.94); }}

    [data-testid="stSidebar"] {{
        background: #EAF3EF;
        border-right: 1px solid var(--border);
    }}
    [data-testid="stSidebar"] * {{ color: var(--ink); }}
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{ color: var(--green-dark); }}
    [data-testid="stSidebar"] label {{ font-weight: 650; }}

    h1, h2, h3, h4 {{ color: var(--ink); letter-spacing: -.035em; }}
    p, label {{ color: var(--ink); }}

    .hero {{
        padding: 2rem 2.2rem;
        border: 1px solid #C9E1D6;
        border-radius: 20px;
        background: linear-gradient(115deg, #E3F1EA 0%, #F8FBF9 65%, #D8EDE3 100%);
        margin-bottom: 1.7rem;
    }}
    .eyebrow {{
        color: var(--green);
        text-transform: uppercase;
        letter-spacing: .19em;
        font-size: .70rem;
        font-weight: 800;
    }}
    .hero h1 {{
        color: var(--ink);
        font-size: clamp(2.2rem, 4vw, 3.25rem);
        letter-spacing: -.06em;
        line-height: 1.05;
        margin: .55rem 0 .7rem;
    }}
    .hero p {{ color: #58766B; margin: 0; font-size: 1rem; max-width: 850px; }}
    .hero-tag {{
        display: inline-block;
        margin-top: 1.05rem;
        margin-right: .4rem;
        padding: .38rem .75rem;
        border-radius: 7px;
        border: 1px solid #C4DED1;
        background: rgba(255,255,255,.72);
        color: var(--green-dark);
        font-size: .72rem;
        font-weight: 750;
    }}

    .section-kicker {{
        color: var(--green);
        font-size: .69rem;
        font-weight: 800;
        letter-spacing: .16em;
        text-transform: uppercase;
        margin: .45rem 0 .25rem;
    }}
    .section-title {{
        color: var(--ink);
        font-size: 1.42rem;
        font-weight: 800;
        letter-spacing: -.04em;
        margin: 0 0 .9rem;
    }}
    .section-divider {{ height: 1px; background: var(--border); margin: 1.5rem 0; }}

    .metric-card {{
        background: white;
        border: 1px solid var(--border);
        border-top: 3px solid var(--green);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        min-height: 98px;
        box-shadow: 0 3px 12px rgba(31,76,60,.035);
    }}
    .metric-label {{ color: var(--muted); font-size: .68rem; text-transform: uppercase; letter-spacing: .11em; font-weight: 800; }}
    .metric-value {{ color: var(--green-dark); font-size: 1.18rem; font-weight: 800; margin-top: .35rem; overflow-wrap: anywhere; }}
    .metric-sub {{ color: var(--muted); font-size: .74rem; margin-top: .2rem; }}

    div[data-testid="stExpander"] {{ border: 1px solid var(--border); border-radius: 12px; background: white; }}
    div[data-testid="stExpander"] summary {{ color: var(--ink); font-weight: 750; }}
    .stTabs [data-baseweb="tab-list"] {{ gap: .45rem; border-bottom: 1px solid var(--border); }}
    .stTabs [data-baseweb="tab"] {{
        background: transparent; border: 1px solid transparent;
        border-radius: 8px 8px 0 0; padding: .62rem .95rem;
        color: var(--muted); font-weight: 750;
    }}
    .stTabs [aria-selected="true"] {{
        background: var(--mint) !important; color: var(--green-dark) !important;
        border-color: #C5DED2 !important;
    }}

    .stButton button, .stDownloadButton button {{
        border-radius: 8px; border: 1px solid var(--green);
        background: var(--green); color: white; font-weight: 750;
        transition: .18s ease;
    }}
    .stButton button:hover, .stDownloadButton button:hover {{
        background: var(--green-dark); border-color: var(--green-dark); color: white;
    }}
    .stTextInput input, .stNumberInput input {{
        border-radius: 8px; border-color: var(--border); background: white; color: var(--ink);
    }}
    .stSelectbox [data-baseweb="select"] > div,
    .stMultiSelect [data-baseweb="select"] > div {{
        border-radius: 8px; border-color: var(--border); background: white;
    }}
    .stDataFrame {{ border: 1px solid var(--border); border-radius: 10px; overflow: hidden; }}
    .stAlert {{ border-radius: 10px; }}
    hr {{ border-color: var(--border); }}
    small, .stCaption {{ color: var(--muted) !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">Control Systems · Interactive Engineering Workbench</div>
        <h1>POLE POSITION<span style="color:#398873">.</span></h1>
        <p>
            Explore classical compensator design through system response,
            pole-zero behaviour, root-locus construction, and performance analysis.
        </p>
        <span class="hero-tag">D5.11 — D5.16</span>
        <span class="hero-tag">7 Compensator Designs</span>
        <span class="hero-tag">Root Locus Analysis</span>
        <span class="hero-tag">Performance Evaluation</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar: design controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### DESIGN CONFIGURATION")
    st.caption("Choose the plant, compensators, and analysis settings.")
    sel = st.multiselect("Compensator(s)", ["All"] + E.DESIGNS, default=["PI"])
    pc = st.selectbox("Plant", list(E.PRESETS) + ["Custom", "All three book plants"])

    if pc == "Custom":
        expr = st.text_input("Gp(s)", "1/(s*(s+2))")
        Ku = st.number_input("Ku (uncompensated gain, K = Ku)", value=2.0)

    st.markdown("---")
    st.markdown("**Controller parameters**")
    d = st.number_input("d (lag/lead ratio)", value=10.0)
    m_pid = st.text_input("PID: K multipliers (× Ku)", "2,4")
    m_ll = st.text_input("Lead-lag: K multipliers (× Ku·d)", "1,2")
    m_rf = st.number_input("Rate feedback: K = m × Ku", value=2.0)
    man_a = st.number_input(
        "PID: manual a (0 = auto from PI)",
        value=0.0,
        help="Book's (c) PID uses a=1.64, not the PI optimum 0.98.",
    )

    st.markdown("---")
    st.markdown("**Analysis settings**")
    E.TOL = st.radio("Settling band", [0.05, 0.02], format_func=lambda x: f"{int(x * 100)}%")
    st.number_input(
        "Maximum root-locus gain K",
        min_value=1.0,
        value=1000.0,
        step=100.0,
        key="rl_kmax",
        help="The plotted positive-gain range is K = 0 to this value.",
    )
    st.checkbox("Also show negative-gain locus (K < 0)", value=False, key="rl_negative")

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
        axis.set_facecolor("#F8FBF9")
        axis.tick_params(colors="#58766B", labelsize=8)
        axis.xaxis.label.set_color("#35594D")
        axis.yaxis.label.set_color("#35594D")
        axis.title.set_color("#193A32")
        for spine in axis.spines.values():
            spine.set_color("#DCE8E2")
        axis.grid(True, color="#AFCBBE", alpha=0.38, linestyle=":", linewidth=.8)


def performance_plot(cases, title):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.0))
    palette = [SEA["green"], SEA["sage"], SEA["amber"], SEA["blue"], SEA["purple"]]

    for i, case in enumerate(cases):
        color = palette[i % len(palette)]
        if case["t"] is not None:
            ax[0].plot(case["t"], case["y"], color=color, lw=2.0, label=case["label"])
        else:
            ax[0].text(.5, .5, "UNSTABLE", color="#B45353", transform=ax[0].transAxes, ha="center")

        ax[1].scatter(
            case["poles"].real, case["poles"].imag,
            marker="x", s=65, linewidths=2, color=color, label=case["label"], zorder=4,
        )
        if len(case["zeros"]):
            ax[1].scatter(
                case["zeros"].real, case["zeros"].imag,
                marker="o", s=65, facecolors="none", edgecolors=color, linewidths=1.7,
            )

    first = cases[0]
    if first["t"] is not None:
        ax[0].axhline(first["yf"] * (1 + E.TOL), ls="--", color=SEA["amber"], lw=1.0, alpha=.85)
        ax[0].axhline(first["yf"] * (1 - E.TOL), ls="--", color=SEA["amber"], lw=1.0, alpha=.85)
        valid_ts = [case["ts"] for case in cases if np.isfinite(case["ts"])]
        if valid_ts:
            ax[0].set_xlim(0, 2.5 * max(valid_ts))

    ax[0].set(title=f"Step response · {title}", xlabel="Time (s)", ylabel="Output")
    ax[0].legend(fontsize=7, frameon=False)
    ax[1].axvline(0, color="#AFCBBE", lw=1.0)
    ax[1].set(title="Closed-loop pole-zero map", xlabel="Real", ylabel="Imaginary")

    if first["sweep"] is not None:
        gains, values = first["sweep"]
        ax[2].semilogx(gains, values, color=SEA["green"], lw=2.2)
        try:
            optimum = float(first["par"].split("=")[1].split(",")[0])
            ax[2].axvline(optimum, color=SEA["amber"], ls="--", lw=1.4, label=f"Selected = {optimum:.3g}")
            ax[2].legend(fontsize=7, frameon=False)
        except (ValueError, IndexError):
            pass
        ax[2].set(title="Stability optimisation", xlabel="Design parameter", ylabel="Max Re(pole)")
        ax[2].set_ylim(max(min(values) - 1, -10), 0.5)
    else:
        ax[2].axis("off")
        ax[2].text(.05, .5, "Parameter selected from\ncontroller optimisation", color=SEA["muted"], transform=ax[2].transAxes)

    style_figure(fig, ax)
    fig.tight_layout(pad=2.0)
    return fig


def metric_card(label, value, sub=""):
    st.markdown(
        f"<div class='metric-card'><div class='metric-label'>{label}</div>"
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
            "Construction item": "Open-loop zeros (K → ∞)",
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
        {
            "Construction item": "jω-axis crossings / critical gain",
            "Calculated result": "; ".join(f"±j{w:.5g}, Kx = {gain:.5g}" for w, gain in info["jw_crossings"]) or "None in plotted gain range",
        },
    ])
    return pd.DataFrame(summary)


# -----------------------------------------------------------------------------
# Main analysis
# -----------------------------------------------------------------------------
if not designs:
    st.info("Choose at least one compensator design from the sidebar to begin.")
    st.stop()

all_rows = []

for plant_name, plant_expr, ku in plants:
    Np, Dp = E.parse_tf(plant_expr)
    st.markdown(
        f"<div class='section-kicker'>01 / System configuration</div>"
        f"<div class='section-title'>Plant {plant_name}</div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Gp(s) = {plant_expr}   ·   Ku = {ku:g}   ·   Open-loop poles: {E.fmt_poles(np.roots(Dp))}")

    for design_name in designs:
        multipliers = {
            "PID": parse_multipliers(m_pid),
            "Lead-Lag": parse_multipliers(m_ll),
            "Rate feedback": (m_rf,),
        }.get(design_name, (2.0,))

        manual_pid_a = man_a if design_name == "PID" and (plant_name in ("(c)", "Custom") or man_a) else 0.0
        cases = E.analyze(design_name, Np, Dp, ku, d, multipliers, manual_pid_a)
        table_rows = []

        for case in cases:
            fmt = lambda value: "∞" if np.isinf(value) else f"{value:.3g}"
            row = {
                "Plant": plant_name,
                "Design": design_name,
                "Case": case["label"],
                "Params": case["par"],
                "Book a/A": str(E.BOOK.get((plant_name, design_name), "")),
                "Gc(s)": case["gc"],
                "Closed-loop poles": E.fmt_poles(case["poles"]),
                "K0": fmt(case["Ko"]),
                "K1": fmt(case["K1"]),
                f"ts ({int(E.TOL * 100)}%)": "unstable" if np.isnan(case["ts"]) else f"{case['ts']:.2f}",
            }
            table_rows.append(row)
            all_rows.append(row)

        with st.expander(f"{design_name}  ·  Plant {plant_name}", expanded=len(designs) <= 2):
            for index, case in enumerate(cases):
                if len(cases) > 1:
                    st.markdown(f"**{case['label']}**  ·  {case['par']}")

                tabs = st.tabs(["Performance overview", "Root locus", "Design data"])

                with tabs[0]:
                    col1, col2, col3, col4 = st.columns(4)
                    ts_text = "Unstable" if np.isnan(case["ts"]) else f"{case['ts']:.3g} s"
                    with col1:
                        metric_card("Settling time", ts_text, f"{int(E.TOL * 100)}% band")
                    with col2:
                        metric_card("Steady-state K0", fmt(case["Ko"]))
                    with col3:
                        metric_card("Steady-state K1", fmt(case["K1"]))
                    with col4:
                        metric_card("Closed-loop poles", str(len(case["poles"])))

                    fig = performance_plot([case], f"{design_name} · {plant_name}")
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                with tabs[1]:
                    if case.get("rl_num") is None or case.get("rl_den") is None:
                        st.info("Root-locus data is not available for this design case.")
                    else:
                        st.caption(
                            "Closed-loop pole trajectories as scalar gain K varies. "
                            "The root-locus branches use one consistent color; construction annotations are color-coded."
                        )
                        try:
                            rl_fig, rl_info = RL.plot_root_locus(
                                case["rl_num"],
                                case["rl_den"],
                                title=f"Root Locus · {design_name} · Plant {plant_name}",
                                k_max=rl_kmax,
                                include_negative=rl_negative,
                            )
                            style_figure(rl_fig, rl_fig.axes)
                            st.pyplot(rl_fig, use_container_width=True)
                            plt.close(rl_fig)

                            if rl_info["jw_crossings"]:
                                crossings = "; ".join(
                                    f"ω = {w:.5g} rad/s at Kx = {gain:.5g}"
                                    for w, gain in rl_info["jw_crossings"]
                                )
                                st.info("Imaginary-axis crossing / critical gain: " + crossings)
                            else:
                                st.caption(
                                    "No jω-axis crossing detected within the plotted positive-gain range; "
                                    "no positive-gain stability limit was found in this range."
                                )

                            with st.expander("Root-locus construction data", expanded=False):
                                st.dataframe(root_locus_summary(rl_info), hide_index=True, use_container_width=True)
                        except Exception as exc:
                            st.warning(f"Root-locus plot could not be generated for this case: {exc}")

                with tabs[2]:
                    case_table = pd.DataFrame([row for row in table_rows if row["Case"] == case["label"]])
                    st.dataframe(case_table.drop(columns=["Plant", "Design"]), hide_index=True, use_container_width=True)

            if len(cases) > 1:
                st.markdown("**Cases at a glance**")
                st.dataframe(pd.DataFrame(table_rows).drop(columns=["Plant", "Design"]), hide_index=True, use_container_width=True)

    st.markdown("<div class='section-divider'></div>", unsafe_allow_html=True)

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
        file_name="pole_position_results.csv",
        mime="text/csv",
    )

st.markdown(
    "<div class='section-divider'></div><div style='color:#71877F;font-size:.75rem;'>"
    "POLE POSITION · Compensator Design Lab · Classical Control Systems</div>",
    unsafe_allow_html=True,
)
