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
        --bg: {SEA['bg']}; --surface: {SEA['panel']}; --surface-soft: {SEA['soft']};
        --ink: {SEA['ink']}; --muted: {SEA['muted']}; --green: {SEA['green']};
        --green-dark: {SEA['green_dark']}; --mint: {SEA['mint']}; --border: {SEA['border']};
        --shadow: 0 6px 22px rgba(31,76,60,.07);
    }}
    html, body, [class*="css"] {{ font-family: 'Manrope', sans-serif; color: var(--ink); }}
    .stApp {{ background: radial-gradient(1200px 500px at 85% -10%, #DDEFE7 0%, rgba(244,248,246,0) 60%), var(--bg); }}
    .block-container {{ max-width: 1500px; padding-top: 1.6rem; padding-bottom: 4rem; }}
    [data-testid="stHeader"] {{ background: rgba(244,248,246,.85); backdrop-filter: blur(8px); }}

    [data-testid="stSidebar"] {{ background: linear-gradient(180deg,#EAF3EF 0%,#E1EEE8 100%); border-right: 1px solid var(--border); }}
    [data-testid="stSidebar"] * {{ color: var(--ink); }}
    [data-testid="stSidebar"] label {{ font-weight: 650; font-size: .86rem; }}
    .side-title {{ display:flex; align-items:center; gap:.55rem; font-weight:800; font-size:.78rem; letter-spacing:.14em;
        text-transform:uppercase; color: var(--green-dark); margin: 1.1rem 0 .35rem; }}
    .side-title .dot {{ width:.55rem; height:.55rem; border-radius:50%; background: var(--green); box-shadow:0 0 0 4px rgba(57,136,115,.16); }}
    .plant-preview {{ background:#fff; border:1px solid var(--border); border-radius:12px; padding:.2rem .6rem; margin:.3rem 0 .6rem; }}

    h1, h2, h3, h4 {{ color: var(--ink); letter-spacing: -.035em; }}
    p, label {{ color: var(--ink); }}

    .hero {{ position:relative; overflow:hidden; padding: 2.2rem 2.4rem; border: 1px solid #C2DDD0; border-radius: 22px;
        background: linear-gradient(115deg, #DDEFE6 0%, #F7FBF9 60%, #CFE8DB 100%); margin-bottom: 1.4rem; box-shadow: var(--shadow); }}
    .hero::after {{ content:""; position:absolute; right:-60px; top:-60px; width:300px; height:300px; border-radius:50%;
        background: radial-gradient(circle, rgba(57,136,115,.22) 0%, rgba(57,136,115,0) 70%); }}
    .hero::before {{ content:""; position:absolute; inset:0; opacity:.5;
        background-image: linear-gradient(rgba(57,136,115,.08) 1px, transparent 1px), linear-gradient(90deg, rgba(57,136,115,.08) 1px, transparent 1px);
        background-size: 34px 34px; -webkit-mask-image: linear-gradient(90deg, transparent 35%, #000 100%); mask-image: linear-gradient(90deg, transparent 35%, #000 100%); }}
    .hero > * {{ position:relative; z-index:1; }}
    .eyebrow {{ color: var(--green); text-transform: uppercase; letter-spacing: .19em; font-size: .70rem; font-weight: 800; }}
    .hero h1 {{ color: var(--ink); font-size: clamp(2.2rem, 4vw, 3.25rem); letter-spacing: -.06em; line-height: 1.05; margin: .55rem 0 .7rem; }}
    .hero p {{ color: #58766B; margin: 0; font-size: 1rem; max-width: 850px; }}
    .hero-tag {{ display:inline-block; margin-top:1.05rem; margin-right:.4rem; padding:.38rem .8rem; border-radius:999px;
        border:1px solid #C4DED1; background: rgba(255,255,255,.8); color: var(--green-dark); font-size:.72rem; font-weight:750; }}

    .chips {{ display:flex; flex-wrap:wrap; gap:.45rem; margin: 0 0 1.2rem; }}
    .chip {{ background:#fff; border:1px solid var(--border); border-radius:999px; padding:.3rem .75rem; font-size:.74rem; font-weight:700; color:var(--green-dark); }}
    .chip b {{ color: var(--muted); font-weight:700; margin-right:.3rem; }}

    .section-kicker {{ color: var(--green); font-size:.69rem; font-weight:800; letter-spacing:.16em; text-transform:uppercase; margin:.45rem 0 .25rem; }}
    .section-title {{ color: var(--ink); font-size:1.5rem; font-weight:800; letter-spacing:-.04em; margin:0 0 .6rem; }}
    .section-divider {{ height:1px; background: linear-gradient(90deg, var(--border), rgba(220,232,226,0)); margin:1.6rem 0; }}

    .metric-card {{ background:white; border:1px solid var(--border); border-top:3px solid var(--green); border-radius:14px;
        padding:1rem 1.1rem; min-height:98px; box-shadow: var(--shadow); transition: transform .18s ease, box-shadow .18s ease; }}
    .metric-card:hover {{ transform: translateY(-2px); box-shadow: 0 10px 26px rgba(31,76,60,.11); }}
    .metric-card.bad {{ border-top-color:#C25B5B; }} .metric-card.warn {{ border-top-color:#D29B63; }}
    .metric-label {{ color: var(--muted); font-size:.68rem; text-transform:uppercase; letter-spacing:.11em; font-weight:800; }}
    .metric-value {{ color: var(--green-dark); font-size:1.28rem; font-weight:800; margin-top:.35rem; overflow-wrap:anywhere; }}
    .metric-card.bad .metric-value {{ color:#B04646; }}
    .metric-sub {{ color: var(--muted); font-size:.74rem; margin-top:.2rem; }}

    .gc-card {{ background:#fff; border:1px solid var(--border); border-left:4px solid var(--green); border-radius:12px; padding:.5rem 1rem; margin:.8rem 0 .4rem; }}
    .gc-card .metric-label {{ margin-top:.4rem; }}

    .step {{ display:flex; align-items:center; gap:.7rem; margin:1.1rem 0 .3rem; }}
    .step-num {{ width:1.7rem; height:1.7rem; border-radius:50%; background:var(--green); color:#fff; font-weight:800; font-size:.8rem;
        display:inline-flex; align-items:center; justify-content:center; flex:none; }}
    .step-title {{ font-weight:800; font-size:1rem; letter-spacing:-.02em; }}

    div[data-testid="stExpander"] {{ border:1px solid var(--border); border-radius:14px; background:white; box-shadow: var(--shadow); }}
    div[data-testid="stExpander"] summary {{ color: var(--ink); font-weight:750; }}
    .stTabs [data-baseweb="tab-list"] {{ gap:.4rem; border-bottom:1px solid var(--border); }}
    .stTabs [data-baseweb="tab"] {{ background:transparent; border:1px solid transparent; border-radius:10px 10px 0 0; padding:.6rem 1rem; color:var(--muted); font-weight:750; }}
    .stTabs [aria-selected="true"] {{ background: var(--mint) !important; color: var(--green-dark) !important; border-color:#C5DED2 !important; }}
    .stTabs [data-baseweb="tab-highlight"] {{ background-color: var(--green) !important; }}

    span[data-baseweb="tag"] {{ background: var(--green) !important; color:#fff !important; border-radius:6px; }}
    span[data-baseweb="tag"] * {{ color:#fff !important; }}
    .stButton button, .stDownloadButton button {{ border-radius:10px; border:1px solid var(--green); background:var(--green); color:white; font-weight:750; transition:.18s ease; }}
    .stButton button:hover, .stDownloadButton button:hover {{ background:var(--green-dark); border-color:var(--green-dark); color:white; transform: translateY(-1px); }}
    .stTextInput input, .stNumberInput input {{ border-radius:10px; border-color:var(--border); background:white; color:var(--ink); }}
    .stSelectbox [data-baseweb="select"] > div, .stMultiSelect [data-baseweb="select"] > div {{ border-radius:10px; border-color:var(--border); background:white; }}
    .stDataFrame {{ border:1px solid var(--border); border-radius:12px; overflow:hidden; }}
    .stAlert {{ border-radius:12px; }}
    hr {{ border-color: var(--border); }}
    small, .stCaption {{ color: var(--muted) !important; }}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    f"""
    <div class="hero">
        <div class="eyebrow">Control Systems · Interactive Engineering Workbench</div>
        <h1>POLE POSITION<span style="color:#398873">.</span></h1>
        <p>
            Explore classical compensator design through system response,
            pole-zero behaviour, root-locus construction, algebraic pole placement,
            and performance analysis.
        </p>
        <span class="hero-tag">D5.11 — D5.16</span>
        <span class="hero-tag">{len(E.DESIGNS)} Compensator Designs</span>
        <span class="hero-tag">Algebraic Pole Placement</span>
        <span class="hero-tag">Root Locus K &gt; 0 and K &lt; 0</span>
        <span class="hero-tag">Performance Evaluation</span>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar: design controls
# -----------------------------------------------------------------------------
def plant_option(key):
    """Selectbox text: the actual plant, never a/b/c."""
    if key == "Custom":
        return "Custom Gp(s)…"
    if key.startswith("All"):
        return "All three book plants"
    return "Gp(s) = " + E.pretty_expr(E.PRESETS[key][0])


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
    pc = st.selectbox("Plant", list(E.PRESETS) + ["Custom", "All three book plants"], format_func=plant_option)

    if pc == "Custom":
        expr = st.text_input("Gp(s)", "1/(s*(s+2))")
        Ku = st.number_input("Ku (uncompensated gain, K = Ku)", value=2.0)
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
        "Also show negative-gain locus (K < 0)", value=False, key="rl_negative",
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
        ax[2].text(.05, .5, first.get("note", "Parameter selected from\ncontroller optimisation"), color=SEA["muted"], transform=ax[2].transAxes)

    style_figure(fig, ax)
    fig.tight_layout(pad=2.0)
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
    Np, Dp = E.parse_tf(plant_expr)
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
                "Book a/A": str(E.BOOK.get((plant_name, design_name), "")),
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

                    fig = performance_plot([case], f"{design_name} · {plant_disp}")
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
        file_name="pole_position_results.csv",
        mime="text/csv",
    )

st.markdown(
    "<div class='section-divider'></div><div style='color:#71877F;font-size:.75rem;'>"
    "POLE POSITION · Compensator Design Lab · Classical Control Systems</div>",
    unsafe_allow_html=True,
)
