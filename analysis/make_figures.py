"""
Paper figures (static PDF + PNG) from the evaluation outputs.

    .venv/bin/python analysis/make_figures.py

Fig 1  "The invisible engineer": estimated ISE-relevant postings whose title does /
       does not pass the keyword rule, and the role mix of the hidden ones.
Fig 4  Agreement with the model-consensus reference (F1) vs. model size, all
       open-weight models; the keyword baseline as a reference line.

Palette: categorical slots 1-3 of the validated reference palette (dataviz skill);
text in neutral inks, never in series colors.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
GDIR = ROOT / "data" / "gold_standard" / "2026-10-02"
RES = ROOT / "analysis" / "results"
OUT = ROOT / "manuscript" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "pdf.fonttype": 42,
})

CATEGORY_LABELS = {
    "operations_capacity_analytics": "Operations & capacity",
    "clinical_health_it_systems_analysis": "Clinical / health-IT systems",
    "project_program_management": "Project / program mgmt",
    "data_analytics_bi_decision_support": "Data analytics / BI",
    "supply_chain_logistics": "Supply chain & procurement",
    "process_performance_quality_improvement": "Process / quality improvement",
    "management_engineering": "Management engineering",
    "financial_revenue_cycle_analytics": "Financial / revenue cycle",
    "strategy_planning": "Strategy & planning",
    "other_ise": "Other ISE",
}
PARAMS_B = {  # total parameters (billions); MoE models marked
    "olmo-3_7b-instruct": (7, False), "llama3.1_8b": (8, False), "qwen3.5_9b": (9, False),
    "gemma4_12b": (12, False), "phi4_14b": (14, False), "gpt-oss_20b": (21, True),
    "mistral-small3.2_24b": (24, False), "qwen3.6_27b": (27, False), "gemma4_31b": (31, False),
    "olmo-3.1_32b-instruct": (32, False), "qwen3.6_35b-a3b": (35, True), "llama3.3_70b": (70, False),
    "gpt-oss_120b": (117, True),
}
PRETTY = {"olmo-3_7b-instruct": "OLMo-3 7B", "llama3.1_8b": "Llama-3.1 8B", "qwen3.5_9b": "Qwen3.5 9B",
          "gemma4_12b": "Gemma-4 12B", "phi4_14b": "Phi-4 14B", "gpt-oss_20b": "gpt-oss 20B",
          "mistral-small3.2_24b": "Mistral-Small 24B", "qwen3.6_27b": "Qwen3.6 27B",
          "gemma4_31b": "Gemma-4 31B", "olmo-3.1_32b-instruct": "OLMo-3.1 32B",
          "qwen3.6_35b-a3b": "Qwen3.6 35B-A3B (AgentFull)", "llama3.3_70b": "Llama-3.3 70B",
          "gpt-oss_120b": "gpt-oss 120B"}


LABEL_OFFSETS = {  # (dx, dy, ha) in points, hand-set to avoid collisions
    "llama3.1_8b": (5, -12, "left"), "qwen3.5_9b": (5, 4, "left"),
    "qwen3.6_27b": (6, 6, "left"), "olmo-3.1_32b-instruct": (7, 4, "left"),
    "gpt-oss_120b": (-7, 7, "right"),
}
LEADER_LABELS = {  # dense 20-31B cluster: label in the empty band below, with a leader line
    "gpt-oss_20b": (16.5, 0.53), "mistral-small3.2_24b": (21.5, 0.48), "gemma4_31b": (27.5, 0.43),
}


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def fig1_iceberg():
    s = pd.read_json(GDIR / "sample_full.jsonl", lines=True)
    v = pd.read_csv(GDIR / "silver_labels.csv")[["posting_id", "silver", "silver_category"]]
    d = s.merge(v, on="posting_id")
    rel = d[d.silver == 1]
    visible = rel.loc[rel.b0_match, "weight"].sum()
    hidden = rel.loc[~rel.b0_match, "weight"].sum()
    total = visible + hidden

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
    # (a) one horizontal stacked bar, 2px surface gap between segments
    a.barh([0], [visible], color=BLUE, height=0.5, edgecolor="white", linewidth=2)
    a.barh([0], [hidden], left=[visible], color=ORANGE, height=0.5, edgecolor="white", linewidth=2)
    a.text(visible / 2, 0.42, f"Title reveals ISE\n{visible:.0f} ({visible / total:.0%})", ha="center",
           va="bottom", color=INK, fontsize=8)
    a.text(visible + hidden / 2, 0.42, f"Hidden behind title\n{hidden:.0f} ({hidden / total:.0%})",
           ha="center", va="bottom", color=INK, fontsize=8)
    a.set_xlim(0, total)
    a.set_ylim(-0.4, 1.2)
    a.set_yticks([])
    a.spines["left"].set_visible(False)
    a.set_xlabel("Estimated ISE-relevant open postings\n(10 health systems, 2 Oct 2026)")
    a.set_title("a  Most ISE demand is invisible to keyword search", loc="left", fontsize=9, color=INK)

    # (b) role mix of the hidden postings (weighted), single series -> one hue
    cat = (rel[~rel.b0_match].groupby("silver_category").weight.sum()
           .drop(labels=["not_ise"], errors="ignore").sort_values())
    cat.index = [CATEGORY_LABELS.get(c, c) for c in cat.index]
    b.barh(cat.index, cat.values, color=ORANGE, height=0.6)
    for y, val in enumerate(cat.values):
        b.text(val + total * 0.005, y, f"{val:.0f}", va="center", fontsize=7.5, color=INK2)
    b.set_xlabel("Estimated hidden postings")
    b.set_title("b  What the hidden roles are", loc="left", fontsize=9, color=INK)
    b.tick_params(axis="y", length=0, labelsize=8)
    fig.tight_layout()
    save(fig, "fig1_invisible_engineer")


def fig4_size():
    m = pd.read_csv(RES / "eval_2026-10-02_silver" / "system_metrics.csv")
    full = m[m.system.str.endswith("__full")].copy()
    full["model"] = full.system.str.replace("__full", "", regex=False)
    full = full[full.model.isin(PARAMS_B)]
    full["params"] = full.model.map(lambda k: PARAMS_B[k][0])
    full["panel"] = full.reference.eq("leave-one-out panel")
    b0 = m.loc[m.system == "B0_rule", "f1"].item()

    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.axhline(b0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(6.2, b0 + 0.012, f"TitleScan, F1 = {b0:.2f}", color=INK2, fontsize=7.5)
    for _, r in full.iterrows():
        lo, hi = [float(x) for x in r.f1_ci.strip("[]").split(",")]
        ax.plot([r.params, r.params], [lo, hi], color=GRID, lw=2, zorder=1, solid_capstyle="round")
        ax.scatter(r.params, r.f1, s=42, zorder=3, color="white" if r.panel else BLUE,
                   edgecolors=BLUE if r.panel else "white", linewidths=1.6 if r.panel else 1.5)
        if r.model in LEADER_LABELS:
            ax.annotate(PRETTY[r.model], (r.params, r.f1), xytext=LEADER_LABELS[r.model], textcoords="data",
                        fontsize=7, color=INK, ha="center", va="top",
                        arrowprops={"arrowstyle": "-", "color": "#b9b8b3", "lw": 0.6, "shrinkA": 1, "shrinkB": 4})
            continue
        dx, dy, ha = LABEL_OFFSETS.get(r.model, (5, 3, "left"))
        ax.annotate(PRETTY[r.model], (r.params, r.f1), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xticks([7, 10, 20, 35, 70, 120])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:g}B"))
    ax.set_xlabel("Model size (total parameters, log scale)")
    ax.set_ylabel("F1 vs. model-consensus reference")
    ax.set_ylim(0, 1)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.scatter([], [], s=42, color=BLUE, label="scored against 5-model consensus")
    ax.scatter([], [], s=42, color="white", edgecolors=BLUE, linewidths=1.6,
               label="panel member, scored against the other four")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "fig4_accuracy_vs_size")


SHORT = {"olmo-3_7b-instruct": "OLMo-7B", "llama3.1_8b": "Llama-8B", "qwen3.5_9b": "Qwen3.5-9B",
         "gemma4_12b": "Gemma-4-12B", "phi4_14b": "Phi-14B", "gpt-oss_20b": "gpt-oss-20B",
         "olmo-3.1_32b-instruct": "OLMo-32B", "qwen3.6_35b-a3b": "Qwen3.6-35B-A3B"}


def short(policy):
    def one(p):
        m, mode = p.split("__", 1)
        tag = {"full": "", "full_think": ", reasoning", "title_only": ", title only"}[mode]
        return SHORT.get(m, m) + tag
    if policy == "gemma4_12b__full > qwen3.5_9b__full_think":
        return "AgentCascade (Gemma-4-12B \u2192 Qwen3.5-9B)"
    return " \u2192 ".join(one(x) for x in policy.split(" > "))


def fig_cascade():
    t = pd.read_csv(RES / "cascade" / "policies.csv")
    sel = pd.read_csv(RES / "cascade" / "selected_full_sample.csv").dropna(subset=["policy"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    other = t[~t.pareto]
    ax.scatter(other.tflops_per_posting, other.f1, s=14, color="#c9c8c3", zorder=2, label="all single models and cascades")
    fr = t[t.pareto].sort_values("tflops_per_posting")
    ax.plot(fr.tflops_per_posting, fr.f1, color=BLUE, lw=2, zorder=3, label="cost-quality frontier")
    ax.scatter(fr.tflops_per_posting, fr.f1, s=34, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4)
    for _, r in sel.iterrows():
        row = t[t.policy == r.policy].iloc[0]
        ax.scatter(row.tflops_per_posting, row.f1, s=90, facecolor="none", edgecolor=ORANGE, linewidth=1.6, zorder=5)
    # label only the points discussed in the text, placed in empty space with leader lines
    best = t.loc[t.f1.idxmax()]
    cheap = fr.iloc[0]
    keys = list(dict.fromkeys(list(sel.policy) + [best.policy, cheap.policy]))
    spots = [(4.2, 0.83), (60, 0.66), (25, 0.89), (4.4, 0.38)]
    for pol, (tx, ty) in zip(keys, spots):
        row = t[t.policy == pol].iloc[0]
        ax.annotate(short(pol) + f"\nF1 {row.f1:.2f}, {row.tflops_per_posting:.0f} TFLOPs", (row.tflops_per_posting, row.f1),
                    xytext=(tx, ty), textcoords="data", fontsize=6.8, color=INK, ha="center",
                    arrowprops={"arrowstyle": "-", "color": "#b9b8b3", "lw": 0.6, "shrinkB": 4})
    ax.scatter([], [], s=90, facecolor="none", edgecolor=ORANGE, linewidth=1.6,
               label="chance-constrained choice (recall target 0.80-0.90)")
    ax.set_xscale("log")
    ax.set_xlabel("Expected compute per posting (TFLOPs, log scale)")
    ax.set_ylabel("F1 vs. model-consensus reference")
    ax.set_ylim(0.2, 0.95)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    save(fig, "fig_cascade_frontier")


def fig_spc():
    t = pd.read_csv(RES / "spc" / "spc_results.csv")
    t = t[t.detector.isin(["RATIO", "EWMA", "COMPOSITE"]) & (t.scenario != "in_control")]
    scen = [("collapse", "Collapse"), ("major_50", "\u221250%"), ("partial_25", "\u221225%")]
    cols = {"RATIO": BLUE, "EWMA": ORANGE, "COMPOSITE": AQUA}
    names = {"RATIO": "Historical-ratio rule", "EWMA": "EWMA chart", "COMPOSITE": "Composite rule"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.7), sharey=True)
    for ax, cv in zip(axes, (0.05, 0.10, 0.20)):
        x = np.arange(len(scen)); wbar = 0.26
        for j, det in enumerate(["RATIO", "EWMA", "COMPOSITE"]):
            vals = [t[(t.cv == cv) & (t.detector == det) & (t.scenario == s_)].p_detect_3m.item() for s_, _ in scen]
            ax.bar(x + (j - 1) * wbar, vals, width=wbar, color=cols[det], edgecolor="white", linewidth=1,
                   label=names[det] if cv == 0.05 else None)
        ax.set_xticks(x); ax.set_xticklabels([lbl for _, lbl in scen], fontsize=7)
        ax.set_title(f"month-to-month CV = {cv:.0%}", fontsize=8, color=INK)
        ax.set_ylim(0, 1.05); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].set_ylabel("P(detected within 3 months)")
    fig.legend(loc="upper center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "fig_spc_detection")


def fig_conformal():
    """Price of the recall guarantee for the deployed Gemma-4-12B screen (conformal risk control)."""
    t = pd.read_csv(RES / "conformal" / "price_of_guarantee.csv")
    t = t[t.score == "Gemma-4-12B (deployed screen)"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for alpha, col in ((0.05, BLUE), (0.10, ORANGE)):
        g = t[t.alpha == alpha].sort_values("n_pos")
        lab = f"α = {alpha:.2f}"
        axes[0].plot(g.n_pos, g.mean_flag_rate, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=lab)
        axes[1].plot(g.n_pos, g.mean_test_fnr, color=col, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=lab)
        axes[1].axhline(alpha, color=col, lw=0.9, ls="--")
        axes[1].text(17, alpha + 0.003, f"guaranteed bound \u03b1 = {alpha:.2f}", fontsize=6.8, color=INK2, va="bottom")
    axes[0].set_ylabel("Share of postings sent to\nthe second stage (weighted)")
    axes[0].set_title("(a) Cost of the guarantee", loc="left", fontsize=8.5, color=INK)
    axes[1].set_ylabel("Miss rate on held-out\nrelevant postings")
    axes[1].set_title("(b) Achieved miss rate", loc="left", fontsize=8.5, color=INK)
    axes[1].set_ylim(0, 0.12); axes[0].set_ylim(0, 0.25)
    for ax in axes:
        ax.set_xlabel("Labeled relevant postings used for calibration")
        ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig_conformal_price")


def fig_isebok():
    """Share of relevant postings asking for >= 1 skill in each ISEBoK knowledge area, and the degree gap."""
    ka = {w: pd.read_csv(RES / "skills" / f"knowledge_areas_{w}.csv").set_index("knowledge_area") for w in ("national", "pilot", "contrast")}
    order = ka["national"].drop("Outside ISEBoK").sort_values("share_postings").index.tolist() + ["Outside ISEBoK"]
    order = [o for o in order if ka["national"].loc[o, "share_postings"] >= 0.01 or o == "Outside ISEBoK"]
    labels = [o.replace("Outside ISEBoK", "Outside the ISEBoK") for o in order]
    summ = pd.read_json(RES / "skills" / "summary.json")
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [2.3, 1.1]})
    y = np.arange(len(order)); h = 0.27
    ax.barh(y + h, ka["national"].loc[order, "share_postings"], height=h, color=BLUE, edgecolor="white", linewidth=0.8,
            label="National, cascade-confirmed, relevance-weighted (1,470)")
    ax.barh(y, ka["pilot"].loc[order, "share_postings"], height=h, color=ORANGE, edgecolor="white", linewidth=0.8,
            label="Regional, ISE-relevant (158)")
    ax.barh(y - h, ka["contrast"].reindex(order)["share_postings"].fillna(0), height=h, color="#a8a7a2", edgecolor="white",
            linewidth=0.8, label="Contrast: judged not relevant (150)")
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlim(0, 1); ax.set_xlabel("Share of postings asking for ≥ 1 skill in the area")
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.axhline(len(order) - 1.5, color=INK2, lw=0.6, ls=":")
    ax.set_title("(a) ISEBoK areas demanded", loc="left", fontsize=8.5, color=INK)
    cats = ["Spans \u2265 3 technical\nISEBoK areas", "Accepts any\nengineering degree", "Accepts an\nISE degree"]
    keys = ["share_with_3plus_core_technical_areas", "share_accepting_any_engineering_degree", "share_accepting_ise_degree"]
    yb = np.arange(len(cats))[::-1]; hb = 0.38
    nat = [summ.loc[k, "national"] for k in keys]; pil = [summ.loc[k, "pilot"] for k in keys]
    ax2.barh(yb + hb / 2, nat, height=hb, color=BLUE, edgecolor="white", linewidth=1)
    ax2.barh(yb - hb / 2, pil, height=hb, color=ORANGE, edgecolor="white", linewidth=1)
    con = [summ.loc[k, "contrast"] for k in keys]
    ax2.scatter(con, yb, marker="|", s=160, color=INK2, linewidths=1.6, zorder=5, label="not ISE-relevant")
    for yi, v in zip(yb + hb / 2, nat):
        ax2.text(v + 0.03, yi, f"{v:.0%}", va="center", fontsize=7, color=INK)
    for yi, v in zip(yb - hb / 2, pil):
        ax2.text(v + 0.03, yi, f"{v:.0%}", va="center", fontsize=7, color=INK2)
    ax2.set_yticks(yb); ax2.set_yticklabels(cats, fontsize=7.2)
    ax2.set_xlim(0, 1.25); ax2.set_xticks([0, 0.5, 1]); ax2.set_xlabel("Share of postings")
    ax2.xaxis.grid(True, color=GRID, lw=0.6); ax2.set_axisbelow(True)
    ax2.set_title("(b) Skills vs. degrees named", loc="left", fontsize=8.5, color=INK)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(h1 + h2, l1 + ["contrast (marker in b)"], loc="lower center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    save(fig, "fig_isebok")


if __name__ == "__main__":
    fig_isebok()
    fig1_iceberg()
    fig4_size()
    fig_cascade()
    fig_spc()
    fig_conformal()
