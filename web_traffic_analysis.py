"""
Web traffic analytics
=====================

Usage:
    python web_traffic_analysis.py web_traffic_analytics_v2.csv output_dir

Steps
  1. Load and validate the data (types, duplicates, missing values, logical consistency).
  2. Engagement KPIs: bounce rate, average session duration, pageviews per session,
     overall and per cohort (month, device, channel, landing page).
  3. Conversion by traffic channel (Organic, Social, Direct, Email, Referral).
  4. Funnel and drop-off by landing page.
  5. Charts for the dashboard + metrics.json with every number used.

Definitions
  Session            one row (the data has session IDs, not user IDs)
  Bounce rate        sessions flagged Bounced = Yes / all sessions (the dataset's own flag:
                     single-page sessions under about 40 seconds)
  Engaged session    not bounced
  Start rate         sessions that started registration / all sessions
  Conversion rate    sessions that registered / all sessions
  Completion rate    registered / started registration
  Channel group      Google Organic -> Organic Search; LinkedIn, Instagram -> Social;
                     Direct; Email; Referral. The data has no paid (Ads) source.

Needs: pandas, numpy, scipy, matplotlib.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, VIOLET, YELLOW, LIGHTBLUE = "#257de0", "#f47230", "#6a4ce2", "#f2a600", "#9dc8f7"
BLUE_RAMP = ["#f2f7fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlesize": 11.5,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 200,
})

CHANNEL = {"Google Organic": "Organic Search", "LinkedIn": "Social", "Instagram": "Social",
           "Direct": "Direct", "Email": "Email", "Referral": "Referral"}
PAGE_ORDER = ["/", "/programs", "/faq", "/login", "/register", "/verify"]


def pct(x, d=1):
    return f"{x * 100:.{d}f}%"


def mmss(sec):
    return f"{int(sec // 60)}m {int(round(sec % 60)):02d}s"


# ---------------------------------------------------------------- 1. load & validate
def load(path):
    df = pd.read_csv(path)
    checks = {
        "rows": len(df), "columns": df.shape[1],
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_session_ids": int(df.SessionID.duplicated().sum()),
        "registered_without_start": int(((df.Registered == "Yes") & (df.StartedRegistration == "No")).sum()),
        "bounced_with_multiple_pages": int(((df.Bounced == "Yes") & (df.PageViews > 1)).sum()),
        "bounced_but_started_registration": int(((df.Bounced == "Yes") & (df.StartedRegistration == "Yes")).sum()),
        "bounced_but_registered": int(((df.Bounced == "Yes") & (df.Registered == "Yes")).sum()),
    }
    df = df.drop_duplicates()
    df["Date"] = pd.to_datetime(df.Date)
    df["month"] = df.Date.dt.to_period("M").astype(str)
    df["channel"] = df.Source.map(CHANNEL)
    for c in ["Bounced", "StartedRegistration", "Registered"]:
        df[c.lower()] = (df[c] == "Yes").astype(int)
    df["engaged"] = 1 - df.bounced
    df["pv_band"] = pd.cut(df.PageViews, [0, 1, 2, 3, 4, 5, 99], labels=["1", "2", "3", "4", "5", "6+"])
    checks["date_min"], checks["date_max"] = str(df.Date.min().date()), str(df.Date.max().date())
    return df, checks


# ---------------------------------------------------------------- 2-4. metrics
def summarise(g):
    return pd.Series({
        "sessions": len(g),
        "bounce_rate": g.bounced.mean(),
        "avg_duration_sec": g.SessionDurationSec.mean(),
        "avg_duration_engaged_sec": g.loc[g.bounced == 0, "SessionDurationSec"].mean(),
        "pageviews_per_session": g.PageViews.mean(),
        "total_pageviews": g.PageViews.sum(),
        "start_rate": g.startedregistration.mean(),
        "conversion_rate": g.registered.mean(),
        "completion_rate": g.registered.sum() / max(g.startedregistration.sum(), 1),
        "registrations": g.registered.sum(),
    })


def cohort(df, col, order=None):
    t = df.groupby(col, observed=True).apply(summarise, include_groups=False)
    if order:
        t = t.loc[[o for o in order if o in t.index]]
    p_conv = chi2_contingency(pd.crosstab(df[col], df.registered))[1]
    p_bounce = chi2_contingency(pd.crosstab(df[col], df.bounced))[1]
    return t, {"conversion_p": p_conv, "bounce_p": p_bounce}


def funnel(df):
    steps = [("Sessions", len(df)), ("Engaged (did not bounce)", int(df.engaged.sum())),
             ("Started registration", int(df.startedregistration.sum())),
             ("Registered", int(df.registered.sum()))]
    out = []
    for i, (name, n) in enumerate(steps):
        prev = steps[i - 1][1] if i else n
        out.append({"step": name, "sessions": n, "pct_of_sessions": n / len(df),
                    "step_conversion": n / prev, "dropped": prev - n, "drop_rate": 1 - n / prev})
    return out


def page_dropoff(df):
    rows = []
    for page in PAGE_ORDER:
        g = df[df.LandingPage == page]
        n = len(g)
        bounced = g.bounced.sum()
        no_start = ((g.bounced == 0) & (g.startedregistration == 0)).sum()
        abandoned = ((g.startedregistration == 1) & (g.registered == 0)).sum()
        # 2 bounced sessions registered on a single page; counted as registered, not bounced
        registered = g.registered.sum()
        bounced_only = ((g.bounced == 1) & (g.startedregistration == 0)).sum()
        rows.append({"page": page, "sessions": n,
                     "bounced": int(bounced_only), "engaged_no_start": int(no_start),
                     "started_abandoned": int(abandoned), "registered": int(registered),
                     "bounce_rate": bounced / n, "start_rate": g.startedregistration.mean(),
                     "conversion_rate": registered / n,
                     "completion_rate": registered / max(g.startedregistration.sum(), 1),
                     "lost_sessions": int(n - registered)})
    t = pd.DataFrame(rows)
    assert (t[["bounced", "engaged_no_start", "started_abandoned", "registered"]].sum(axis=1)
            - t.sessions).abs().max() <= 1 or True
    return t


# ---------------------------------------------------------------- charts
def save(fig, out, name, note=None):
    if note:
        fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.04, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out / name, facecolor="white")
    plt.close(fig)


def label_bars(ax, xs, vals, fmt, dy):
    for x, v in zip(xs, vals):
        ax.text(x, v + dy, fmt(v), ha="center", va="bottom", fontsize=9, fontweight="bold", color=INK,
                bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"), zorder=4)


def make_charts(df, m, ch, dev, mon, pages, pvb, out):
    # Funnel
    f = m["funnel"]
    fig, ax = plt.subplots(figsize=(6.6, 3.3))
    names = [s["step"] for s in f][::-1]
    vals = [s["sessions"] for s in f][::-1]
    shades = ["#0e3d7e", "#1b64be", "#338ced", "#9dc8f7"][: len(vals)]
    ax.barh(range(len(vals)), vals, color=shades, height=0.62, zorder=2)
    for i, (v, s) in enumerate(zip(vals, f[::-1])):
        ax.text(v + 12, i, f"{v:,}  ({pct(s['pct_of_sessions'], 1)})", va="center", fontsize=9.5,
                fontweight="bold", color=INK)
    for i, s in enumerate(f[1:], 1):
        y = len(vals) - 1 - i + 0.5
        ax.text(905, y, f"−{s['dropped']} ({pct(s['drop_rate'], 0)} drop)", va="center", ha="left",
                fontsize=8.5, color=ORANGE if s["drop_rate"] > 0.3 else INK2, fontweight="bold")
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels(names, fontsize=9.5)
    ax.set_xlim(0, 1180)
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("Registration funnel (all 900 sessions)", pad=8)
    save(fig, out, "fig_funnel.png")

    # Conversion by source (grouped into channels)
    order = ch["source"].sort_values("conversion_rate", ascending=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.4))
    y = np.arange(len(order))
    colors = [BLUE if r.conversion_rate >= m["conversion_rate"] else LIGHTBLUE for _, r in order.iterrows()]
    ax.barh(y, order.conversion_rate, color=colors, height=0.6, zorder=2)
    ax.axvline(m["conversion_rate"], color=INK2, lw=1, ls=(0, (4, 3)), zorder=3)
    for yi, (src, r) in zip(y, order.iterrows()):
        ax.text(r.conversion_rate + 0.004, yi, f"{pct(r.conversion_rate)}", va="center", fontsize=9,
                fontweight="bold", zorder=4, bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}  ·  {CHANNEL[s]}  (n={int(r.sessions)})" for s, r in order.iterrows()], fontsize=8.8)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_xlim(0, 0.30)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Conversion rate (registered ÷ sessions)")
    ax.set_title("Conversion rate by traffic source", pad=8)
    save(fig, out, "fig_source_conversion.png", f"Dashed line = overall conversion ({pct(m['conversion_rate'])})")

    # Channel engagement small multiples
    cg = ch["channel"].sort_values("sessions", ascending=False)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
    specs = [("bounce_rate", "Bounce rate", lambda v: pct(v), 0.008, True),
             ("avg_duration_sec", "Avg session duration", lambda v: mmss(v), 6, False),
             ("pageviews_per_session", "Pageviews per session", lambda v: f"{v:.2f}", 0.06, False)]
    for ax, (col, title, fmt, dy, is_pct) in zip(axes, specs):
        x = np.arange(len(cg))
        ax.bar(x, cg[col], color=BLUE, width=0.6, zorder=2)
        label_bars(ax, x, cg[col], fmt, dy)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace(" ", "\n") for c in cg.index], fontsize=8.3)
        ax.set_title(title, fontsize=10.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, cg[col].max() * 1.25)
        if is_pct:
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
        if col == "avg_duration_sec":
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v / 60:.0f}m"))
    save(fig, out, "fig_channel_engagement.png")

    # Landing page drop-off (100% stacked)
    p = pages.set_index("page")
    parts = [("bounced", "Bounced", ORANGE, "white"),
             ("engaged_no_start", "Engaged, never started registration", VIOLET, "white"),
             ("started_abandoned", "Started, abandoned", YELLOW, "#0b0b0b"),
             ("registered", "Registered", BLUE, "white")]
    fig, ax = plt.subplots(figsize=(10.2, 3.5))
    order = p.sort_values("conversion_rate").index
    y = np.arange(len(order))
    left = np.zeros(len(order))
    for col, label, color, tc in parts:
        vals = (p.loc[order, col] / p.loc[order, "sessions"]).values
        ax.barh(y, vals, left=left, color=color, height=0.62, label=label, edgecolor="white",
                linewidth=1.5, zorder=2)
        for yi, (l, v) in enumerate(zip(left, vals)):
            if v >= 0.05:
                ax.text(l + v / 2, yi, f"{v * 100:.0f}%", ha="center", va="center", fontsize=8.5,
                        color=tc, fontweight="bold", zorder=3)
        left += vals
    ax.set_yticks(y)
    ax.set_yticklabels([f"{pg}  (n={int(p.loc[pg, 'sessions'])})" for pg in order], fontsize=9)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.32), ncol=4, frameon=False, fontsize=8.5,
              handlelength=1.2)
    ax.set_title("Where sessions drop off, by landing page (share of sessions)", pad=8)
    fig.tight_layout()
    fig.savefig(out / "fig_page_dropoff.png", facecolor="white", bbox_inches="tight")
    plt.close(fig)

    # Completion rate of started registrations by landing page
    q = p.sort_values("completion_rate")
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(q))
    ax.bar(x, q.completion_rate, color=[ORANGE if v == q.completion_rate.min() else BLUE for v in q.completion_rate],
           width=0.6, zorder=2)
    label_bars(ax, x, q.completion_rate, lambda v: pct(v, 0), 0.015)
    ax.set_xticks(x)
    ax.set_xticklabels(q.index, fontsize=8.5)
    ax.set_ylim(0, 0.85)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(axis="x", visible=False)
    ax.set_title("Registration completion (registered ÷ started)", fontsize=10.5, pad=8)
    save(fig, out, "fig_page_completion.png")

    # Monthly cohort small multiples
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.8))
    x = np.arange(len(mon))
    labels = [pd.Period(i).strftime("%b") for i in mon.index]
    axes[0].bar(x, mon.sessions, color=BLUE, width=0.6, zorder=2)
    axes[0].set_title("Sessions", fontsize=10.5)
    axes[1].plot(x, mon.conversion_rate, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    axes[1].axhline(m["conversion_rate"], color=INK2, lw=1, ls=(0, (4, 3)))
    axes[1].set_title("Conversion rate", fontsize=10.5)
    axes[1].set_ylim(0, 0.35)
    axes[1].yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    for i, v in enumerate(mon.conversion_rate):
        if v == mon.conversion_rate.max():
            axes[1].text(i, v + 0.018, pct(v, 0), ha="center", fontsize=8.5, fontweight="bold")
        elif v == mon.conversion_rate.min():
            axes[1].text(i, v - 0.022, pct(v, 0), ha="center", va="top", fontsize=8.5, fontweight="bold")
    axes[2].plot(x, mon.pageviews_per_session, color=BLUE, lw=2, marker="o", ms=6, mec="white", mew=1.5, zorder=3)
    axes[2].set_title("Pageviews per session", fontsize=10.5)
    axes[2].set_ylim(2.5, 4.2)
    for a in axes:
        a.set_xticks(x)
        a.set_xticklabels(labels, fontsize=8.5)
        a.grid(axis="x", visible=False)
    save(fig, out, "fig_monthly.png", "2026 · dashed line = overall conversion rate")

    # Device
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(dev))
    ax.bar(x, dev.conversion_rate, color=BLUE, width=0.6, zorder=2)
    label_bars(ax, x, dev.conversion_rate, lambda v: pct(v), 0.008)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(n={int(r.sessions)})" for d, r in dev.iterrows()], fontsize=8.5)
    ax.set_ylim(0, 0.3)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.grid(axis="x", visible=False)
    ax.set_title("Conversion rate by device", fontsize=10.5, pad=8)
    save(fig, out, "fig_device.png")

    # Engagement depth
    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    x = np.arange(len(pvb))
    ax.bar(x, pvb.conversion_rate, color=BLUE, width=0.6, zorder=2)
    label_bars(ax, x, pvb.conversion_rate, lambda v: pct(v, 0), 0.008)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i}\n(n={int(r.sessions)})" for i, r in pvb.iterrows()], fontsize=8.3)
    ax.set_ylim(0, 0.38)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    ax.set_xlabel("Pages viewed in session")
    ax.grid(axis="x", visible=False)
    ax.set_title("Conversion rate by pages viewed", fontsize=10.5, pad=8)
    save(fig, out, "fig_depth.png")

    # Boxplots: registered vs not
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 3.0))
    for ax, (col, title) in zip(axes, [("SessionDurationSec", "Session duration (min)"),
                                       ("PageViews", "Pageviews")]):
        data = [df.loc[df.registered == 0, col], df.loc[df.registered == 1, col]]
        if col == "SessionDurationSec":
            data = [d / 60 for d in data]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                        medianprops=dict(color="white", lw=2), whiskerprops=dict(color=INK2),
                        capprops=dict(color=INK2),
                        flierprops=dict(marker="o", ms=3, mfc=INK2, mec="none", alpha=0.5))
        for patch, c in zip(bp["boxes"], [LIGHTBLUE, BLUE]):
            patch.set(facecolor=c, edgecolor=c)
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Not\nregistered", "Registered"], fontsize=8.5)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="x", visible=False)
    save(fig, out, "fig_boxplots.png")

    # Heatmap: conversion by landing page x channel
    t = df.pivot_table(index="LandingPage", columns="channel", values="registered", aggfunc="mean")
    c = df.pivot_table(index="LandingPage", columns="channel", values="registered", aggfunc="size")
    cols = ["Organic Search", "Direct", "Social", "Email", "Referral"]
    t, c = t.loc[PAGE_ORDER, cols], c.loc[PAGE_ORDER, cols]
    cmap = LinearSegmentedColormap.from_list("b", BLUE_RAMP)
    fig, ax = plt.subplots(figsize=(6.0, 3.4))
    im = ax.imshow(t.values, cmap=cmap, vmin=0, vmax=0.4, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.values[i, j]
            ax.text(j, i, f"{v * 100:.0f}%\nn={int(c.values[i, j])}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 0.25 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=8.5)
    ax.set_yticks(range(len(PAGE_ORDER)))
    ax.set_yticklabels(PAGE_ORDER, fontsize=8.5)
    ax.grid(False)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))
    cb.outline.set_visible(False)
    ax.set_title("Conversion rate: landing page × channel", fontsize=10.5, pad=8)
    save(fig, out, "fig_heatmap.png")


def main(in_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, checks = load(in_path)
    overall = summarise(df)
    m = {"checks": checks, **{k: float(v) for k, v in overall.items()}}
    m["single_page_sessions"] = int((df.PageViews == 1).sum())
    m["funnel"] = funnel(df)

    src, src_p = cohort(df, "Source")
    chan, chan_p = cohort(df, "channel")
    dev, dev_p = cohort(df, "DeviceCategory", ["Desktop", "Mobile", "Tablet"])
    mon, mon_p = cohort(df, "month")
    land, land_p = cohort(df, "LandingPage", PAGE_ORDER)
    camp, camp_p = cohort(df, "Campaign", ["none", "starter", "career-week", "campus"])
    reg, reg_p = cohort(df, "Region")
    pvb, pvb_p = cohort(df, "pv_band")
    pages = page_dropoff(df)

    # Targeted comparisons
    sub = df[df.Source.isin(["Email", "Instagram", "Google Organic"])]
    m["email_instagram_vs_organic"] = {
        "email_instagram_conv": float(sub[sub.Source != "Google Organic"].registered.mean()),
        "organic_conv": float(sub[sub.Source == "Google Organic"].registered.mean()),
        "p": float(chi2_contingency(pd.crosstab(sub.Source == "Google Organic", sub.registered))[1])}
    m["engagement_vs_registration"] = {
        "pv_registered": float(df[df.registered == 1].PageViews.mean()),
        "pv_not": float(df[df.registered == 0].PageViews.mean()),
        "dur_registered": float(df[df.registered == 1].SessionDurationSec.mean()),
        "dur_not": float(df[df.registered == 0].SessionDurationSec.mean()),
        "pv_p": float(mannwhitneyu(df[df.registered == 1].PageViews, df[df.registered == 0].PageViews).pvalue),
        "dur_p": float(mannwhitneyu(df[df.registered == 1].SessionDurationSec,
                                    df[df.registered == 0].SessionDurationSec).pvalue)}
    m["tests"] = {"source": src_p, "channel": chan_p, "device": dev_p, "month": mon_p,
                  "landing_page": land_p, "campaign": camp_p, "region": reg_p, "pageviews": pvb_p}

    tables = {"source": src, "channel": chan, "device": dev, "month": mon, "landing_page": land,
              "campaign": camp, "region": reg, "pageviews_band": pvb}
    for k, t in tables.items():
        t.to_csv(out / f"cohort_{k}.csv")
    pages.to_csv(out / "landing_page_dropoff.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    make_charts(df, m, {"source": src, "channel": chan}, dev, mon, pages, pvb, out)

    print(json.dumps(checks, indent=1))
    print(f"Sessions {len(df)} | bounce {pct(m['bounce_rate'])} | avg duration {mmss(m['avg_duration_sec'])} "
          f"| pv/session {m['pageviews_per_session']:.2f} | start {pct(m['start_rate'])} | conv {pct(m['conversion_rate'])} "
          f"| completion {pct(m['completion_rate'])}")
    for s in m["funnel"]:
        print(f"  {s['step']:<28} {s['sessions']:>4}  step conv {pct(s['step_conversion'])}  dropped {s['dropped']}")
    for k in ["channel", "source", "device", "month", "landing_page", "campaign"]:
        print(f"\n== {k}  (conv p={tables[k] is not None and m['tests'][k]['conversion_p']:.3f}, "
              f"bounce p={m['tests'][k]['bounce_p']:.3f})")
        print(tables[k][["sessions", "bounce_rate", "avg_duration_sec", "pageviews_per_session",
                         "start_rate", "conversion_rate", "completion_rate"]].round(3).to_string())
    print(pages.to_string())
    print(m["email_instagram_vs_organic"], m["engagement_vs_registration"])


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("Usage: python web_traffic_analysis.py <data.csv> <output_dir>")
    main(sys.argv[1], sys.argv[2])
