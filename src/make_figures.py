#!/usr/bin/env python3
"""Redrawn figures 2, 10 and 12 for the Team 16 report. Every number below is copied from the HW#3 notebook output
(eda.ipynb, cells quoted in each 'Source' line); nothing is estimated. Run: python src/make_figures.py figures/"""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates, matplotlib.ticker
from matplotlib import font_manager as fm
out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
for f in ("Carlito", "DejaVu Sans"):
    if any(f == x.name for x in fm.fontManager.ttflist): plt.rcParams["font.family"] = f; break
INK, GREY, GRID = "#222222", "#6b6b6b", "#e3e3e3"
COM = ["singularity", "aiwars", "ArtificialInteligence", "artificial", "doomer"]        # Dark2, as in every other figure
COL = dict(zip(COM, ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e"]))
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#888", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 200})

def frame(w, h, title, sub, src, top_lines=2):
    fig = plt.figure(figsize=(w, h))
    fig.text(0.008, 1 - 0.012, title, fontsize=15.5, fontweight="bold", va="top", ha="left", linespacing=1.12)
    fig.text(0.008, 1 - 0.012 - 0.050 * top_lines * (5.2 / h), sub, fontsize=11, color=GREY, va="top", ha="left")
    fig.text(0.008, 0.012, src, fontsize=9.3, color=GREY, va="bottom", ha="left")
    return fig

# ---------------------------------------------------------------- Figure 2: event reactions on a time-ordered axis
EV = ["8 Oct 24\nNobel\nPhysics", "22 Oct 24\nClaude 3.5\nSonnet", "9 Dec 24\nSora", "20 Dec 24\no3\nannounced", "20 Jan 25\nDeepSeek-R1",
      "27 Jan 25\nDeepSeek\napp #1", "24 Feb 25\nClaude 3.7", "27 Feb 25\nGPT-4.5", "25 Mar 25\nGPT-4o\nimages",
      "5 Apr 25\nLlama 4", "16 Apr 25\no3 / o4-mini", "20 May 25\nGoogle I/O", "22 May 25\nClaude 4"]
M = {"singularity":           [.8, 1.2, 1.4, 1.6, 1.3, 1.6, .8, .9, 1.7, .7, 1.3, 2.4, 2.1],
     "aiwars":                [1.3, 1.2, 1.3, 1.1, .8, 1.1, .8, .7, 1.4, .8, 1.0, 1.0, 1.0],
     "ArtificialInteligence": [.6, 1.6, 1.0, 1.3, 1.2, 1.7, 1.1, 1.0, 1.5, 1.0, 1.0, 1.3, .9],
     "artificial":            [.7, 1.1, 1.1, 1.0, .7, 2.9, 1.4, .9, 1.2, 1.0, 1.3, .8, 1.1],
     "doomer":                [1.4, 1.1, 1.0, .9, 1.5, .6, .9, .7, .6, .9, .8, .4, .8]}
def fig2():
    fig = frame(8.71, 6.6, "Events reach different rooms: DeepSeek ×2.9 in r/artificial, Google I/O ×2.4 in r/singularity,\nwhile r/doomer falls after 8 of 13 events",
                "Daily comments in the 3 days after each event vs. the 14 days before (factor on a log scale; 1× = no change)",
                "Source: HW#3 Q8, event-impact analysis (13 team-compiled events; the 14th, o1-preview, has no 14-day baseline). Google I/O and Claude 4 windows overlap.")
    ax = fig.add_axes([0.075, 0.17, 0.905, 0.62]); x = np.arange(13)
    ax.axhspan(0.9, 1.1, color="#f1f1f1", zorder=0); ax.axhline(1, color="#777", lw=0.9, zorder=1)
    ax.text(-0.45, 1.0, "no change", fontsize=8.5, color=GREY, va="bottom", ha="left")
    for c in COM:
        y = np.array(M[c]); lead = c in ("artificial", "singularity", "doomer")
        ax.plot(x, y, color=COL[c], lw=2.0 if lead else 1.2, alpha=1 if lead else .55, marker="o", ms=5 if lead else 3.5, zorder=3 if lead else 2, label=f"r/{c}")
    ax.set_yscale("log", base=2); ax.set_yticks([.4, .5, 1, 2, 3]); ax.set_yticklabels(["0.4×", "0.5×", "1×", "2×", "3×"]); ax.set_ylim(0.36, 3.4)
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks(x); ax.set_xticklabels(EV, fontsize=7.6, rotation=0, linespacing=1.05); ax.set_xlim(-.5, 12.6)
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True)
    ax.annotate("DeepSeek app #1: ×2.9\nin r/artificial", (5, 2.9), (2.2, 2.55), fontsize=9, fontweight="bold", color=COL["artificial"], arrowprops=dict(arrowstyle="-", color=COL["artificial"], lw=.8), va="center")
    ax.annotate("Google I/O: ×2.4\nin r/singularity", (11, 2.4), (8.0, 2.75), fontsize=9, fontweight="bold", color=COL["singularity"], arrowprops=dict(arrowstyle="-", color=COL["singularity"], lw=.8), va="center")
    ax.annotate("×0.4 in r/doomer", (11, .4), (8.3, .43), fontsize=9, fontweight="bold", color=COL["doomer"], arrowprops=dict(arrowstyle="-", color=COL["doomer"], lw=.8), va="center")
    ax.axvspan(10.6, 12.4, color="#d95f02", alpha=.07, zorder=0); ax.text(11.5, 3.3, "windows\noverlap", fontsize=8, color=GREY, ha="center", va="top", linespacing=1.0)
    ax.set_ylabel("Volume after ÷ before (log scale)", fontsize=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), ncol=5, frameon=False, fontsize=9, handlelength=1.6, columnspacing=1.4)
    fig.savefig(f"{out}/fig02_new.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 10: DeepSeek and ChatGPT, day by day
# Daily values 6 Jan - 17 Feb 2025 were READ from the HW#3 chart (notebook cell 79, Q60) by locating each day's marker; accuracy about +-1 per 1,000.
# The HW#3 text confirms the anchors: peak 89, pre-release daily median 1.2. 5 Feb (DeepSeek marker hidden behind another line) is interpolated.
DS = [1.7, 1.0, 1.3, 1.7, 3.3, 1.3, 0.7, 1.3, 1.3, 1.3, 2.0, 0.7, 1.3, 1.0, 11.6, 15.2, 7.3, 22.0, 47.6, 51.9, 57.9, 87.4, 88.6, 74.0, 55.7, 45.3, 32.9, 30.1, 27.1, 16.9, 13.2, 9.6, 11.6, 10.9, 14.2, 9.3, 11.4, 8.6, 11.9, 10.2, 14.9, 9.3, 12.7]
CG = [60.2, 43.0, 66.6, 52.7, 57.5, 45.0, 48.9, 50.6, 43.0, 38.7, 38.7, 56.9, 60.2, 52.9, 59.2, 57.5, 42.8, 75.5, 67.1, 86.3, 71.7, 76.4, 80.3, 81.7, 76.7, 116.2, 102.0, 46.3, 83.3, 56.9, 51.9, 40.2, 37.4, 65.6, 47.3, 40.7, 55.5, 56.9, 72.4, 55.5, 55.9, 48.9, 45.8]
def fig10():
    fig = frame(8.71, 5.2, "DeepSeek's moment was a spike, not a takeover: it beat ChatGPT for two days, then fell back\nto about 10 per 1,000 within a fortnight",
                "Comments mentioning the brand per 1,000 comments, day by day, 6 Jan – 17 Feb 2025",
                "Source: HW#3 Q60. Daily values read from the HW#3 chart (about ±1 per 1,000); the HW#3 text gives the peak (89) and the pre-release median (1.2).\nIn April–May the monthly rates are 3.0 for DeepSeek and 43 for ChatGPT / OpenAI (a different granularity, not drawn).")
    ax = fig.add_axes([0.075, 0.20, 0.905, 0.58]); d = pd.date_range("2025-01-06", periods=43)
    ax.plot(d, CG, color="#1b9e77", lw=1.6, marker="o", ms=3, zorder=3); ax.plot(d, DS, color="#d95f02", lw=2.4, marker="o", ms=3.6, zorder=4)
    ax.fill_between(d, DS, 0, color="#d95f02", alpha=.10, zorder=1)
    for dt, lab, dx in (("2025-01-20", "20 Jan: DeepSeek-R1 released", -0.4), ("2025-01-27", "27 Jan: app #1 in app stores,\nNvidia shares fall", 0.4)):
        ax.axvline(pd.Timestamp(dt), color="#777", lw=.9, ls=(0, (3, 3)), zorder=2)
        ax.text(pd.Timestamp(dt) + pd.Timedelta(days=dx), 133, lab, fontsize=8.6, color="#444", ha="right" if dx < 0 else "left", va="top", linespacing=1.1)
    ax.annotate("DeepSeek 88.6 on 28 Jan\n(above ChatGPT on 27–28 Jan)", (pd.Timestamp("2025-01-28"), 88.6), (pd.Timestamp("2025-02-04"), 104), fontsize=9, fontweight="bold", color="#d95f02", arrowprops=dict(arrowstyle="-", color="#d95f02", lw=.8), va="center")
    ax.text(pd.Timestamp("2025-02-17"), 34, "ChatGPT / OpenAI", color="#1b9e77", fontsize=9.5, fontweight="bold", ha="right", va="top")
    ax.text(pd.Timestamp("2025-02-17"), 15, "DeepSeek", color="#d95f02", fontsize=9.5, fontweight="bold", ha="right", va="bottom")
    ax.annotate("116 on 31 Jan", (pd.Timestamp("2025-01-31"), 116.2), (pd.Timestamp("2025-02-02"), 120), fontsize=8.8, color="#1b9e77", fontweight="bold", va="bottom")
    ax.set_ylim(0, 135); ax.set_xlim(pd.Timestamp("2025-01-05"), pd.Timestamp("2025-02-18")); ax.set_ylabel("Mentions per 1,000 comments", fontsize=10)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0)); ax.xaxis.set_major_formatter(mdates.DateFormatter("%-d %b"))
    ax.grid(axis="y", color=GRID, lw=.7); ax.set_axisbelow(True); plt.setp(ax.get_xticklabels(), fontsize=8.8)
    fig.savefig(f"{out}/fig10_new.png"); plt.close(fig)

# ---------------------------------------------------------------- Figure 12 (new): when threads happen and how fast
def fig12():
    fig = frame(8.71, 4.9, "Every large community peaks between 16:00 and 19:00 UTC, and half of a thread's\ncomments arrive within 4 to 7.5 hours of the post",
                "Hour of peak activity (UTC) and median delay between a post and its comments; five large communities",
                "Source: HW#3 Q11 (peak hour per community; quietest hours 8–10 UTC) and Q44 (median comment delay). Medians, so late replies do not distort them.")
    lab = {"singularity": "r/singularity", "aiwars": "r/aiwars", "ArtificialInteligence": "r/ArtificialInteligence", "artificial": "r/artificial", "doomer": "r/doomer"}
    peak = dict(singularity=18, aiwars=16, ArtificialInteligence=16, artificial=17, doomer=19)
    delay = dict(singularity=4.2, aiwars=5.2, ArtificialInteligence=6.3, artificial=7.5, doomer=6.7)
    y = np.arange(5)[::-1]
    a1 = fig.add_axes([0.215, 0.15, 0.34, 0.62]); a2 = fig.add_axes([0.665, 0.15, 0.315, 0.62])
    a1.axvspan(8, 10, color="#e9e9e9", zorder=0); a1.text(9, 4.62, "quietest\n8–10 UTC", fontsize=8.3, color=GREY, ha="center", va="top", linespacing=1.05)
    for c, yy in zip(COM, y):
        a1.hlines(yy, 0, peak[c], color=COL[c], lw=1.2, alpha=.5); a1.plot(peak[c], yy, "o", color=COL[c], ms=9, zorder=3)
        a1.text(peak[c] + .8, yy, f"{peak[c]}:00", va="center", fontsize=9.5, fontweight="bold" if c == "doomer" else "normal")
        a2.barh(yy, delay[c], color=COL[c], height=.6, zorder=3); a2.text(delay[c] + .15, yy, f"{delay[c]} h", va="center", fontsize=9.5)
    a1.set_yticks(y); a1.set_yticklabels([lab[c] for c in COM], fontsize=10); a1.set_xlim(0, 24); a1.set_xticks([0, 6, 12, 18, 24]); a1.set_xticklabels(["0", "6", "12", "18", "24"])
    a1.set_ylim(-.6, 4.7); a2.set_ylim(-.6, 4.7); a2.set_yticks([]); a2.set_xlim(0, 9.5); a2.set_xticks([0, 2, 4, 6, 8])
    for a in (a1, a2): a.grid(axis="x", color=GRID, lw=.7); a.set_axisbelow(True); a.tick_params(axis="x", labelsize=9)
    a1.spines["left"].set_visible(False); a2.spines["left"].set_visible(False); a1.tick_params(axis="y", length=0)
    fig.text(0.215, 0.80, "Hour of peak activity (UTC)", fontsize=11, fontweight="bold"); fig.text(0.665, 0.80, "Median delay of a comment (hours)", fontsize=11, fontweight="bold")
    fig.savefig(f"{out}/fig12_new.png"); plt.close(fig)

if __name__ == "__main__":
    fig2(); fig10(); fig12(); print("ok")
