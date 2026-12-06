#!/usr/bin/env python3
"""Robustness and validation add-on for the HW#3 / final report (Team 16).

Usage (same CSVs and column names as eda.ipynb):
  python src/robustness.py run     --comments C.csv --subs S.csv --out out/      # items 1-3 + figures
  python src/robustness.py sample  --comments C.csv --out out/                   # makes files to hand-label
  python src/robustness.py score   --out out/                                    # scores the labelled files
  python src/robustness.py selftest                                              # synthetic data, checks the code runs

Nothing here is tuned to the results: every number is computed from the files you pass in.
"""
import argparse, os, sys, re, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as mdates
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
START, END = pd.Timestamp("2024-09-01"), pd.Timestamp("2025-06-01")
OUT_DIR = "."          # set by run()
EVENTS = {"2024-09-12": "o1-preview", "2024-10-08": "Nobel Physics", "2024-10-22": "Claude 3.5 Sonnet",
          "2024-12-09": "Sora", "2024-12-20": "o3 announced", "2025-01-20": "DeepSeek-R1",
          "2025-01-27": "DeepSeek app #1", "2025-02-24": "Claude 3.7", "2025-02-27": "GPT-4.5",
          "2025-03-25": "GPT-4o images", "2025-04-05": "Llama 4", "2025-04-16": "o3 / o4-mini",
          "2025-05-20": "Google I/O", "2025-05-22": "Claude 4"}
# keyword lexicons, copied from eda.ipynb (cell 64) so the validation scores the same rules the report used
LEX = {
 "f_threat": r"\b(?:extinction|existential|kill(?:s|ed|ing)?|weapons?|bioweapons?|nukes?|nuclear|terminators?|skynet|takeover|annihilat\w*)\b",
 "f_slop":   r"\b(?:slop|enshittif\w*|dead internet|spam\w*|bots?|fake|garbage|junk|low[- ]effort)\b",
 "f_relig":  r"\b(?:god|gods|goddess|souls?|pray\w*|worship\w*|faith|salvation|messiah|prophe\w*|heaven|divine|sacred|religio\w*|rapture|apocalyp\w*|bless\w*|church|cult)\b",
 "f_fatal":  r"\b(?:inevitabl\w*|unavoidabl\w*|fate|destiny|doomed|no way to stop|nothing (?:we|you|anyone) can do|too late|out of (?:our|my|anyone's) control|can't be stopped|cannot be stopped|can't stop (?:it|this|ai|them))\b",
 "f_accuse": r"(?:sounds? like (?:chat ?gpt|an? (?:ai|llm|bot))|written by (?:ai|chat ?gpt)|chat ?gpt wrote|you're a bot|are you a bot|this (?:is|was) (?:a )?bot)",
}
DEEPSEEK = r"\bdeepseek\b"
PAL = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#a6761d"]   # Dark2, as in the notebook

def style():
    from matplotlib import font_manager as fm
    for f in ("Carlito", "DejaVu Sans"):
        if any(f == x.name for x in fm.fontManager.ttflist):
            plt.rcParams["font.family"] = f; break
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                         "axes.titlesize": 12, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9,
                         "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 220, "savefig.bbox": "tight"})

# ------------------------------------------------------------------ loading
def load(path, wanted):
    kw = dict(low_memory=False, lineterminator="\n", on_bad_lines="skip", encoding="utf-8")
    have = pd.read_csv(path, nrows=0, **kw).columns
    return pd.read_csv(path, usecols=[c for c in wanted if c in have], **kw)

def prep(d):
    c = d["created_utc"]
    d["dt"] = pd.to_datetime(c, unit="s") if pd.api.types.is_numeric_dtype(c) else \
        pd.to_datetime(c, errors="coerce", utc=True).dt.tz_localize(None)
    d.drop(columns="created_utc", inplace=True)
    d = d[(d.dt >= START) & (d.dt < END)].reset_index(drop=True)
    d["date"] = d.dt.dt.floor("D"); d["month"] = d.dt.dt.to_period("M").dt.to_timestamp()
    return d

def read_all(cpath, spath):
    cm = prep(load(cpath, ["id", "author", "body", "created_utc", "subreddit", "score", "link_id"]).drop_duplicates("id"))
    sb = prep(load(spath, ["id", "author", "title", "created_utc", "subreddit"]).drop_duplicates("id"))
    cm["body"] = cm["body"].fillna(""); cm["author"] = cm["author"].fillna("[deleted]")
    sb["title"] = sb["title"].fillna(""); sb["author"] = sb["author"].fillna("[deleted]")
    return cm, sb

# ------------------------------------------------------------------ bots (same two rules as the report: Section 3.5)
def bot_candidates(sb, top=25, uniq=0.5, ent=4.2):
    s = sb[~sb.author.isin(["[deleted]"])]
    out = []
    for a in s.author.value_counts().head(top).index:
        g = s[s.author == a]
        p = g.dt.dt.hour.value_counts(normalize=True).values
        H = -(p * np.log2(p)).sum()
        if g.title.str.lower().nunique() / len(g) < uniq or H > ent: out.append(a)
    return out

# ------------------------------------------------------------------ statistics helpers
def ci(x, lo=2.5, hi=97.5): return float(np.percentile(x, lo)), float(np.percentile(x, hi))

def thread_bootstrap_downvote(cm, focus="aiwars", B=1000, seed=1):
    """Risk ratio of downvoted comments, focus vs the other large communities; resamples THREADS (link_id)."""
    rng = np.random.default_rng(seed)
    big = [s for s, n in cm.subreddit.value_counts().items() if n >= 20000 and s != focus]
    d = cm[cm.subreddit.isin(big + [focus])].copy(); d["neg"] = d.score < 0; d["f"] = d.subreddit == focus
    g = d.groupby("link_id").agg(nf=("f", "sum"), n=("f", "size"), negf=("neg", lambda s: s[d.loc[s.index, "f"]].sum()),
                                 nego=("neg", lambda s: s[~d.loc[s.index, "f"]].sum()))
    g["no"] = g.n - g.nf; arr = g[["nf", "negf", "no", "nego"]].values
    def rr(a):
        pf, po = a[:, 1].sum() / a[:, 0].sum(), a[:, 3].sum() / max(a[:, 2].sum(), 1); return pf / po, pf - po
    pt = rr(arr); bs = np.array([rr(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(B)])
    return dict(rr=pt[0], rr_ci=ci(bs[:, 0]), diff_pp=pt[1] * 100, diff_ci_pp=tuple(v * 100 for v in ci(bs[:, 1])), threads=len(arr))

def author_bootstrap_top1(cm, B=500, seed=2):
    rng = np.random.default_rng(seed)
    c = cm[cm.author != "[deleted]"].author.value_counts().values
    def top(v): v = np.sort(v)[::-1]; k = max(1, int(round(0.01 * len(v)))); return v[:k].sum() / v.sum()
    bs = [top(c[rng.integers(0, len(c), len(c))]) for _ in range(B)]
    return dict(top1_share=top(c), ci=ci(bs), authors=len(c))

def author_bootstrap_retention(cm, B=500, seed=3):
    """Share of first-time commenters (cohort month m) who comment again in m+1; resamples authors."""
    rng = np.random.default_rng(seed)
    a = cm[cm.author != "[deleted]"].groupby(["author", "month"]).size().reset_index()[["author", "month"]]
    first = a.groupby("author").month.min().rename("first"); a = a.join(first, on="author")
    months = sorted(a.month.unique()); nxt = dict(zip(months[:-1], months[1:]))
    cohort = a[a.month == a["first"]].copy(); cohort = cohort[cohort["first"].isin(nxt)]
    seen = set(zip(a.author, a.month))
    cohort["ret"] = [(r.author, nxt[r["first"]]) in seen for _, r in cohort.iterrows()]
    v = cohort.ret.values.astype(float)
    bs = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(B)]
    return dict(next_month=float(v.mean()), ci=ci(bs), newcomers=len(v))

def author_bootstrap_newcomer_pct(cm, B=300, seed=4, min_thread=10, window_days=30):
    """H: within-thread score percentile, newcomers (comment within `window_days` of the author's first comment) vs others.
    NOTE: the report's own newcomer definition is 'first seen in our window'; align `window_days` with notebook cell 50/62."""
    rng = np.random.default_rng(seed)
    d = cm[cm.author != "[deleted]"].copy()
    d = d[d.groupby("link_id").id.transform("size") >= min_thread]
    d["pct"] = d.groupby("link_id").score.rank(pct=True)
    d["first"] = d.groupby("author").dt.transform("min"); d["new"] = (d.dt - d["first"]).dt.days < window_days
    g = d.groupby("author").apply(lambda x: pd.Series({"n_new": x.new.sum(), "s_new": x.pct[x.new].sum(),
                                                       "n_old": (~x.new).sum(), "s_old": x.pct[~x.new].sum()}))
    arr = g.values
    def f(a): return a[:, 1].sum() / max(a[:, 0].sum(), 1) - a[:, 3].sum() / max(a[:, 2].sum(), 1)
    bs = [f(arr[rng.integers(0, len(arr), len(arr))]) for _ in range(B)]
    return dict(diff=float(f(arr)), ci=ci(bs), authors=len(arr))

# ------------------------------------------------------------------ random-date baseline for event cells
def daily_matrix(cm):
    idx = pd.date_range(START, END - pd.Timedelta(days=1))
    return cm.groupby(["date", "subreddit"]).size().unstack(fill_value=0).reindex(idx, fill_value=0)

def effect(daily, day, after=3, before=14):
    i = daily.index.get_loc(day)
    if i < before or i + after > len(daily): return None
    b = daily.iloc[i - before:i].mean(); a = daily.iloc[i:i + after].mean()
    return np.log2((a + 1) / (b + 1))

def event_baseline(daily, N=2000, seed=5):
    """Observed event effects vs the same statistic at random dates (same window rule, same community)."""
    rng = np.random.default_rng(seed); ev = [pd.Timestamp(k) for k in EVENTS]
    obs = pd.DataFrame({d.strftime("%Y-%m-%d"): effect(daily, d) for d in ev if effect(daily, d) is not None}).T
    ok = [d for d in daily.index if effect(daily, d) is not None]
    R = pd.DataFrame([effect(daily, ok[j]) for j in rng.integers(0, len(ok), 3000)])
    k = len(obs); rows = []
    for c in daily.columns:
        o = obs[c].abs().values; r = R[c].abs().values
        draws = np.array([r[rng.integers(0, len(r), k)].mean() for _ in range(N)])      # mean |effect| over k random dates
        rows.append(dict(community=c, events=k, mean_abs_event=o.mean(), mean_abs_random=r.mean(),
                         perm_p=float((draws >= o.mean()).mean()), events_beyond_random_95pct=int((o > np.percentile(r, 95)).sum())))
    # per-cell p-values (event x community) with Benjamini-Hochberg correction over all cells
    cells = []
    for c in daily.columns:
        r = R[c].abs().values
        for dt, v in obs[c].items(): cells.append(dict(community=c, event=dt, effect_log2=v, p=(1 + (r >= abs(v)).sum()) / (1 + len(r))))
    cells = pd.DataFrame(cells).sort_values("p").reset_index(drop=True); m = len(cells)
    q = (cells.p * m / (np.arange(m) + 1))[::-1].cummin()[::-1].clip(upper=1); cells["q_bh"] = q
    cells.to_csv(os.path.join(OUT_DIR, "event_cells_pvalues_bh.csv"), index=False)
    return pd.DataFrame(rows).set_index("community"), obs, R

# ------------------------------------------------------------------ headline numbers with and without bot candidates
def headlines(cm, sb):
    nd = cm[cm.author != "[deleted]"]; c = nd.author.value_counts().values; k = max(1, int(round(0.01 * len(c))))
    big = [s for s, n in cm.subreddit.value_counts().items() if n >= 20000]
    neg = (cm.assign(neg=cm.score < 0).groupby("subreddit").neg.mean() * 100)
    cps = (cm.groupby("subreddit").size() / sb.groupby("subreddit").size())
    out = {"comments": len(cm), "submissions": len(sb), "top1pct_share_%": np.sort(c)[::-1][:k].sum() / c.sum() * 100,
           "aiwars_comment_share_%": (cm.subreddit == "aiwars").mean() * 100}
    if "aiwars" in neg.index and len(big) > 1:
        oth = cm[cm.subreddit.isin([s for s in big if s != "aiwars"])]
        out["aiwars_downvoted_%"] = float(neg["aiwars"]); out["others_downvoted_%"] = float((oth.score < 0).mean() * 100)
        out["aiwars_comments_per_post"] = float(cps.get("aiwars", np.nan))
    return out

def rerun_without_bots(cm, sb):
    bots = bot_candidates(sb)
    a = headlines(cm, sb)
    b = headlines(cm[~cm.author.isin(bots)], sb[~sb.author.isin(bots)])
    return bots, pd.DataFrame({"all": a, "without_bot_candidates": b}).assign(change=lambda t: t.without_bot_candidates - t["all"])

# ------------------------------------------------------------------ r/aiwars growth
def aiwars_growth(cm, focus="aiwars"):
    d = cm[cm.author != "[deleted]"]
    m = d.groupby("month").apply(lambda g: (g.subreddit == focus).mean() * 100).rename("share_%")
    aw = d[d.subreddit == focus]; first_any = d.groupby("author").dt.min(); first_aw = aw.groupby("author").dt.min()
    rows = []
    for mth, g in aw.groupby("month"):
        au = set(g.author); new_aw = {a for a in au if first_aw[a].to_period("M").to_timestamp() == mth}
        from_other = {a for a in new_aw if first_any[a] < first_aw[a]}      # were active elsewhere BEFORE their first aiwars comment
        cnt = g.author.value_counts(); top = cnt.head(max(1, int(0.01 * len(cnt)))).sum() / cnt.sum() * 100
        rows.append(dict(month=mth.strftime("%Y-%m"), comments=len(g), authors=len(au), new_to_aiwars=len(new_aw),
                         new_but_active_elsewhere=len(from_other), top1pct_authors_share_of_comments=round(top, 1),
                         comments_by_new_authors_share_=round(g.author.isin(new_aw).mean() * 100, 1)))
    return m, pd.DataFrame(rows)

# ------------------------------------------------------------------ figures in one style
def fig_daily(cm, out):
    style(); daily = daily_matrix(cm); sm = daily.rolling(7, center=True, min_periods=3).mean()
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k, c in enumerate(sm.columns):
        if daily[c].sum() >= 20000: ax.plot(sm.index, sm[c].clip(lower=1), color=PAL[k % 7], lw=1.8, label=f"r/{c}")
    ax.set_yscale("log"); ax.set_ylabel("Comments per day (7-day mean, log scale)"); ax.set_xlabel("Date (UTC)")
    from matplotlib.ticker import FuncFormatter
    fmt = FuncFormatter(lambda v, _: f"{v:,.0f}"); ax.yaxis.set_major_formatter(fmt); ax.yaxis.set_minor_formatter(fmt)
    for d, n in EVENTS.items():
        d = pd.Timestamp(d); ax.axvline(d, color="#999", lw=0.6, ls=":")
        ax.annotate(n, (mdates.date2num(d), 1.0), xycoords=("data", "axes fraction"), rotation=90, va="bottom", ha="center", fontsize=7.5, color="#555")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); ax.legend(loc="lower right", ncol=2)
    ax.set_title("Daily comment volume in the large communities, with the 14 events", pad=62)
    fig.savefig(os.path.join(out, "fig_daily_volume.png")); plt.close(fig)

def fig_deepseek(cm, out):
    style(); t = cm.body.str.lower().str.contains(DEEPSEEK, regex=True)
    r = (t.groupby(cm.date).mean() * 1000).reindex(pd.date_range(START, END - pd.Timedelta(days=1)), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 4.2)); ax.plot(r.index, r.rolling(3, center=True, min_periods=1).mean().clip(lower=0.1), color=PAL[1], lw=1.8)
    ax.set_yscale("log"); ax.set_ylabel("DeepSeek mentions per 1,000 comments (3-day mean, log scale)"); ax.set_xlabel("Date (UTC)")
    for d in ("2025-01-20", "2025-01-27"): ax.axvline(pd.Timestamp(d), color="#999", lw=0.8, ls=":")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y")); ax.set_title("DeepSeek mentions around the January 2025 surge")
    fig.savefig(os.path.join(out, "fig_deepseek.png")); plt.close(fig)

# ------------------------------------------------------------------ hand-labelling: sample builder and scorer
def vader_scorer():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    s = SentimentIntensityAnalyzer(); return lambda t: s.polarity_scores(t[:1000])["compound"]

def vader_class(x, th=0.05): return "positive" if x >= th else "negative" if x <= -th else "neutral"

def make_samples(cm, out, scorer=None, n_vader=200, n_lex=100, seed=42):
    scorer = scorer or vader_scorer(); rng = np.random.default_rng(seed)
    v = cm[(~cm.body.isin(["[removed]", "[deleted]", ""])) & (cm.author != "[deleted]")]
    v = v.sample(min(len(v), 20000), random_state=seed)                      # pool; sample is stratified by the VADER class
    v["pred"] = [vader_class(scorer(t)) for t in v.body]
    per = n_vader // 3; parts = [g.sample(min(len(g), per + (n_vader - 3 * per if k == 0 else 0)), random_state=seed)
                                 for k, (_, g) in enumerate(v.groupby("pred"))]
    s = pd.concat(parts).sample(frac=1, random_state=seed)
    s[["id", "subreddit", "body"]].assign(label="").to_csv(os.path.join(out, "label_vader_for_annotator.csv"), index=False)
    s[["id", "pred"]].to_csv(os.path.join(out, "label_vader_key_DO_NOT_OPEN.csv"), index=False)
    low = v.body.str.lower(); shares = {}
    for name, pat in LEX.items():
        f = low.str.contains(pat, regex=True)
        shares[name] = float(f.mean()); pos, neg = v[f], v[~f]
        samp = pd.concat([pos.sample(min(len(pos), n_lex), random_state=seed).assign(flag=1),
                          neg.sample(min(len(neg), n_lex), random_state=seed).assign(flag=0)]).sample(frac=1, random_state=seed)
        samp[["id", "subreddit", "body"]].assign(label="", label_annotator2="").to_csv(os.path.join(out, f"label_{name}_for_annotator.csv"), index=False)
        samp[["id", "flag"]].to_csv(os.path.join(out, f"label_{name}_key_DO_NOT_OPEN.csv"), index=False)
    json.dump(shares, open(os.path.join(out, "lexicon_flag_shares.json"), "w"))   # needed to re-weight precision/recall

def macro_f1(y, p, classes):
    f = []
    for c in classes:
        tp = sum((a == c and b == c) for a, b in zip(y, p)); fp = sum((a != c and b == c) for a, b in zip(y, p)); fn = sum((a == c and b != c) for a, b in zip(y, p))
        f.append(0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f)), dict(zip(classes, f))

def cohen_kappa(a, b):
    a, b = np.array(a), np.array(b); po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b))
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0

def score_labels(out, min_n=50):
    # the annotator file carries the text; the key file carries the flag
    res = {}; cls = ["negative", "neutral", "positive"]
    f, k = os.path.join(out, "label_vader_for_annotator.csv"), os.path.join(out, "label_vader_key_DO_NOT_OPEN.csv")
    if os.path.exists(f):
        d = pd.read_csv(f).merge(pd.read_csv(k), on="id"); d = d[d.label.isin(cls)]
        if len(d) >= min_n:
            acc = (d.label == d.pred).mean(); m, per = macro_f1(d.label, d.pred, cls); n = len(d)
            cmx = pd.crosstab(d.label, d.pred).reindex(index=cls, columns=cls, fill_value=0)
            lo, hi = ci(np.random.default_rng(0).binomial(n, acc, 5000) / n)
            res["vader"] = dict(n=n, accuracy=float(acc), accuracy_ci=(lo, hi), macro_f1=m, per_class_f1=per)
            cmx.to_csv(os.path.join(out, "vader_confusion.csv")); style()
            fig, ax = plt.subplots(figsize=(4.6, 4)); ax.imshow(cmx.values, cmap="Blues")
            for i in range(3):
                for j in range(3): ax.text(j, i, cmx.values[i, j], ha="center", va="center")
            ax.set_xticks(range(3)); ax.set_xticklabels(cls); ax.set_yticks(range(3)); ax.set_yticklabels(cls)
            ax.set_xlabel("VADER (threshold ±0.05)"); ax.set_ylabel("Hand label"); ax.set_title(f"VADER vs hand labels (n = {n})")
            fig.savefig(os.path.join(out, "fig_vader_confusion.png")); plt.close(fig)
        else: res["vader"] = f"only {len(d)} valid labels (need >= 200 for the protocol)"
    shares = json.load(open(os.path.join(out, "lexicon_flag_shares.json"))) if os.path.exists(os.path.join(out, "lexicon_flag_shares.json")) else {}
    for name in LEX:
        f, k = os.path.join(out, f"label_{name}_for_annotator.csv"), os.path.join(out, f"label_{name}_key_DO_NOT_OPEN.csv")
        if not os.path.exists(f): continue
        d = pd.read_csv(f).merge(pd.read_csv(k), on="id"); d = d[d.label.isin(["yes", "no"])]
        if len(d) < min_n: res[name] = f"only {len(d)} labels"; continue
        pos, neg = d[d.flag == 1], d[d.flag == 0]; prec = (pos.label == "yes").mean(); fnr = (neg.label == "yes").mean()
        s = shares.get(name)
        # re-weight to true proportions: P(flag)=s. recall = s*prec / (s*prec + (1-s)*fnr)
        rec = s * prec / (s * prec + (1 - s) * fnr) if s and (s * prec + (1 - s) * fnr) > 0 else np.nan
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else np.nan
        d[(d.flag == 1) & (d.label == "no")].head(10)[["id", "body"]].to_csv(os.path.join(out, f"{name}_ten_false_positives.csv"), index=False)
        d[(d.flag == 0) & (d.label == "yes")].head(10)[["id", "body"]].to_csv(os.path.join(out, f"{name}_ten_false_negatives.csv"), index=False)
        r = dict(n=len(d), precision=float(prec), recall_reweighted=float(rec), f1=float(f1), passes_F1_0_7=bool(f1 >= 0.7))
        if "label_annotator2" in d and d.label_annotator2.isin(["yes", "no"]).all(): r["cohen_kappa"] = cohen_kappa(d.label, d.label_annotator2)
        res[name] = r
    json.dump(res, open(os.path.join(out, "validation_summary.json"), "w"), indent=2, default=str); return res

# ------------------------------------------------------------------ drivers
def run(cpath, spath, out):
    global OUT_DIR; OUT_DIR = out
    os.makedirs(out, exist_ok=True); cm, sb = read_all(cpath, spath); style(); R = {}
    fig_daily(cm, out); fig_deepseek(cm, out)
    R["A_thread_bootstrap_downvote"] = thread_bootstrap_downvote(cm)
    R["E_author_bootstrap_top1pct"] = author_bootstrap_top1(cm)
    R["F_author_bootstrap_retention"] = author_bootstrap_retention(cm)
    R["H_author_bootstrap_newcomer_pct"] = author_bootstrap_newcomer_pct(cm)
    tab, obs, rand = event_baseline(daily_matrix(cm)); tab.to_csv(os.path.join(out, "event_random_date_baseline.csv")); obs.to_csv(os.path.join(out, "event_effects_observed.csv"))
    bots, cmpr = rerun_without_bots(cm, sb); cmpr.to_csv(os.path.join(out, "headlines_without_bots.csv")); R["bot_candidates_n"] = len(bots)
    share, grow = aiwars_growth(cm); grow.to_csv(os.path.join(out, "aiwars_growth_decomposition.csv")); share.to_csv(os.path.join(out, "aiwars_share_by_month.csv"))
    json.dump(R, open(os.path.join(out, "robustness_summary.json"), "w"), indent=2, default=str)
    print(json.dumps(R, indent=2, default=str)); print(tab.round(3)); print(cmpr.round(2)); print(grow)

def synth(n_c=60000, n_s=4000, seed=0):
    rng = np.random.default_rng(seed); subs = ["singularity", "aiwars", "ArtificialInteligence", "artificial", "doomer"]
    t0 = pd.Timestamp("2024-09-01").value // 10**9; span = 272 * 86400
    ts = t0 + rng.integers(0, span, n_c); au = rng.zipf(1.6, n_c) % 3000
    words = ["ai", "god", "fake", "bot", "inevitable", "great", "terrible", "deepseek", "ok", "lol", "extinction", "slop"]
    body = [" ".join(rng.choice(words, rng.integers(3, 12))) for _ in range(n_c)]
    cm = pd.DataFrame({"id": [f"c{i}" for i in range(n_c)], "author": [f"u{a}" for a in au], "body": body, "created_utc": ts,
                       "subreddit": rng.choice(subs, n_c, p=[.4, .25, .2, .1, .05]), "score": rng.integers(-5, 30, n_c),
                       "link_id": [f"t3_{x}" for x in rng.integers(0, 600, n_c)]})
    sb = pd.DataFrame({"id": [f"s{i}" for i in range(n_s)], "author": [f"u{a}" for a in rng.zipf(1.8, n_s) % 400], "title": [f"post {i % 900}" for i in range(n_s)],
                       "created_utc": t0 + rng.integers(0, span, n_s), "subreddit": rng.choice(subs, n_s)})
    return cm, sb

def selftest():
    import tempfile
    out = tempfile.mkdtemp(); cm, sb = synth(); cp, sp = os.path.join(out, "c.csv"), os.path.join(out, "s.csv")
    cm.to_csv(cp, index=False); sb.to_csv(sp, index=False)
    run(cp, sp, out)
    c2, _ = read_all(cp, sp)
    stub = lambda t: (-0.5 if "terrible" in t else 0.5 if "great" in t else 0.0)       # vader is not installed offline: stub scorer
    make_samples(c2, out, scorer=stub, n_vader=30, n_lex=10)
    rng = np.random.default_rng(1); f = os.path.join(out, "label_vader_for_annotator.csv"); d = pd.read_csv(f)
    d["label"] = [vader_class(stub(t)) if rng.random() < .8 else "neutral" for t in d.body]; d.to_csv(f, index=False)
    for name in LEX:                                                                    # fake annotators, only to exercise the scorer
        f = os.path.join(out, f"label_{name}_for_annotator.csv"); d = pd.read_csv(f)
        d["label"] = rng.choice(["yes", "no"], len(d)); d["label_annotator2"] = d.label; d.to_csv(f, index=False)
    print(json.dumps(score_labels(out, min_n=10), indent=1, default=str)); print("files:", sorted(os.listdir(out)))
    assert os.path.exists(os.path.join(out, "fig_daily_volume.png")) and os.path.exists(os.path.join(out, "validation_summary.json"))
    print("SELFTEST OK (labels here are random: only the code path is tested, not the numbers)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "sample", "score", "selftest"])
    ap.add_argument("--comments"); ap.add_argument("--subs"); ap.add_argument("--out", default="out"); a = ap.parse_args()
    if a.cmd == "selftest": selftest()
    elif a.cmd == "run": run(a.comments, a.subs, a.out)
    elif a.cmd == "sample":
        os.makedirs(a.out, exist_ok=True); cm = prep(load(a.comments, ["id", "author", "body", "created_utc", "subreddit"]).drop_duplicates("id"))
        cm["body"] = cm.body.fillna(""); cm["author"] = cm.author.fillna("[deleted]"); make_samples(cm, a.out)
    else: print(json.dumps(score_labels(a.out), indent=2, default=str))
