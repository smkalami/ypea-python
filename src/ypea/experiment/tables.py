"""Comparison tables and their export to CSV, LaTeX, Markdown, HTML and pandas.

Marks of the rank sum test: "+" (better than the control), "=" (no significant
difference) and a minus sign (worse). The minus sign is U+2212 in CSV, Markdown and
HTML, and ``$-$`` in LaTeX.
"""

from __future__ import annotations

import csv
import html
import io
from pathlib import Path

import numpy as np

from . import stats as st

STATS = {"mean": np.mean, "std": lambda v: np.std(v, ddof=1) if len(v) > 1 else 0.0,
         "best": None, "worst": None, "median": np.median}
LABELS = {"mean": "Mean", "std": "Std", "best": "Best", "worst": "Worst", "median": "Median"}
MINUS = "−"


def describe(v, smaller_is_better=True) -> dict:
    """Statistics of the runs with a finite value (the feasible runs), and their count."""
    v = np.asarray(v, dtype=float)
    ok = v[np.isfinite(v)]
    if len(ok) == 0:
        return {**dict.fromkeys(STATS, np.nan), "feasible": 0, "runs": len(v)}
    lo, hi = float(np.min(ok)), float(np.max(ok))
    return {"mean": float(np.mean(ok)), "std": float(STATS["std"](ok)),
            "best": lo if smaller_is_better else hi, "worst": hi if smaller_is_better else lo,
            "median": float(np.median(ok)), "feasible": len(ok), "runs": len(v)}


class Table:
    """A table of results. ``header`` is a list of column names, ``rows`` a list of rows of
    cells (dicts with ``text``, ``bold`` and ``mark``), ``groups`` the row indices where a
    new group starts (drawn as rules), ``notes`` lines printed under the table, and
    ``data`` the numbers behind it."""

    def __init__(self, header, rows, groups=(), notes=(), data=None):
        self.header, self.rows, self.groups = list(header), rows, set(groups)
        self.notes, self.data = list(notes), data or {}

    def _cells(self, bold, marks, esc=lambda s: s):
        out = []
        for row in self.rows:
            line = []
            for c in row:
                t = esc(c["text"])
                if c.get("bold") and bold:
                    t = bold.format(t)
                if c.get("mark"):
                    t = f"{t} {marks[c['mark']]}"
                line.append(t)
            out.append(line)
        return out

    def to_csv(self, path=None) -> str:
        """The table as CSV text, also written to ``path`` when given."""
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(self.header)
        w.writerows(self._cells(None, {"+": "+", "=": "=", "-": MINUS}))
        return _save(buf.getvalue(), path)

    def to_markdown(self, path=None) -> str:
        """The table as Markdown text with its notes, also written to ``path`` when given."""
        def esc(s):
            return s.replace("|", "\\|")
        lines = ["| " + " | ".join(map(esc, self.header)) + " |",
                 "|" + "|".join([":---"] * 2 + ["---:"] * (len(self.header) - 2)) + "|"]
        lines += ["| " + " | ".join(r) + " |" for r in self._cells("**{}**", {"+": "+", "=": "=", "-": MINUS}, esc)]
        lines += ["", *self.notes] if self.notes else []
        return _save("\n".join(lines) + "\n", path)

    def to_latex(self, path=None, caption=None, label=None) -> str:
        """A booktabs table (needs ``\\usepackage{booktabs}``)."""
        cols = "ll" + "r" * (len(self.header) - 2)
        lines = ["\\begin{table}[htbp]", "\\centering"]
        if caption:
            lines.append(f"\\caption{{{_tex(caption)}}}")
        if label:
            lines.append(f"\\label{{{label}}}")
        lines += [f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
                  " & ".join(f"\\textbf{{{_tex(h)}}}" for h in self.header) + " \\\\", "\\midrule"]
        for i, r in enumerate(self._cells("\\textbf{{{}}}", {"+": "$+$", "=": "$=$", "-": "$-$"}, _tex)):
            if i in self.groups and i:
                lines.append("\\midrule")
            lines.append(" & ".join(r) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
        lines += [f"\\par\\smallskip\\footnotesize {_tex(n)}" for n in self.notes]
        lines.append("\\end{table}")
        return _save("\n".join(lines) + "\n", path)

    def to_html(self, path=None) -> str:
        """The table as an HTML fragment with its notes, also written to ``path`` when given."""
        e = html.escape
        lines = ["<table>", "<thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in self.header) + "</tr></thead>",
                 "<tbody>"]
        for i, r in enumerate(self._cells("<b>{}</b>", {"+": "+", "=": "=", "-": MINUS}, e)):
            cls = ' class="group"' if i in self.groups and i else ""
            lines.append(f"<tr{cls}>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>")
        lines.append("</tbody></table>")
        lines += [f"<p class=\"note\">{e(n)}</p>" for n in self.notes]
        return _save("\n".join(lines) + "\n", path)

    def to_dataframe(self):
        """A pandas DataFrame of the cell texts (needs pandas)."""
        import pandas as pd

        return pd.DataFrame(self._cells(None, {"+": "+", "=": "=", "-": MINUS}), columns=self.header)

    def __str__(self):
        return self.to_markdown()


def _tex(s):
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("$", "\\$"), ("#", "\\#"),
                 ("_", "\\_"), ("{", "\\{"), ("}", "\\}"), ("~", "\\textasciitilde{}"), ("^", "\\^{}"),
                 (MINUS, "$-$")):
        s = s.replace(a, b)
    return s


def _save(text, path):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(text, encoding="utf-8")
    return text


def pairwise_table(samples, labels, smaller_is_better=True, alpha=0.05, title=""):
    """All pairs of algorithms on one problem. samples[label] is the array of run values."""
    if st.scipy_stats() is None:
        raise ImportError(st.STATS_HINT)
    labels = [a for a in labels if len(samples[a])]
    if len(labels) < 2:
        raise ValueError("a pairwise comparison needs two or more algorithms with runs")
    kw = st.kruskal([samples[a] for a in labels])
    pairs = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            value, effect = st.a12(samples[a], samples[b], smaller_is_better)
            pairs.append({"a": a, "b": b, "p": st.rank_sum(samples[a], samples[b], alpha, smaller_is_better)[1],
                          "a12": value, "effect": effect})
    rows = []
    for pair, adjusted in zip(pairs, st.holm([pair["p"] for pair in pairs]), strict=True):
        pair["holm"] = adjusted
        pair["better"] = None if not adjusted < alpha else pair["a"] if pair["a12"] > 0.5 else pair["b"]
        rows.append([{"text": pair["a"]}, {"text": pair["b"]}, {"text": f"{pair['p']:.3g}"},
                     {"text": f"{adjusted:.3g}"}, {"text": f"{pair['a12']:.2f}"}, {"text": pair["effect"]},
                     {"text": pair["better"] or "no difference"}])
    notes = [f"{title + ': ' if title else ''}Kruskal-Wallis test over {len(labels)} algorithms: "
             f"H = {kw['h']:.4g}, p = {kw['p']:.3g}.",
             f"Wilcoxon rank sum test of each pair, with Holm adjusted p values over the {len(pairs)} pairs. "
             f"Better: the algorithm that is significantly better at alpha = {alpha}.",
             "A12: the chance that a run of A beats a run of B (Vargha and Delaney 2000), 0.5 means no "
             "difference."]
    data = {"kruskal": kw, "pairs": pairs, "labels": labels}
    return Table(["A", "B", "p", "Holm p", "A12", "Effect", "Better"], rows, notes=notes, data=data)


def expected_running_time(hits, spent) -> float:
    """ERT: the evaluations of all runs (up to the target for a run that reached it, the
    whole run otherwise) divided by the number of runs that reached it. Infinite when
    none did. ``hits`` holds the evaluations to the target (infinite when never)."""
    hits, spent = np.asarray(hits, dtype=float), np.asarray(spent, dtype=float)
    ok = np.isfinite(hits)
    return float((hits[ok].sum() + spent[~ok].sum()) / ok.sum()) if ok.any() else np.inf


def fixed_target_table(hits, spent, labels, problems, targets, metric="error", fmt=".4g"):
    """hits[problem][label] holds the evaluations each run needed to reach the target
    (infinite when never), spent[problem][label] the evaluations each run used."""
    rows, groups, data = [], [], {}
    for p in problems:
        groups.append(len(rows))
        ert = {a: expected_running_time(hits[p][a], spent[p][a]) if len(hits[p][a]) else np.inf for a in labels}
        ok = {a: int(np.isfinite(hits[p][a]).sum()) for a in labels}
        best = min(ert.values())
        rows.append([{"text": p}, {"text": "Success"}]
                    + [{"text": f"{ok[a]} of {len(hits[p][a])}"} for a in labels])
        rows.append([{"text": ""}, {"text": "ERT"}]
                    + [{"text": format(ert[a], fmt) if np.isfinite(ert[a]) else "n/a",
                        "bold": bool(np.isfinite(best) and ert[a] == best)} for a in labels])
        data[p] = {"target": targets[p], "success": ok, "ert": ert, "evals": {a: hits[p][a] for a in labels}}
    same = len(set(targets.values())) == 1
    notes = [f"Success: the runs that reached the target {metric}"
             + (f" of {next(iter(targets.values())):g}" if same else " of each problem") + ".",
             "ERT: the expected running time, the evaluations of all runs divided by the number of runs that "
             "reached the target (Auger and Hansen 2005). Lower is better, and n/a means that no run "
             "reached it."]
    return Table(["Problem", "Statistic", *labels], rows, groups, notes, data)


def comparison_table(samples, labels, problems, smaller, stat="mean", stats=tuple(STATS), test="wilcoxon",
                     baseline=None, alpha=0.05, fmt=".3e", metric="error"):
    """Build the comparison table.

    samples[problem][label] is the array of run values. smaller[problem] is True when
    smaller values are better. The control of the tests is ``baseline``, or the best
    Friedman ranked algorithm when ``baseline`` is None.
    """
    if stat not in STATS or not set(stats) <= set(STATS):
        raise ValueError(f"stat must be one of {list(STATS)}")
    if test not in ("wilcoxon", None):
        raise ValueError("test must be 'wilcoxon' or None")
    if baseline is not None and baseline not in labels:
        raise ValueError(f"baseline {baseline!r} is not one of {labels}")
    desc = {p: {a: describe(samples[p][a], smaller[p]) for a in labels} for p in problems}
    # Friedman ranks over problems, from the chosen statistic; maximization becomes minimization
    # an algorithm with a run that found no feasible solution ranks last on that problem
    keys = [[desc[p][a][stat] * (1 if smaller[p] else -1) if desc[p][a]["feasible"] == desc[p][a]["runs"]
             else np.inf for a in labels] for p in problems]
    fr = st.friedman(keys)
    best_ranked = labels[int(np.argmin(fr["ranks"]))]
    control = baseline or best_ranked
    ci = labels.index(control)
    have_scipy = st.scipy_stats() is not None
    marks = {}
    if test and have_scipy:
        for p in problems:
            for a in labels:
                if a != control and len(samples[p][a]) and len(samples[p][control]):
                    marks[p, a] = st.rank_sum(samples[p][a], samples[p][control], alpha, smaller[p])[0]

    def num(x):
        return "n/a" if x is None or not np.isfinite(x) else format(x, fmt)

    rows, groups = [], []
    for p in problems:
        groups.append(len(rows))
        for s in stats:
            vals = np.array([desc[p][a][s] for a in labels])
            key = vals if smaller[p] else -vals
            win = np.nanmin(key) if s != "std" and np.isfinite(key).any() else None
            row = [{"text": p if s == stats[0] else ""}, {"text": LABELS[s]}]
            for a, v, kv in zip(labels, vals, key, strict=True):
                row.append({"text": num(v), "bold": win is not None and kv == win,
                            "mark": marks.get((p, a)) if s == stat else None})
            rows.append(row)
        if any(desc[p][a]["feasible"] < desc[p][a]["runs"] for a in labels):
            rows.append([{"text": ""}, {"text": "Feasible"}]
                        + [{"text": f"{desc[p][a]['feasible']} of {desc[p][a]['runs']}"} for a in labels])
    notes = []
    groups.append(len(rows))
    if marks:
        wtl = {a: [sum(marks.get((p, a)) == m for p in problems) for m in "+=-"] for a in labels if a != control}
        rows.append([{"text": f"+/=/{MINUS}"}, {"text": f"vs {control}"}]
                    + [{"text": "/".join(map(str, wtl[a])) if a in wtl else "control"} for a in labels])
        notes.append(f"Wilcoxon rank sum test against {control} at alpha = {alpha}: + better, = no "
                     f"significant difference, {MINUS} worse.")
    elif test and not have_scipy:
        notes.append(f"No rank sum test: {st.STATS_HINT}.")
    ph = st.posthoc(fr["ranks"], fr["n"], ci) if len(labels) > 1 else None
    rows.append([{"text": "Friedman"}, {"text": "Avg. rank"}]
                + [{"text": f"{r:.2f}", "bold": r == fr["ranks"].min()} for r in fr["ranks"]])
    if ph and fr["n"] > 1:
        rows.append([{"text": ""}, {"text": "Holm APV"}]
                    + [{"text": "control" if i == ci else f"{ph['holm'][i]:.3g}"} for i in range(len(labels))])
    if fr["p"] is not None:
        idd = (f" Iman and Davenport: F = {fr['f']:.4g}, p = {fr['p_f']:.3g}." if np.isfinite(fr["f"]) else "")
        notes.append(f"Friedman test on the {stat} {metric} over {fr['n']} problems: chi2 = {fr['chi2']:.4g}, "
                     f"p = {fr['p']:.3g}.{idd} Post hoc z test against {control} with Holm adjusted p values "
                     f"(Derrac et al. 2011).")
        if fr["n"] < 10:  # the chi-square approximation needs enough problems
            notes.append(f"With {fr['n']} problems, the p values of the Friedman test are rough: use about 10 "
                         "problems or more for a ranking.")
    data = {"describe": desc, "marks": marks, "friedman": fr, "posthoc": ph, "control": control,
            "labels": list(labels), "problems": list(problems)}
    return Table(["Problem", "Statistic", *labels], rows, groups, notes, data)
