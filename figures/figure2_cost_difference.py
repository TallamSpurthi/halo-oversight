"""Build Figure 2: cost difference from the static risk threshold, 50 fresh seeds.

Reads results/, writes a pgfplots .tex next to this
script, compiles it with pdflatex and rasterizes it at 600 dpi for Word.
Standard library only. Usage: python3 figure2_cost_difference.py
"""
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
NAME = "Figure2_HALO_cost_difference"
LEVELS = [("seven levels", "All seven levels"), ("levels 1 to 5", "Levels 1 to 5"),
          ("levels 1, 5, 6, 7", "Levels 1, 5, 6, 7"), ("levels 1 and 5", "Levels 1 and 5")]
CONDITIONS = ["baseline", "stress"]


def load():
    """Return {condition: [row, ...]} in plotting order; a row is a dict or a header string."""
    abl = {}
    for r in csv.DictReader(open(RESULTS / "ablation" / "comparisons.csv")):
        if r["seed_set"] == "fresh50" and r["comparison"].endswith(" minus static gates"):
            abl[(r["condition"], r["policy"], r["comparison"][: -len(" minus static gates")])] = r
    rob = {}
    for r in csv.DictReader(open(RESULTS / "robustness" / "comparisons.csv")):
        if r["credit"] == "enforced" and r["learner"].startswith("Q-learner, seed"):
            seed = r["learner"].split("seed ")[1][0]
            rob[(r["condition"], seed)] = r
    out = {}
    for c in CONDITIONS:
        rows = ["LinUCB bandit"]
        rows += [dict(abl[(c, "Bandit", k)], label=lab, kind="mean") for k, lab in LEVELS]
        rows += ["Q-learner, five-seed mean"]
        rows += [dict(abl[(c, "Q-learner", k)], label=lab, kind="mean") for k, lab in LEVELS]
        rows += ["Q-learner, all seven levels, by seed"]
        rows += [dict(rob[(c, s)], label=f"Seed {s}" + (" (protocol)" if s == "0" else ""), kind="seed")
                 for s in "01234"]
        out[c] = rows
    return out


def tex(data):
    rows = data["baseline"]
    n = len(rows)
    ys = {i: n - i for i in range(n)}  # top row has the largest y
    ticks = ",".join(str(ys[i]) for i in range(n))
    labels = ",".join(
        "{\\textbf{%s}}" % r if isinstance(r, str) else "{%s}" % r["label"] for r in rows)
    seps = [ys[i] + 0.5 for i, r in enumerate(rows) if isinstance(r, str) and i > 0]

    def panel(c, title, first):
        parts = []
        opts = [f"title={{{title}}}", f"ytick={{{ticks}}}",
                f"yticklabels={{{labels}}}" if first else "yticklabels={}"]
        parts.append("\\nextgroupplot[%s]" % ",".join(opts))
        for y in seps:
            parts.append(f"\\draw[sep] (axis cs:-15,{y}) -- (axis cs:40,{y});")
        parts.append("\\draw[ref] (axis cs:0,0.4) -- (axis cs:0,%s);" % (n + 0.6))
        parts.append(f"\\node[reflab] at (axis cs:0,{n + 0.6}) {{threshold}};")
        for kind, style in (("mean", "mean"), ("seed", "seed")):
            pts = []
            for i, r in enumerate(data[c]):
                if isinstance(r, str) or r["kind"] != kind:
                    continue
                d, lo, hi = float(r["diff"]), float(r["ci_low"]), float(r["ci_high"])
                pts.append(f"({d:.3f},{ys[i]}) += ({hi - d:.3f},0) -= ({d - lo:.3f},0)")
            parts.append("\\addplot[%s] coordinates {%s};" % (style, " ".join(pts)))
        for i, r in enumerate(data[c]):
            if not isinstance(r, str):
                parts.append(f"\\node[wins] at (axis cs:40,{ys[i]}) {{{int(float(r['wins']))}/{r['n']}}};")
        parts.append(f"\\node[winhead] at (axis cs:40,{n + 0.6}) {{Cheaper on}};")
        return "\n".join(parts)

    body = "\n".join([
        panel("baseline", "(a) Baseline", True),
        panel("stress", "(b) Capacity stress", False),
    ])
    return rf"""\documentclass[border=3pt]{{standalone}}
\usepackage{{newtxtext,newtxmath}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\usepgfplotslibrary{{groupplots}}
\usetikzlibrary{{calc}}
\definecolor{{ink}}{{HTML}}{{244A50}}
\definecolor{{edge}}{{HTML}}{{8A8A8A}}
\begin{{document}}
\small
\begin{{tikzpicture}}[
  sep/.style={{edge!45,line width=.4pt}},
  ref/.style={{edge,line width=.8pt}},
  wins/.style={{anchor=west,xshift=4pt,font=\footnotesize}},
  winhead/.style={{anchor=south west,xshift=4pt,font=\footnotesize\itshape}},
  reflab/.style={{anchor=south,font=\footnotesize,text=edge}}]
\begin{{groupplot}}[
  group style={{group size=2 by 1,horizontal sep=1.6cm}},
  width=4.3cm,height=7.4cm,scale only axis,
  xmin=-15,xmax=40,ymin=0.4,ymax={n + 0.6},
  xtick={{-10,0,10,20,30,40}},
  xticklabel style={{font=\footnotesize}},
  title style={{font=\small,yshift=10pt}},
  ytick style={{draw=none}},
  yticklabel style={{font=\footnotesize}},
  axis line style={{edge}},
  tick style={{edge}},
  clip=false,
  mean/.style={{only marks,mark=*,mark size=1.7pt,color=ink,
    error bars/.cd,x dir=both,x explicit,error bar style={{line width=.9pt,color=ink}},error mark=|}},
  seed/.style={{only marks,mark=o,mark size=1.6pt,color=ink,
    error bars/.cd,x dir=both,x explicit,error bar style={{line width=.6pt,color=ink}},error mark=|}},
]
{body}
\end{{groupplot}}
\node[anchor=north,font=\footnotesize] at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-0.55)$)
  {{Cost difference, learner minus static risk threshold, per 1,000 arrivals (negative favors the learner)}};
\end{{tikzpicture}}
\end{{document}}
"""


def main():
    texfile = HERE / f"{NAME}.tex"
    texfile.write_text(tex(load()))
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", texfile.name],
                   cwd=HERE, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["pdftoppm", "-png", "-r", "600", "-singlefile", f"{NAME}.pdf", f"{NAME}_600dpi"],
                   cwd=HERE, check=True)
    for ext in ("aux", "log"):
        (HERE / f"{NAME}.{ext}").unlink(missing_ok=True)
    print(f"wrote {NAME}.tex, {NAME}.pdf, {NAME}_600dpi.png")


if __name__ == "__main__":
    main()
