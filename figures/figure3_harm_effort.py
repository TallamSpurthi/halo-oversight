"""Build Figure 3: weighted harm against reviewer effort, baseline, 50 fresh seeds.

One point per protocol-specified policy (protocol-tuned, frozen), plus the
Q-learner's five-seed mean. Grey lines join equal simulated cost at the
declared effort weight. Reads results/, writes a pgfplots .tex
next to this script, compiles it and rasterizes it at 600 dpi.
Standard library only. Usage: python3 figure3_harm_effort.py
"""
import csv
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
NAME = "Figure3_HALO_harm_effort"
EFFORT_WEIGHT = 0.02  # declared price per reviewer minute (paper, Section 2.3)
XMIN, XMAX, YMIN, YMAX = 500, 1800, 0, 125
ISO_COSTS = list(range(30, 151, 10))

# policy label in policies.csv -> (label in the figure, label anchor, filled marker?)
POLICIES = {
    "Min. obligation": ("Minimum obligation", "west", True),
    "Static gates (B2)": ("Static risk threshold", "east", True),
    "Conf. threshold (B3)": ("Confidence threshold", "west", True),
    "Risk matrix (B4)": ("Risk matrix", "west", True),
    "Cap.-aware threshold": ("Capacity-aware threshold", "west", True),
    "LinUCB bandit (B5)": ("LinUCB bandit", "east", True),
    "Ref. linear Q-learner": ("Q-learner, seed 0", "north west", True),
}


def load():
    pts = []
    for r in csv.DictReader(open(RESULTS / "robustness" / "policies.csv")):
        if r["condition"] == "baseline" and r["analysis"] == "protocol-tuned" and r["policy"] in POLICIES:
            label, anchor, filled = POLICIES[r["policy"]]
            pts.append((float(r["effort"]), float(r["harm"]), label, anchor, filled))
    for r in csv.DictReader(open(RESULTS / "ablation" / "arms.csv")):
        if (r["seed_set"], r["condition"], r["policy"], r["arm"]) == ("fresh50", "baseline", "Q-learner", "seven levels"):
            pts.append((float(r["effort"]), float(r["harm"]), "Q-learner, five-seed mean", "south west", False))
    assert len(pts) == len(POLICIES) + 1, pts
    return pts


def tex(pts):
    iso = []
    for c in ISO_COSTS:
        # harm = c - w * effort, clipped to the plot box
        x0 = max(XMIN, (c - YMAX) / EFFORT_WEIGHT)
        x1 = min(XMAX, c / EFFORT_WEIGHT)
        if x0 >= x1:
            continue
        iso.append(f"\\addplot[iso] coordinates {{({x0:.1f},{c - EFFORT_WEIGHT * x0:.3f}) "
                   f"({x1:.1f},{c - EFFORT_WEIGHT * x1:.3f})}};")
        if x1 == XMAX:
            iso.append(f"\\node[isolab] at (axis cs:{XMAX},{c - EFFORT_WEIGHT * XMAX:.3f}) {{{c}}};")
    marks = []
    for x, y, label, anchor, filled in pts:
        style = "pt" if filled else "ptopen"
        marks.append(f"\\addplot[{style}] coordinates {{({x:.1f},{y:.3f})}};")
        marks.append(f"\\node[lab,anchor={anchor}] at (axis cs:{x:.1f},{y:.3f}) {{{label}}};")
    body = "\n".join(iso + marks)
    return rf"""\documentclass[border=3pt]{{standalone}}
\usepackage{{newtxtext,newtxmath}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
\definecolor{{ink}}{{HTML}}{{244A50}}
\definecolor{{edge}}{{HTML}}{{8A8A8A}}
\begin{{document}}
\small
\begin{{tikzpicture}}[
  lab/.style={{font=\footnotesize,inner sep=1.5pt,outer sep=2pt,fill=white,fill opacity=.85,text opacity=1}},
  isolab/.style={{anchor=west,font=\footnotesize,text=edge,inner sep=2pt}}]
\begin{{axis}}[
  width=9.6cm,height=6.6cm,scale only axis,
  xmin={XMIN},xmax={XMAX},ymin={YMIN},ymax={YMAX},
  xtick={{600,800,1000,1200,1400,1600,1800}},
  xticklabel style={{font=\footnotesize}},
  /pgf/number format/1000 sep={{\mathord{{,}}}},
  yticklabel style={{font=\footnotesize}},
  xlabel={{Reviewer effort, minutes per 1,000 arrivals}},
  ylabel={{Weighted harm per 1,000 arrivals}},
  label style={{font=\footnotesize}},
  axis line style={{edge}},tick style={{edge}},
  clip=false,
  iso/.style={{edge!45,line width=.4pt,forget plot}},
  pt/.style={{only marks,mark=*,mark size=2pt,color=ink}},
  ptopen/.style={{only marks,mark=o,mark size=2pt,color=ink,mark options={{line width=.8pt}}}},
]
{body}
\node[anchor=south west,font=\footnotesize\itshape,text=edge,inner sep=2pt] at (axis cs:{XMAX},{YMAX - 8}) {{Cost}};
\end{{axis}}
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
