"""
method_overview.py -- Fig. 1 of main_ijcnn.tex: the PQ-IK pipeline, sized for one IEEE column.
Run from the project root:  python method_overview.py
Writes Output/paper/method_overview.pdf (used by LaTeX) and a .png preview.
No numbers are computed here; the labels repeat settings stated in Sections III-IV
(60 s windows, 5 s hop, Q <= 6, |theta| <= pi/4, t = 100, psi in {2,...,32}, alpha = 0.10, m = 3).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 6.5,
    "pdf.fonttype": 42,  # embed TrueType fonts in the PDF
    "ps.fonttype": 42,
})

OUT = Path("Output/paper")
OUT.mkdir(parents=True, exist_ok=True)

CLASSICAL, QUANTUM, KEY = "#EFEFEF", "#E3DCF3", "#DCEFD6"
EDGE, NOISE = "0.25", "#9A3412"

BW, BH = 22.0, 14.0            # box width and height (axis units)
XS = [1.0, 26.0, 51.0, 76.0]   # left edges of the four columns
Y_TOP, Y_BOT = 36.0, 8.0       # bottom edges of the two rows

fig = plt.figure(figsize=(3.5, 1.9))  # one IEEE column
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 54)
ax.axis("off")


def box(x, y, title, detail, fc):
    ax.add_patch(FancyBboxPatch((x, y), BW, BH, boxstyle="round,pad=0.3,rounding_size=1.5",
                                fc=fc, ec=EDGE, lw=0.6))
    ax.text(x + BW / 2, y + BH - 3.4, title, ha="center", va="center", fontweight="bold")
    ax.text(x + BW / 2, y + (BH - 5.5) / 2, detail, ha="center", va="center",
            fontsize=5.6, linespacing=1.15)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.2",
                                mutation_scale=6, shrinkA=0, shrinkB=0))


top = [  # left to right
    ("Window features", "60 s windows,\n5 s hop", CLASSICAL),
    ("Super-nodes", "PC1 per branch,\n$Q\\leq 6$", CLASSICAL),
    ("Copula angles", "$|\\theta_q|\\leq\\pi/4$,\nno bandwidth", CLASSICAL),
    ("Circuit", "$H$, $R_Z(2\\theta_q)$\n[+ $R_{ZZ}$ ring]", QUANTUM),
]
bottom = [  # right to left
    ("Readout", "$\\langle X_q\\rangle$, $\\langle Y_q\\rangle$\n2 circuits", QUANTUM),
    ("Standardize", "$z_c=(f_c-\\mu_c)/\\sigma_c$\non baseline fit", KEY),
    ("Isolation cells", "IDK, $t=100$,\n$\\psi\\in\\{2,\\ldots,32\\}$", CLASSICAL),
    ("Conformal alarm", "$p\\leq 0.10$ for\n3 windows in a row", CLASSICAL),
]

for x, (t, d, c) in zip(XS, top):
    box(x, Y_TOP, t, d, c)
for x, (t, d, c) in zip(reversed(XS), bottom):
    box(x, Y_BOT, t, d, c)

ym_top, ym_bot = Y_TOP + BH / 2, Y_BOT + BH / 2
for x in XS[:-1]:
    arrow(x + BW, ym_top, x + 25.0, ym_top)        # top row, left to right
xc = XS[-1] + BW / 2
arrow(xc, Y_TOP, xc, Y_BOT + BH)                   # circuit down to readout
for x in XS[1:]:
    arrow(x, ym_bot, x - 25.0 + BW, ym_bot)        # bottom row, right to left

ym_gap = (Y_TOP + Y_BOT + BH) / 2
ax.text(xc - 2.0, ym_gap, "gate and\nreadout noise", ha="right", va="center",
        fontsize=5.4, color=NOISE, style="italic", linespacing=1.1)
ax.text(XS[2] + BW / 2, Y_BOT - 4.0, "in-class noise cancels (Prop. 2)", ha="center",
        va="center", fontsize=5.4, color=NOISE, style="italic")
ax.text(XS[1] + BW / 2 - 4.0, ym_gap, "fit and calibration pools: baseline\nwindows of other subjects",
        ha="center", va="center", fontsize=5.4, color="0.3", linespacing=1.1)

fig.savefig(OUT / "method_overview.pdf", bbox_inches="tight", pad_inches=0.01)
fig.savefig(OUT / "method_overview.png", dpi=300, bbox_inches="tight", pad_inches=0.01)
print("saved", OUT / "method_overview.pdf") 