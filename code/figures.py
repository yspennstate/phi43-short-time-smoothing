"""Writes fig_tv.tex (the limit law of Theorem 2) and fig_lin.tex (from linear_approx.csv)."""
import csv
import math
import pathlib

root = pathlib.Path(__file__).resolve().parent
out = root.parent


def tv(tau, size):
    d = size * math.sqrt(2 * tau / math.expm1(2 * tau))
    return math.erf(d / 2 / math.sqrt(2))          # 2 Phi(d/2) - 1


def coords(points):
    return " ".join("(%.5g,%.5g)" % p for p in points)


taus = [10 ** (-3 + 4 * i / 80) for i in range(81)]
lines = [r"\begin{tikzpicture}",
         r"\begin{semilogxaxis}[width=0.82\textwidth,height=0.42\textwidth,xlabel={$\tau=tr_k$},",
         r"  ylabel={limit of the distance},ymin=0,ymax=1,xmin=1e-3,xmax=10,legend style={at={(0.03,0.04)},anchor=south west,font=\footnotesize}]"]
for size, style in ((4, "solid"), (2, "dashed"), (1, "dotted")):
    lines.append(r"\addplot[thick,%s] coordinates {%s};" % (style, coords((s, tv(s, size)) for s in taus)))
    lines.append(r"\addlegendentry{$\|h\|_2=%d$}" % size)
lines += [r"\end{semilogxaxis}", r"\end{tikzpicture}"]
(out / "fig_tv.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

rows = [l.split(",") for l in (root / "linear_approx.csv").read_text().splitlines()
        if l.startswith(("smooth", "rough"))]
assert len(rows) == 60
lines = [r"\begin{tikzpicture}"]
for pos, name, title in (("", "smooth", "smooth direction"), ("at={(a.east)},anchor=west,xshift=14mm,", "rough", "rough direction")):
    lines.append(r"\begin{loglogaxis}[%sname=%s,width=0.5\textwidth,height=0.46\textwidth,xlabel={$t$},title={%s},"
                 % (pos, "a" if name == "smooth" else "b", title))
    lines.append(r"  xmin=8e-5,xmax=0.13,ymin=2e-4,ymax=6e-2,legend pos=north west,legend style={font=\footnotesize}]")
    for n, mark in ((4, "o"), (8, "square"), (16, "triangle")):
        pts = [(float(r[2]), float(r[3])) for r in rows if r[0] == name and int(r[1]) == n]
        lines.append(r"\addplot[mark=%s,mark size=1.6pt] coordinates {%s};" % (mark, coords(pts)))
        if name == "smooth":
            lines.append(r"\addlegendentry{$n=%d$}" % n)
    lines.append(r"\addplot[dashed,domain=1e-4:1e-2,samples=2] {0.15*sqrt(x)};")
    if name == "smooth":
        lines.append(r"\addlegendentry{slope $1/2$}")
    lines.append(r"\end{loglogaxis}")
lines.append(r"\end{tikzpicture}")
(out / "fig_lin.tex").write_text("\n".join(lines) + "\n", encoding="ascii")

# numbers quoted in the text
get = {(r[0], int(r[1]), float(r[2])): (float(r[3]), float(r[4])) for r in rows}
ts = sorted({k[2] for k in get})
for name in ("smooth", "rough"):
    for n in (4, 8, 16):
        a, b, c = (get[(name, n, ts[i])][0] for i in (0, 3, 6))
        print(name, n, "slopes %.2f %.2f" % (math.log10(b / a), math.log10(c / b)))
print("largest relative standard error %.2f" % max(float(r[4]) / float(r[3]) for r in rows))
print("tv at tau->0, size 1: %.5f" % tv(1e-9, 1))
