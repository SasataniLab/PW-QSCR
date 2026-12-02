"""Minimal plotting layer that writes TikZ and compiles it with pdflatex (the revised figures were drawn this way).

Coordinates of a figure are PDF points with the origin at the bottom-left corner. Text is set in Helvetica
(Arial-like) at 8 pt; heat maps are embedded as PNG images written with PyMuPDF.
"""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pymupdf

TEXBIN = os.environ.get("TEXBIN", "")  # optional directory that contains pdflatex
COLORS = {"blue": "1F77B4", "orange": "FF7F0E", "green": "2CA02C", "red": "D62728", "purple": "9467BD", "gray": "7F7F7F",
          "brown": "8C564B", "black": "000000", "grid": "D9D9D9", "minor": "EDEDED", "frame": "000000", "lightblue": "AEC7E8", "white": "FFFFFF"}
INFERNO = ["000004", "1B0C42", "4B0C6B", "781C6D", "A52C60", "CF4446", "ED6925", "FB9A06", "F7D03C", "FCFFA4"]
_LUT = None


def inferno(v):
    """v in [0, 1] (array) -> uint8 RGB array"""
    global _LUT
    if _LUT is None:
        anchors = np.array([[int(h[i:i + 2], 16) for i in (0, 2, 4)] for h in INFERNO], float)
        t = np.linspace(0, 1, 256) * (len(INFERNO) - 1)
        i0 = np.minimum(t.astype(int), len(INFERNO) - 2)
        f = (t - i0)[:, None]
        _LUT = (anchors[i0] * (1 - f) + anchors[i0 + 1] * f).round().astype(np.uint8)
    idx = np.clip(np.round(np.asarray(v) * 255), 0, 255).astype(int)
    return _LUT[idx]


def write_png(path, rgb, scale=12):
    """rgb: (rows, cols, 3) uint8, first row at the top; each cell becomes scale x scale pixels"""
    big = np.kron(rgb, np.ones((scale, scale, 1), dtype=np.uint8))
    h, w = big.shape[:2]
    pymupdf.Pixmap(pymupdf.csRGB, w, h, big.tobytes(), False).save(str(path))


class Fig:
    def __init__(self, width, height, name, build):
        self.W, self.H, self.name = width, height, name
        self.build = Path(build)
        self.build.mkdir(parents=True, exist_ok=True)
        self.c = []
        self.nimg = 0

    def raw(self, s):
        self.c.append(s)

    def text(self, x, y, s, anchor="center", size=8, color="black", rotate=0, bold=False):
        opt = [f"anchor={anchor}", "inner sep=0pt", f"text=c{color}"]
        if rotate:
            opt.append(f"rotate={rotate}")
        body = (r"\bfseries " if bold else "") + s
        self.c.append(rf"\node[{','.join(opt)}] at ({x:.2f}pt,{y:.2f}pt) {{\fontsize{{{size}}}{{{size*1.2:.1f}}}\selectfont {body}}};")

    def label(self, x, y, letter, title=""):
        """panel letter (bold) and optional title, anchored at the left"""
        self.text(x, y, rf"\textbf{{{letter}}}" + (rf"\hspace{{3pt}}{title}" if title else ""), anchor="base west")

    def line(self, pts, color="black", lw=1.0, dash=None, opacity=None):
        opt = [f"c{color}", f"line width={lw}pt", "line join=round"]
        if dash:
            d = dash.split()
            opt.append("dash pattern=" + " ".join(("on " if i % 2 == 0 else "off ") + v for i, v in enumerate(d)))
        if opacity is not None:
            opt.append(f"opacity={opacity}")
        self.c.append(rf"\draw[{','.join(opt)}] " + " -- ".join(f"({x:.2f}pt,{y:.2f}pt)" for x, y in pts) + ";")

    def rect(self, x0, y0, x1, y1, fill=None, draw=None, lw=0.5, opacity=None):
        opt = []
        if fill:
            opt.append(f"fill=c{fill}")
        if draw:
            opt += [f"draw=c{draw}", f"line width={lw}pt"]
        if opacity is not None:
            opt.append(f"opacity={opacity}")
        self.c.append(rf"\path[{','.join(opt)}] ({x0:.2f}pt,{y0:.2f}pt) rectangle ({x1:.2f}pt,{y1:.2f}pt);")

    def marker(self, x, y, kind, color, size=2.2, lw=1.0, fill="white"):
        if kind == "o":
            self.c.append(rf"\fill[c{color}] ({x:.2f}pt,{y:.2f}pt) circle ({size}pt);")
        elif kind == "oo":  # open circle
            self.c.append(rf"\draw[c{color},line width={lw}pt,fill=c{fill}] ({x:.2f}pt,{y:.2f}pt) circle ({size}pt);")
        elif kind == "s":
            self.c.append(rf"\fill[c{color}] ({x-size:.2f}pt,{y-size:.2f}pt) rectangle ({x+size:.2f}pt,{y+size:.2f}pt);")
        elif kind == "ss":
            self.c.append(rf"\draw[c{color},line width={lw}pt,fill=c{fill}] ({x-size:.2f}pt,{y-size:.2f}pt) rectangle ({x+size:.2f}pt,{y+size:.2f}pt);")
        elif kind == "x":
            self.c.append(rf"\draw[c{color},line width={lw}pt] ({x-size:.2f}pt,{y-size:.2f}pt) -- ({x+size:.2f}pt,{y+size:.2f}pt) ({x-size:.2f}pt,{y+size:.2f}pt) -- ({x+size:.2f}pt,{y-size:.2f}pt);")
        elif kind == "^":
            self.c.append(rf"\fill[c{color}] ({x:.2f}pt,{y+1.25*size:.2f}pt) -- ({x-1.15*size:.2f}pt,{y-0.8*size:.2f}pt) -- ({x+1.15*size:.2f}pt,{y-0.8*size:.2f}pt) -- cycle;")
        elif kind == "d":
            self.c.append(rf"\fill[c{color}] ({x:.2f}pt,{y+1.3*size:.2f}pt) -- ({x-1.3*size:.2f}pt,{y:.2f}pt) -- ({x:.2f}pt,{y-1.3*size:.2f}pt) -- ({x+1.3*size:.2f}pt,{y:.2f}pt) -- cycle;")
        elif kind == "|":
            self.c.append(rf"\draw[c{color},line width={lw}pt] ({x:.2f}pt,{y-size:.2f}pt) -- ({x:.2f}pt,{y+size:.2f}pt);")

    def image(self, rgb, x0, y0, x1, y1, scale=12):
        self.nimg += 1
        fn = f"{self.name}_img{self.nimg}.png"
        write_png(self.build / fn, rgb, scale)
        self.c.append(rf"\node[anchor=south west,inner sep=0pt] at ({x0:.2f}pt,{y0:.2f}pt) {{\includegraphics[width={x1-x0:.2f}pt,height={y1-y0:.2f}pt]{{{fn}}}}};")

    def include(self, pdf, x, y, trim, anchor="north west"):
        """vector crop of another PDF: trim = (left, bottom, right, top) in bp"""
        self.c.append(rf"\node[anchor={anchor},inner sep=0pt] at ({x:.2f}pt,{y:.2f}pt) {{\includegraphics[trim={trim[0]}bp {trim[1]}bp {trim[2]}bp {trim[3]}bp,clip]{{{Path(pdf).as_posix()}}}}};")

    def legend(self, x, y, entries, dy=10.5, size=7.5, box=None, sample=16):
        """entries: list of (spec, label); spec = dict(color, dash, lw, marker, msize) ; (x, y) = top-left of first row"""
        if box:
            self.rect(box[0], box[1], box[2], box[3], fill="white", draw="grid", lw=0.5, opacity=0.9)
        for i, (sp, lab) in enumerate(entries):
            yy = y - i * dy
            if sp.get("line", True) and sp.get("color"):
                self.line([(x, yy), (x + sample, yy)], sp["color"], sp.get("lw", 1.0), sp.get("dash"))
            if sp.get("marker"):
                self.marker(x + sample / 2, yy, sp["marker"], sp["color"], sp.get("msize", 2.2), sp.get("mlw", 1.0))
            self.text(x + sample + 4, yy, lab, anchor="west", size=size)

    def colorbar(self, x0, y0, x1, y1, lo="0", hi="100", label="Efficiency (\\%)"):
        g = inferno(np.linspace(1, 0, 256))[:, None, :]
        self.image(g, x0, y0, x1, y1, scale=2)
        self.rect(x0, y0, x1, y1, draw="black", lw=0.5)
        self.text(x1 + 3, y0, lo, anchor="west")
        self.text(x1 + 3, y1, hi, anchor="west")
        self.text(x1 + 9, (y0 + y1) / 2, label, rotate=90)

    def save(self, outdir):
        cols = "\n".join(rf"\definecolor{{c{k}}}{{HTML}}{{{v}}}" for k, v in COLORS.items())
        tex = rf"""\documentclass{{article}}
\usepackage[paperwidth={self.W}bp,paperheight={self.H}bp,margin=0pt]{{geometry}}
\usepackage[T1]{{fontenc}}
\usepackage[scaled=0.92]{{helvet}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\usepackage{{sansmath}}\sansmath
\usepackage{{graphicx}}
\usepackage{{tikz}}
{cols}
\pagestyle{{empty}}\parindent=0pt
\begin{{document}}%
\begin{{tikzpicture}}[x=1bp,y=1bp]
\useasboundingbox (0,0) rectangle ({self.W},{self.H});
""" + "\n".join(re.sub(r"(?<=\d)pt", "bp", s) for s in self.c) + r"""
\end{tikzpicture}%
\end{document}
"""
        (self.build / f"{self.name}.tex").write_text(tex, encoding="utf-8")
        env = dict(os.environ)
        if TEXBIN:
            env["PATH"] = TEXBIN + os.pathsep + env["PATH"]
        r = subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{self.name}.tex"], cwd=self.build, env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode != 0:
            print(r.stdout[-1500:])
            raise SystemExit(f"pdflatex failed for {self.name}")
        Path(outdir).mkdir(parents=True, exist_ok=True)
        shutil.copy(self.build / f"{self.name}.pdf", Path(outdir) / f"{self.name}.pdf")
        d = pymupdf.open(self.build / f"{self.name}.pdf")
        d[0].get_pixmap(dpi=110).save(str(self.build / f"{self.name}.png"))
        print("saved", self.name, [round(v) for v in d[0].rect[2:]], "pages", len(d))


class Ax:
    def __init__(self, fig, x, y, w, h, xlim, ylim, xticks=(), yticks=(), xlabel=None, ylabel=None, xfmt=None, yfmt=None,
                 grid=True, xminor=(), yminor=(), ylog=False, xlabels=True, ylabels=True, ticksize=8):
        self.f, self.x, self.y, self.w, self.h = fig, x, y, w, h
        self.xlim, self.ylim, self.ylog = xlim, ylim, ylog
        self.xticks, self.yticks, self.xlabel, self.ylabel = xticks, yticks, xlabel, ylabel
        self.xfmt = xfmt or (lambda v: f"{v:g}")
        self.yfmt = yfmt or (lambda v: f"{v:g}")
        self.xlabels, self.ylabels, self.ticksize = xlabels, ylabels, ticksize
        if grid:
            for v in xminor:
                fig.line([(self.X(v), y), (self.X(v), y + h)], "minor", 0.3)
            for v in yminor:
                fig.line([(x, self.Y(v)), (x + w, self.Y(v))], "minor", 0.3)
            for v in xticks:
                fig.line([(self.X(v), y), (self.X(v), y + h)], "grid", 0.4)
            for v in yticks:
                fig.line([(x, self.Y(v)), (x + w, self.Y(v))], "grid", 0.4)

    def X(self, v):
        return self.x + (np.asarray(v, float) - self.xlim[0]) / (self.xlim[1] - self.xlim[0]) * self.w

    def Y(self, v):
        if self.ylog:
            a, b = np.log10(self.ylim[0]), np.log10(self.ylim[1])
            return self.y + (np.log10(np.asarray(v, float)) - a) / (b - a) * self.h
        return self.y + (np.asarray(v, float) - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * self.h

    def clip_on(self):
        self.f.raw(rf"\begin{{scope}}\clip ({self.x:.2f}pt,{self.y:.2f}pt) rectangle ({self.x+self.w:.2f}pt,{self.y+self.h:.2f}pt);")

    def clip_off(self):
        self.f.raw(r"\end{scope}")

    def plot(self, xs, ys, color, lw=1.0, dash=None, marker=None, msize=2.2, mlw=1.0, clip=True):
        if clip:
            self.clip_on()
        if lw:
            self.f.line(list(zip(self.X(xs), self.Y(ys))), color, lw, dash)
        if clip:
            self.clip_off()
        if marker:
            for a, b in zip(self.X(xs), self.Y(ys)):
                self.f.marker(float(a), float(b), marker, color, msize, mlw)

    def heat(self, vals, extent, vmin=0.0, vmax=100.0, scale=12, gridlines=True):
        """vals: 2-D array with the first row at the bottom; extent = (x0, x1, y0, y1) in data units (cell edges)"""
        rgb = inferno((np.asarray(vals)[::-1] - vmin) / (vmax - vmin))
        self.f.image(rgb, float(self.X(extent[0])), float(self.Y(extent[2])), float(self.X(extent[1])), float(self.Y(extent[3])), scale)
        if gridlines:
            for v in self.xticks:
                self.f.line([(self.X(v), self.y), (self.X(v), self.y + self.h)], "white", 0.4, opacity=0.35)
            for v in self.yticks:
                self.f.line([(self.x, self.Y(v)), (self.x + self.w, self.Y(v))], "white", 0.4, opacity=0.35)

    def frame(self):
        f, x, y, w, h = self.f, self.x, self.y, self.w, self.h
        f.rect(x, y, x + w, y + h, draw="black", lw=0.6)
        for v in self.xticks:
            f.line([(self.X(v), y), (self.X(v), y - 2.5)], "black", 0.6)
            if self.xlabels:
                f.text(float(self.X(v)), y - 4.5, self.xfmt(v), anchor="north", size=self.ticksize)
        for v in self.yticks:
            f.line([(x, self.Y(v)), (x - 2.5, self.Y(v))], "black", 0.6)
            if self.ylabels:
                f.text(x - 4.5, float(self.Y(v)), self.yfmt(v), anchor="east", size=self.ticksize)
        if self.xlabel:
            f.text(x + w / 2, y - 16, self.xlabel, anchor="north")
        if self.ylabel:
            f.text(x - self.ylabel_off, y + h / 2, self.ylabel, rotate=90, anchor="south")

    ylabel_off = 24
