"""Print style of the thesis figures: the document's font, sizes readable at the printed width, decimal commas.

Figures drawn inside thesis_style() should be sized in the inches they take on the page (text width 6.3 in).
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import matplotlib
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

LM_FONTS = Path("/usr/share/texmf/fonts/opentype/public/lm")  # Latin Modern of TeX Live, close to the thesis's VNR


@contextmanager
def thesis_style(size: float = 9.0):
    """Latin Modern Roman at `size` points; DejaVu Sans fills in glyphs it lacks (or everything, if it is missing)."""
    for name in ("regular", "bold", "italic"):
        if (path := LM_FONTS / f"lmroman10-{name}.otf").exists():
            font_manager.fontManager.addfont(path)
    with matplotlib.rc_context({"font.family": ["Latin Modern Roman", "DejaVu Sans"], "mathtext.fontset": "cm", "font.size": size,
                                "axes.titlesize": size + 0.5, "axes.labelsize": size, "xtick.labelsize": size - 0.5,
                                "ytick.labelsize": size - 0.5, "legend.fontsize": size - 0.3, "axes.unicode_minus": True}):
        yield


def comma(axis) -> None:
    """Decimal comma and a real minus sign on one axis."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−")))
