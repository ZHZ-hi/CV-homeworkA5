from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib import font_manager as fm


PREFERRED_FONTS = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
]


def configure_matplotlib_chinese() -> str | None:
    available = {font.name for font in fm.fontManager.ttflist}
    for font_name in PREFERRED_FONTS:
        if font_name in available:
            plt.rcParams["font.sans-serif"] = [font_name]
            plt.rcParams["axes.unicode_minus"] = False
            return font_name
    return None
