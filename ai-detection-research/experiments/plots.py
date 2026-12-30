"""Small print-friendly figures with explicit units."""

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from IPython.display import Image, display

BLUE, ORANGE, INK = "#145da9", "#b45923", "#192b40"
plt.rcParams.update(
    {
        "figure.dpi": 110,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelcolor": INK,
        "axes.titleweight": "bold",
        "text.color": INK,
        "axes.edgecolor": "#8fa2b7",
        "axes.titlepad": 11,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
    }
)


def show(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=115, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    display(Image(data=buf.getvalue()))
