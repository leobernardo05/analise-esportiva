"""Serialização de figuras com resolução definida pelo chamador."""
from base64 import b64encode
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def serializar_png(fig, *, dpi, **opcoes):
    with BytesIO() as memoria:
        fig.savefig(memoria, format="png", dpi=dpi, bbox_inches="tight", **opcoes)
        return b64encode(memoria.getvalue()).decode("ascii")
