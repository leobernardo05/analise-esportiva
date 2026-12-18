from ..resultados import Metodo
from .comum import correlacoes


def spearman(amostras):
    return correlacoes(amostras, Metodo.SPEARMAN)
