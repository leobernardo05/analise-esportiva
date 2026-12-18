from ..resultados import Metodo
from .comum import correlacoes


def pearson(amostras):
    return correlacoes(amostras, Metodo.PEARSON)
