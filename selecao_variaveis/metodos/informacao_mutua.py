from sklearn.feature_selection import mutual_info_regression

from ..resultados import Metodo
from .base_ml import classificar, preparar


def informacao_mutua(a):
    params = dict(n_neighbors=3, random_state=42, discrete_features=False, n_jobs=1)
    base = (a, Metodo.INFORMACAO_MUTUA, "Informação mútua decrescente em nats", params)
    x, y, descartes = preparar(*base, minimo=8)
    if x.empty:
        return descartes
    valores = mutual_info_regression(x, y, **params)
    aviso = ("Dependência sem direção. Zero não demonstra independência. "
             "Estimativa sensível à amostra, aos empates e à vizinhança.")
    return classificar(*base, aviso, x, valores, descartes)
