from sklearn.ensemble import RandomForestRegressor

from ..resultados import Metodo
from .base_ml import classificar, preparar


def random_forest(a):
    params = dict(n_estimators=200, max_depth=3, min_samples_leaf=4, min_samples_split=8,
                  max_features=.7, bootstrap=True, criterion="squared_error",
                  random_state=42, n_jobs=1)
    base = (a, Metodo.RANDOM_FOREST, "Redução média de impureza decrescente", params)
    x, y, descartes = preparar(*base, minimo=12)
    if x.empty:
        return descartes
    valores = RandomForestRegressor(**params).fit(x, y).feature_importances_
    aviso = ("Preditores correlacionados podem dividir importância. A impureza favorece "
             "mais pontos de corte e não estima desempenho fora do treino.")
    return classificar(*base, aviso, x, valores, descartes,
                       "" if valores.sum() else "Nenhuma divisão informativa.")
