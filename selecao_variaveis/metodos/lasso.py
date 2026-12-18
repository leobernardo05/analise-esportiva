import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..resultados import Metodo
from .base_ml import classificar, divisoes, janela, preparar


def _ajustar(x, y, alpha, params):
    modelo = make_pipeline(StandardScaler(), Lasso(alpha=alpha, max_iter=params["max_iter"],
                                                  tol=params["tol"], selection="cyclic"))
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always", ConvergenceWarning)
        modelo.fit(x, y)
    if any(issubclass(w.category, ConvergenceWarning) for w in avisos):
        return None
    return modelo


def lasso(a):
    params = dict(max_iter=30000, tol=1e-5, grade=tuple(map(float, np.logspace(-5, 2, 22))),
                  escala="StandardScaler", selecao="cyclic")
    base = (a, Metodo.LASSO, "Menor EQM temporal e |coeficiente| não nulo decrescente", params)
    x, y, descartes = preparar(*base, minimo=20)
    if x.empty:
        return descartes

    def falhar(motivo):
        return classificar(*base, "", x, np.zeros(x.shape[1]), descartes, motivo)

    dobras = [janela(a, i, j) for i, j in divisoes(len(y))]
    params["treinos"] = tuple(len(d.y_treino) for d in dobras)
    if not dobras or any(d.x_treino.empty or d.y_treino.nunique() < 2 for d in dobras):
        return falhar("Validação temporal inviável por falta de variação ou amostra.")
    erros = {}
    falhas = []
    for alpha in params["grade"]:
        perdas = []
        for d in dobras:
            modelo = _ajustar(d.x_treino, d.y_treino, alpha, params)
            if modelo is None:
                falhas.append(alpha)
                break
            erro = modelo.predict(d.x_avaliacao) - d.y_avaliacao.to_numpy()
            perdas.append(np.mean(erro**2))
        else:
            erros[alpha] = np.mean(perdas)
    params["sem_convergencia"] = tuple(falhas)
    if not erros:
        return falhar("Nenhum alpha convergiu em todas as divisões.")
    alpha = min(erros, key=lambda v: (erros[v], -v))
    params["alpha"] = alpha
    modelo = _ajustar(x, y, alpha, params)
    if modelo is None:
        return falhar("Sem convergência no ajuste final.")
    return classificar(*base, "Efeito por desvio padrão de X. Correlatos podem trocar de posição.",
                       x, modelo[-1].coef_, descartes)
