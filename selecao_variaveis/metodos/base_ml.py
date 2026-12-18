from dataclasses import replace

import numpy as np
from sklearn.model_selection import TimeSeriesSplit

from ..dados import identificar_inadequadas, tratar_ausencias
from .comum import linha, treino


def divisoes(n):
    # No mínimo 12 exemplos iniciais e 4 por bloco de validação.
    k = min(3, (n - 12) // 4)
    if k < 2:
        return []
    tamanho = min(n // (k + 1), (n - 12) // k)
    return list(TimeSeriesSplit(n_splits=k, test_size=tamanho).split(range(n)))


def janela(a, indices, validacao):
    x, y = treino(a)
    bruto = a.historicos_treino
    if bruto is None:
        bruto = x
    if not bruto.index.equals(y.index):
        raise ValueError("Históricos desalinhados")
    bruto = bruto.replace([np.inf, -np.inf], np.nan)
    bloco = bruto.iloc[indices]
    motivos = identificar_inadequadas(bloco, y.name) if a.historicos_treino is not None else {}
    nomes = [c for c in bloco if c not in motivos and bloco[c].nunique() > 1]
    ajuste, teste, medianas = tratar_ausencias(bloco[nomes], bruto.iloc[validacao][nomes])
    return replace(a, x_treino=ajuste, y_treino=y.iloc[indices], historicos_treino=(
        bloco if a.historicos_treino is not None else None), medianas=medianas,
        x_avaliacao=teste, y_avaliacao=y.iloc[validacao], excluidas=motivos)


def preparar(a, metodo, criterio, params, minimo):
    x, y = treino(a)
    x = x.replace([np.inf, -np.inf], np.nan)
    n = len(y)
    falha = ""
    if n < minimo:
        falha = f"Amostra insuficiente. Mínimo de {minimo}."
    elif not np.isfinite(y).all() or y.nunique() < 2:
        falha = "Alvo ausente ou constante."
    nomes = [c for c in x if not falha and x[c].nunique() > 1]
    descartes = [linha(a, metodo, c, n, criterio, "indefinido",
                       falha or "Constante ou sem observações.", parametros=tuple(params.items()))
                 for c in sorted(set(x) - set(nomes))]
    return x[nomes].fillna(x[nomes].median()), y, descartes


def classificar(a, metodo, criterio, params, motivo, x, valores, descartes, falha=""):
    validas = []
    for c, v in zip(x, valores):
        base = (a, metodo, c, len(x), criterio)
        campos = dict(parametros=tuple(params.items()))
        if falha or not np.isfinite(v):
            descartes.append(linha(*base, "indefinido", falha or "Valor não finito.", **campos))
        elif metodo.name == "LASSO" and v == 0:
            descartes.append(linha(*base, "eliminada", "Coeficiente zerado pela penalização L1.",
                                   0., **campos))
        else:
            validas.append(linha(*base, "selecionada" if metodo.name == "LASSO" else "estimada",
                                 motivo, float(v), **campos))
    validas.sort(key=lambda r: (-r.magnitude, r.variavel))
    return [replace(r, posicao=i) for i, r in enumerate(validas, 1)] + descartes
