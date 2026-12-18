"""Triagem exclusiva da regressão condicional."""

from dataclasses import replace

import numpy as np

from .comum import treino
from .vif import fatores, padronizar


def reduzir(a):
    x, y = treino(a)
    x = x.replace([np.inf, -np.inf], np.nan)
    removidas = {c: "Constante ou ausente" for c in x if x[c].nunique() < 2}
    x = x.drop(columns=list(removidas)).dropna()
    protegido = "media_" + str(y.name)
    while x.shape[1] > 1 and len(x) > 1:
        constantes = x.columns[x.nunique() < 2]
        if len(constantes):
            c = constantes[0]
            motivo = "Constante nos casos completos"
        else:
            z = padronizar(x.to_numpy(float))
            valores = dict(zip(x, fatores(z)))
            corr = x.corr().abs()
            pares = [(corr.loc[c, d], c, d) for c in x for d in x if c < d]
            maior, u, v = max(pares)
            exatas = [c for c in x if np.isinf(valores[c])]
            if exatas:
                candidatos = exatas
                motivo = "Dependência linear exata ou numérica"
            elif maior >= .95:
                candidatos = [u, v]
                motivo = f"|r| = {maior:.5f} entre {u} e {v}"
            elif max(valores.values()) > 10:
                candidatos = list(x)
                motivo = f"VIF máximo do bloco = {max(valores.values()):.4f}"
            else:
                break
            c = max((c for c in candidatos if c != protegido),
                    key=lambda c: (valores[c], corr[c].sum(), c), default=protegido)
            motivo += f". VIF removido = {valores[c]:.4f}"
        removidas[c] = motivo
        x = x.drop(columns=c)
    return replace(a, x_treino=x, y_treino=y.loc[x.index], historicos_treino=None), removidas
