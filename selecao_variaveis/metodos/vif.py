from dataclasses import replace

import numpy as np

from ..resultados import Metodo
from .comum import linha, treino


def padronizar(matriz):
    return (matriz - matriz.mean(axis=0)) / matriz.std(axis=0)


def fatores(z):
    """Regressões auxiliares centradas, com solução de mínimos quadrados."""
    for j, coluna in enumerate(z.T):
        outras = np.delete(z, j, axis=1)
        residuo = coluna - outras @ np.linalg.lstsq(outras, coluna, rcond=None)[0]
        tolerancia = residuo @ residuo / (coluna @ coluna)
        yield np.inf if tolerancia <= 1e-24 else max(1., 1 / tolerancia)


def vif(a):
    x, _ = treino(a)
    x = x.replace([np.inf, -np.inf], np.nan)
    nomes = [c for c in x if x[c].nunique() > 1]
    completas = x[nomes].dropna()
    n = len(completas)
    criterio = "Menor redundância (VIF crescente), sem importância preditiva"
    linhas = []
    for c in x:
        if c not in nomes:
            linhas.append(linha(a, Metodo.VIF, c, int(x[c].count()), criterio,
                                "indefinido", "Constante ou sem dados. Excluir."))
    if nomes and (n <= len(nomes) or (completas.nunique() < 2).any()):
        for c in nomes:
            linhas.append(linha(a, Metodo.VIF, c, n, criterio, "indefinido",
                                "Casos completos insuficientes ou constantes. Rever matriz."))
    elif nomes:
        z = padronizar(completas.to_numpy(float))
        aviso = " Matriz singular." if np.linalg.matrix_rank(z) < len(nomes) else ""
        for c, valor in zip(nomes, fatores(z)):
            if np.isinf(valor):
                status, motivo = "dependência linear", "Remover uma combinação redundante."
            elif valor > 10:
                status, motivo = "elevada", "Rever ou combinar preditores redundantes."
            elif valor > 5:
                status, motivo = "atenção", "Examinar estabilidade dos coeficientes."
            else:
                status, motivo = "baixa", "Sem alerta pelo limite adotado."
            linhas.append(linha(a, Metodo.VIF, c, n, criterio, status, motivo + aviso, float(valor)))
    linhas.sort(key=lambda r: (r.valor_metrica or np.inf, r.variavel))
    return [replace(r, posicao_diagnostica=i) if r.valor_metrica and np.isfinite(r.valor_metrica)
            else r for i, r in enumerate(linhas, 1)]
