"""Testes bilaterais exploratórios, com ajuste BH por família."""

import numpy as np
from scipy import stats

from ..resultados import Metodo
from .comum import linha, ordenar, treino
from .pearson import pearson
from .vif import fatores, padronizar


CRITERIO = "p ajustado por BH crescente, depois p bruto e nome"
AVISO = ("Inferência exploratória. Dependência temporal e pré-seleção no mesmo "
         "treino podem enviesar a inferência. Sem garantia causal ou preditiva.")


def _individuais(a, alfa):
    linhas = []
    for r in pearson(a):
        gl = r.n - 2
        t = None
        if r.valor_p is not None:
            coef = r.valor_metrica
            t = (np.copysign(np.inf, coef) if abs(coef) == 1 else
                 coef * np.sqrt(gl / (1 - coef**2)))
        linhas.append(linha(a, Metodo.SIGNIFICANCIA, r.variavel, r.n, CRITERIO,
                            r.status, r.justificativa + " " + AVISO, r.valor_metrica,
                            valor_p=r.valor_p, estatistica=t, gl=gl, alfa=alfa,
                            hipotese_nula=r.hipotese_nula, analise="individual"))
    return ordenar(linhas, significancia=True)


def _condicionais(a, alfa):
    x, y = treino(a)
    matriz = np.column_stack((x, y)).astype(float)
    matriz = matriz[np.isfinite(matriz).all(axis=1)]
    dados, alvo = matriz[:, :-1], matriz[:, -1]
    n, k = dados.shape
    gl = n - k - 1

    def resultado(c, motivo, **valores):
        return linha(a, Metodo.SIGNIFICANCIA, c, n, CRITERIO, "indefinido",
                     motivo + " " + AVISO, gl=gl, alfa=alfa, analise="condicional",
                     hipotese_nula=f"β de {c} = 0 dados os demais preditores", **valores)

    def bloquear(motivo):
        return [resultado(c, motivo) for c in sorted(x)]

    if not k or gl <= 0:
        return bloquear("Graus de liberdade residuais insuficientes.")
    if (np.ptp(matriz, axis=0) == 0).any():
        return bloquear("Alvo ou preditor constante.")
    z = padronizar(dados)
    if np.linalg.matrix_rank(z) < k:
        return bloquear("Matriz singular.")
    maior = max(fatores(z))
    if maior > 10:
        return bloquear(f"Multicolinearidade elevada (VIF máximo {maior:.2f} > 10).")
    # Centralização equivale a incluir intercepto. SVD evita inverter X'X.
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    inversa = vt.T / s
    centrado = alvo - alvo.mean()
    beta = inversa @ (u.T @ centrado)
    residuo = centrado - z @ beta
    if np.linalg.norm(residuo) <= 1e-12 * np.linalg.norm(centrado):
        return bloquear("Variância residual numericamente nula.")
    erros = np.sqrt((residuo @ residuo / gl) * np.sum(inversa**2, axis=1))
    t = beta / erros
    p = 2 * stats.t.sf(abs(t), gl)
    coef = beta / dados.std(axis=0)
    if not np.isfinite([coef, t, p]).all():
        return bloquear("Estimativa não finita.")
    linhas = [resultado(c, "Coeficiente parcial em unidades originais.",
                        valor=float(coef[i]), estatistica=float(t[i]), valor_p=float(p[i]))
              for i, c in enumerate(x)]
    return ordenar(linhas, significancia=True)


def significancia(amostras, alfa=.05, *, reduzir_colinearidade=False):
    if not 0 < alfa < 1:
        raise ValueError("Alfa deve estar entre zero e um")
    individuais = _individuais(amostras, alfa)
    if not reduzir_colinearidade:
        return individuais + _condicionais(amostras, alfa)
    from .reducao import reduzir
    reduzida, motivos = reduzir(amostras)
    excluidas = [linha(amostras, Metodo.SIGNIFICANCIA, c, len(reduzida.y_treino),
                       CRITERIO, "excluída", motivo, analise="condicional", alfa=alfa)
                 for c, motivo in motivos.items()]
    return individuais + _condicionais(reduzida, alfa) + excluidas
