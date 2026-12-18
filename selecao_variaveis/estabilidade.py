"""Comparação descritiva dos primeiros lugares em prefixos do treino."""

from itertools import combinations

import numpy as np

from .metodos import informacao_mutua, lasso, pearson, random_forest, significancia, spearman, vif
from .metodos.base_ml import janela
from .metodos.comum import treino


def rankings(a):
    testes = significancia(a, reduzir_colinearidade=True)
    return {
        "Pearson": pearson(a), "Spearman": spearman(a),
        "Individual": [r for r in testes if r.analise == "individual"],
        "Condicional": [r for r in testes if r.analise == "condicional"],
        "VIF diagnóstico": vif(a), "Informação mútua": informacao_mutua(a),
        "Random Forest": random_forest(a), "LASSO": lasso(a),
    }


def _resumo(series, cortes, top):
    mapas = [{r.variavel: r.posicao or r.posicao_diagnostica for r in lista} for lista in series]
    nomes = sorted(set().union(*mapas))
    posicoes = {c: tuple(m.get(c) for m in mapas) for c in nomes}
    grupos = [{c for c, p in m.items() if p and p <= top} for m in mapas]
    acordos = [len(u & v) / len(u | v) for u, v in combinations(grupos, 2) if u and v]
    indice = float(np.mean(acordos)) if acordos else None
    status = "inviável"
    if indice is not None:
        status = "instável" if indice < .5 else "sobreposição ≥ 50%"
    return dict(treinos=cortes, posicoes=posicoes, top=top, jaccard=indice, status=status,
                frequencias={c: sum(c in g for g in grupos) / len(grupos) for c in nomes},
                sem_ranking=tuple(n for n, g in zip(cortes, grupos) if not g),
                motivos=tuple(lista[0].justificativa if lista else "Sem preditores"
                              for lista, g in zip(series, grupos) if not g))


def estabilidade(a, top=3):
    if top < 1:
        raise ValueError("Top deve ser positivo")
    x, _ = treino(a)
    n = len(x)
    k = min(3, (n - 20) // 4)
    if k < 2:
        return {"status": "inviável", "motivo": "Menos de 28 observações de treino"}
    passo = (n - 20) // k
    cortes = tuple(n - i * passo for i in range(k, 0, -1))
    series = []
    for fim in cortes:
        bloco = janela(a, range(fim), range(fim, fim + passo))
        series.append(rankings(bloco))
    return {nome: _resumo([s[nome] for s in series], cortes, top) for nome in series[0]}
