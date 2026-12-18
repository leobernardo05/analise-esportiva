"""Operações comuns sobre o bloco de treinamento."""

from dataclasses import replace

import numpy as np
from scipy import stats

from ..resultados import Metodo, Resultado


def treino(a):
    x, y = a.x_treino, a.y_treino
    if not x.index.equals(y.index) or not x.index.is_unique or not x.index.is_monotonic_increasing:
        raise ValueError("Treino desalinhado ou fora de ordem")
    if not x.columns.is_unique or y.name in x.columns:
        raise ValueError("Preditores duplicados ou alvo presente nos preditores")
    return x, y


def linha(a, metodo, nome, n, criterio, status, motivo, valor=None, **campos):
    padroes = {
        Metodo.VIF: (("atencao", 5), ("elevado", 10)),
        Metodo.SIGNIFICANCIA: (("ajuste", "BH"), ("alfa", campos.get("alfa")), ("limite_vif", 10)),
        Metodo.PEARSON: (("limiares", (.3, .7)), ("ajuste", "BH")),
        Metodo.SPEARMAN: (("limiares", (.3, .7)), ("postos", "médios"), ("ajuste", "BH")),
    }
    campos.setdefault("parametros", padroes.get(metodo, ()))
    return Resultado(metodo, nome, valor, None, criterio, status, motivo,
                     equipe=a.equipe, alvo=a.y_treino.name, n=n, **campos)


def ordenar(linhas, significancia=False):
    validas = [r for r in linhas if r.valor_p is not None]
    ajustados = stats.false_discovery_control([r.valor_p for r in validas], method="bh")
    saida = []
    for r, q in zip(validas, ajustados):
        status = r.status
        if significancia:
            status = "evidência" if q <= r.alfa else "sem evidência suficiente"
        saida.append(replace(r, p_ajustado=float(q), status=status))
    if significancia:
        saida.sort(key=lambda r: (r.p_ajustado, r.valor_p, r.variavel))
    else:
        saida.sort(key=lambda r: (-abs(r.valor_metrica), r.variavel))
    invalidas = sorted((r for r in linhas if r.valor_p is None), key=lambda r: r.variavel)
    return [replace(r, posicao=i) for i, r in enumerate(saida, 1)] + invalidas


def correlacoes(a, metodo):
    x, y = treino(a)
    linhas = []
    postos = metodo == Metodo.SPEARMAN
    criterio = "Magnitude de ρ de Spearman" if postos else "Magnitude de r de Pearson"
    for nome in x:
        pares = np.column_stack((x[nome], y)).astype(float)
        u, v = pares[np.isfinite(pares).all(axis=1)].T
        n = len(u)
        base = (a, metodo, nome, n, criterio)
        if n < 3 or np.ptp(u) == 0 or np.ptp(v) == 0:
            motivo = "Menos de três pares válidos" if n < 3 else "Preditor ou alvo constante"
            linhas.append(linha(*base, "indefinido", motivo))
            continue
        r, p = stats.pearsonr(u, v)
        coef, prob = stats.spearmanr(u, v) if postos else (r, p)
        if not np.isfinite([coef, prob, r]).all():
            linhas.append(linha(*base, "indefinido", "Resultado não finito"))
            continue
        # SciPy pode retornar 1 + poucos ulps quando a correlação é quase nula.
        if 1 < prob <= 1 + 8 * np.finfo(float).eps:
            prob = 1.0
        intensidade = "fraca" if abs(coef) < .3 else "moderada" if abs(coef) < .7 else "forte"
        empates = min(len(np.unique(u)), len(np.unique(v))) < n
        texto = "Associação linear."
        if postos:
            delta = abs(coef) - abs(r)
            texto = f"Associação monotônica. |ρ| − |r| = {delta:+.4f}."
            if empates:
                texto += " Empates recebem postos médios."
        linhas.append(linha(*base, intensidade, texto + " Associação sem inferência causal.",
                            float(coef), valor_p=float(prob), estatistica=float(coef),
                            pearson=float(r) if postos else None, empates=empates,
                            hipotese_nula="ρ de Spearman = 0" if postos else "r populacional = 0"))
    return ordenar(linhas)
