"""Agregação ordinal sem dependências científicas ou web."""
from itertools import groupby
from math import fsum

VIF = "VIF diagnóstico"
VOTOS = ("Pearson", "Spearman", "Individual", "Condicional",
         "Informação mútua", "Random Forest", "LASSO")


def chave_empate(metodo, linha):
    if metodo in ("Individual", "Condicional"):
        return linha["q"], linha["p"]
    return abs(linha["valor"])


def normalizar(metodo, linhas):
    """Posição média para empates exatos. Ausência vale zero na agregação."""
    validas = sorted((r for r in linhas if r["pos"] is not None), key=lambda r: r["pos"])
    n = len(validas)
    pontos = {}
    for _, grupo in groupby(validas, key=lambda r: chave_empate(metodo, r)):
        bloco = list(grupo)
        media = (bloco[0]["pos"] + bloco[-1]["pos"]) / 2
        for r in bloco:
            pontos[r["var"]] = (r["pos"], (n + 1 - media) / n)
    return pontos


def combinar(metodos, escolhidos):
    if set(escolhidos) - set(VOTOS) - {VIF}:
        raise ValueError("Método desconhecido")
    votos = {m: normalizar(m, metodos[m]["linhas"]) for m in VOTOS if m in escolhidos}
    if len(votos) < 2:
        raise ValueError("Escolha ao menos dois métodos além do VIF.")
    ativos = [m for m in votos if votos[m]]
    vazios = [m for m in votos if not votos[m]]
    saida = []
    if len(ativos) >= 2:
        for var in set().union(*votos.values()):
            posicoes = {m: votos[m][var][0] for m in ativos if var in votos[m]}
            nota = fsum(votos[m][var][1] for m in posicoes) / len(ativos)
            saida.append(dict(var=var, nota=nota, posicoes=posicoes))
        saida.sort(key=lambda r: (-r["nota"], -len(r["posicoes"]), r["var"]))
        for pos, linha in enumerate(saida, 1):
            linha["pos"] = pos
    return dict(linhas=saida, ativos=ativos, vazios=vazios)
