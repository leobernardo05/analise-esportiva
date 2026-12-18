"""Avaliação complementar congelada. Não escolhe método, tamanho do Top ou penalização."""
import gzip
from hashlib import sha256
import json
from itertools import combinations

import numpy as np
import pandas as pd

from compartilhado.caminhos import ORIGINAL, PROCESSADOS
from .dados import ESTATISTICAS, preparar_dados
from .hibrido import combinar
from .processar import PASTA, assinatura, valido

METODOS = ("Pearson", "Spearman", "Informação mútua", "Random Forest", "LASSO")
DESTINO = PROCESSADOS / "avaliacao"


def metricas(y, estimado):
    erro = y - estimado
    total = np.sum((y - y.mean()) ** 2)
    return dict(mae=float(np.mean(abs(erro))), rmse=float(np.sqrt(np.mean(erro**2))),
                r2=float(1 - (erro @ erro) / total) if total > 0 and len(y) > 1 else None)


def avaliar(a, metodos):
    if a.x_treino.index.max() >= a.x_avaliacao.index.min():
        raise ValueError("Corte temporal inválido")
    ranking = combinar(metodos, METODOS)
    nomes = [r["var"] for r in ranking["linhas"][:3]]
    if len(nomes) != 3:
        raise ValueError("Sem três preditores no consenso")
    colunas = ["media_" + nome for nome in nomes]
    x = a.x_treino[colunas].to_numpy()
    centro = x.mean(axis=0)
    media = a.y_treino.mean()
    beta, _, posto, _ = np.linalg.lstsq(x - centro, a.y_treino - media, rcond=None)
    if posto < 3:
        raise ValueError("Regressão sem posto completo")
    previsao = media + (a.x_avaliacao[colunas].to_numpy() - centro) @ beta
    referencia = a.x_avaliacao["media_" + a.y_treino.name].to_numpy()
    y = a.y_avaliacao.to_numpy()
    q1, q3 = a.x_treino.quantile(.25), a.x_treino.quantile(.75)
    margem = 1.5 * (q3 - q1)
    extremos = ((a.x_treino < q1 - margem) | (a.x_treino > q3 + margem)).sum()
    return dict(n=len(y), nomes=nomes, ativos=ranking["ativos"], modelo=metricas(y, previsao),
                referencia=metricas(y, referencia), inicio=str(a.y_avaliacao.index[0].date()),
                fim=str(a.y_avaliacao.index[-1].date()),
                extremos={c[6:]: int(n) for c, n in extremos.items() if n},
                assimetricas=[c[6:] for c, v in a.x_treino.skew().items() if abs(v) >= 1],
                poucas=[c[6:] for c, v in a.x_treino.nunique().items() if v <= 3])


def verificar_estabilidade(metodos):
    for bloco in metodos.values():
        e = bloco["estabilidade"]
        grupos = [{c for c, pos in e["posicoes"].items() if pos[i] and pos[i] <= e["top"]}
                  for i in range(len(e["treinos"]))]
        indices = [len(x & y) / len(x | y) for x, y in combinations(grupos, 2) if x and y]
        j = np.mean(indices) if indices else None
        status = "inviável" if j is None else "instável" if j < .5 else "sobreposição ≥ 50%"
        if j != e["jaccard"] or status != e["status"]:
            raise ValueError("Estabilidade inconsistente")


def main():
    df = pd.read_csv(ORIGINAL)
    chave, _ = assinatura()
    DESTINO.mkdir(exist_ok=True)
    for equipe, codigo in df.groupby("TEAM_NAME").Team_ID.first().items():
        resultados = {}
        for alvo in ESTATISTICAS:
            arq = PASTA / f"{codigo}-{alvo}.json.gz"
            if not valido(arq, equipe, alvo, chave):
                raise ValueError(f"Regenerar {arq}")
            bruto = arq.read_bytes()
            d = json.loads(gzip.decompress(bruto))
            verificar_estabilidade(d["metodos"])
            a = preparar_dados(df, equipe, alvo)
            resultado = avaliar(a, d["metodos"])
            resultado["origem"] = sha256(bruto).hexdigest()
            resultados[alvo] = resultado
        destino = DESTINO / f"{codigo}.json.gz"
        temp = destino.with_suffix(".tmp")
        temp.write_bytes(gzip.compress(json.dumps(resultados, allow_nan=False).encode(), mtime=0))
        temp.replace(destino)
        print(equipe, len(resultados), flush=True)


if __name__ == "__main__":
    main()
