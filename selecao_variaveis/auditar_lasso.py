"""Experimento offline. Nunca altera a grade nem as classificações oficiais."""
import gzip
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler

from compartilhado.caminhos import ORIGINAL, PROCESSADOS
from .dados import preparar_dados
from .metodos.base_ml import divisoes, janela
from .arquivos import PASTA, carregar, conferir
from .processar import PRINCIPAIS


def alpha_max(z, y):
    return float(np.max(np.abs(z.T @ (y - y.mean()))) / len(y))


def comparar(a, parametros, relativa):
    """Em cada dobra, ajustar escala e limite de penalização só no prefixo."""
    grade = np.geomspace(1, .001, 22) if relativa else parametros["grade"]
    perdas = [[] for _ in grade]
    iteracoes = []
    for i, j in divisoes(len(a.y_treino)):
        d = janela(a, i, j)
        escala = StandardScaler().fit(d.x_treino)
        z = escala.transform(d.x_treino)
        teste = escala.transform(d.x_avaliacao)
        y = d.y_treino.to_numpy()
        limite = alpha_max(z, y) if relativa else 1
        for k, valor in enumerate(grade):
            modelo = Lasso(alpha=valor * limite, tol=parametros["tol"],
                           max_iter=parametros["max_iter"])
            with warnings.catch_warnings(record=True) as avisos:
                warnings.simplefilter("always", ConvergenceWarning)
                modelo.fit(z, y)
            iteracoes.append(modelo.n_iter_)
            falhou = any(issubclass(w.category, ConvergenceWarning) for w in avisos)
            erro = modelo.predict(teste) - d.y_avaliacao.to_numpy()
            perdas[k].append(np.inf if falhou else np.mean(erro**2))
    medias = np.mean(perdas, axis=1)
    k = min(range(len(grade)), key=lambda i: (medias[i], -grade[i]))
    if not np.isfinite(medias[k]):
        raise ValueError("Sem candidato válido")
    z = StandardScaler().fit_transform(a.x_treino)
    y = a.y_treino.to_numpy()
    limite = alpha_max(z, y)
    alpha = grade[k] * (limite if relativa else 1)
    modelo = Lasso(alpha=alpha, tol=parametros["tol"], max_iter=parametros["max_iter"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        modelo.fit(z, y)
    return dict(alpha=float(alpha), limite=limite, eqm=float(medias[k]),
                ativos=int(np.sum(abs(modelo.coef_) > 1e-10)),
                falhas=int(np.sum(~np.isfinite(medias))), iteracoes=int(max(iteracoes)),
                empates=int(np.sum(medias == medias[k])),
                eqms=[float(v) if np.isfinite(v) else None for v in medias])


def main():
    df = pd.read_csv(ORIGINAL)
    saida = {}
    for time, codigo in df.groupby("TEAM_NAME").Team_ID.first().items():
        itens = carregar(PASTA / f"{codigo}.json.gz", time)
        for alvo in PRINCIPAIS:
            chave = f"{codigo}-{alvo}"
            d, _ = conferir(itens[alvo], time, alvo)
            parametros = d["metodos"]["LASSO"]["parametros"]
            a = preparar_dados(df, time, alvo)
            fixa = comparar(a, parametros, False)
            if fixa["alpha"] != parametros["alpha"]:
                raise ValueError(f"Seleção oficial não reproduzida em {chave}")
            saida[chave] = dict(fixa=fixa, relativa=comparar(a, parametros, True))
        print(time, len(saida), flush=True)
    arquivo = PROCESSADOS / "auditoria_lasso.json.gz"
    arquivo.write_bytes(gzip.compress(json.dumps(saida, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
