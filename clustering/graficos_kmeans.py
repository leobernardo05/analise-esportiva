"""Gráficos de partidas para a página de K-Means."""
import numpy as np
import pandas as pd

from compartilhado.graficos import plt
from .visualizacoes import png
from .configuracao import VARIAVEIS_KMEANS as VARIAVEIS


def grafico(fig):
    return png(fig, dpi=115)


def desenhar(atr, perf, comparacao, variavel, k):
    saida = {}
    grupos = sorted(atr["cluster"].unique())
    cores = plt.get_cmap("tab10")

    # 1: scatter - projecao em 2 variaveis, agrupamento real 7D
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, g in enumerate(grupos):
        sub = atr[atr["cluster"] == g]
        ax.scatter(sub["pontos"], sub["assistencias"], s=20, alpha=.7,
                   color=cores(i), label=f"Grupo {g}")
    ax.set(title="Dispersão: pontos × assistências", xlabel="Pontos por partida",
           ylabel="Assistências por partida")
    ax.legend(fontsize=8)
    fig.tight_layout()
    saida["scatter"] = grafico(fig)

    # 2: boxplot do indicador selecionado
    fig, ax = plt.subplots(figsize=(8.5, 4.1))
    dados = [atr.loc[atr["cluster"] == g, variavel].dropna().to_numpy() for g in grupos]
    ax.boxplot(dados, tick_labels=[f"Grupo {g}" for g in grupos], showmeans=True)
    ax.set(title=f"Boxplot por grupo — {VARIAVEIS[variavel]}",
           ylabel=f"{VARIAVEIS[variavel]} por partida")
    fig.tight_layout()
    saida["boxplot"] = grafico(fig)

    # 3: radar com escala min-max [0,1] para cada variável da equipe.
    cols = list(VARIAVEIS)
    minimos = atr[cols].min()
    intervalos = (atr[cols].max() - minimos).replace(0, 1)
    ang = np.linspace(0, 2 * np.pi, len(cols), endpoint=False)
    fig, ax = plt.subplots(figsize=(8.5, 5.4), subplot_kw={"projection": "polar"})
    for i, g in enumerate(grupos):
        linha = perf[perf["cluster"] == g].iloc[0]
        vs = ((linha[cols].astype(float) - minimos) / intervalos).to_numpy(dtype=float)
        ax.plot(np.r_[ang, ang[0]], np.r_[vs, vs[0]], label=f"Grupo {g}", color=cores(i))
        ax.fill(np.r_[ang, ang[0]], np.r_[vs, vs[0]], alpha=.09, color=cores(i))
    ax.set_xticks(ang)
    ax.set_xticklabels([VARIAVEIS[c] for c in cols], fontsize=8)
    ax.set(title="Radar — médias na escala visual 0 a 1", ylim=(0, 1))
    ax.legend(loc="upper left", bbox_to_anchor=(1.08, 1), fontsize=8)
    fig.tight_layout()
    saida["radar"] = grafico(fig)

    # 4: histogramas por cluster
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    for i, g in enumerate(grupos):
        vals = atr.loc[atr["cluster"] == g, variavel].dropna()
        ax.hist(vals, bins=12, alpha=.40, label=f"Grupo {g}", color=cores(i))
    ax.set(title=f"Histograma — {VARIAVEIS[variavel]}",
           xlabel=f"{VARIAVEIS[variavel]} por partida", ylabel="Frequência (partidas)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    saida["histograma"] = grafico(fig)

    # 5: evolução mensal na TEMPORADA mais recente disponível.
    validas = atr.copy()
    validas["data_partida"] = pd.to_datetime(validas["data_partida"], errors="coerce")
    validas = validas.dropna(subset=["data_partida"])
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    if not validas.empty:
        # Temporada NBA: outubro a setembro do ano seguinte.
        validas["inicio_temporada"] = np.where(validas["data_partida"].dt.month >= 10,
            validas["data_partida"].dt.year, validas["data_partida"].dt.year - 1)
        ultima = int(validas["inicio_temporada"].max())
        validas = validas[validas["inicio_temporada"] == ultima].copy()
        validas["mes"] = validas["data_partida"].dt.to_period("M").astype(str)
        linhas = validas.groupby(["mes", "cluster"]).size().unstack(fill_value=0)
        linhas = linhas.reindex(columns=grupos, fill_value=0)
        for i, g in enumerate(grupos):
            ax.plot(linhas.index, linhas[g], marker="o", label=f"Grupo {g}", color=cores(i))
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.legend(fontsize=8)
        ax.set_title(f"Frequência mensal por grupo — temporada {ultima}/{ultima + 1}")
    else:
        ax.text(.5, .5, "Datas de partida indisponíveis", ha="center", va="center",
                transform=ax.transAxes)
    ax.set(xlabel="Mês", ylabel="Quantidade de partidas")
    fig.tight_layout()
    saida["evolucao"] = grafico(fig)

    # 6: contagem por grupo
    contagens = atr.groupby("cluster").size().reindex(grupos)
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    ax.bar([str(g) for g in grupos], contagens, color=[cores(i) for i in range(len(grupos))])
    for i, n in enumerate(contagens):
        ax.text(i, n, str(int(n)), ha="center", va="bottom")
    ax.set(title="Quantidade de partidas em cada grupo", xlabel="Grupo", ylabel="Partidas")
    fig.tight_layout()
    saida["barras"] = grafico(fig)

    # 7: comparacao K=2,3,4 (silhouette e inercia, eixos separados)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    axs[0].bar(comparacao["k"].astype(str), comparacao["silhouette"], color="#2867a8")
    axs[0].set(title="Silhouette por K", xlabel="K (grupos)", ylabel="Silhouette Score")
    axs[1].plot(comparacao["k"], comparacao["inercia"], marker="o", color="#b85b22")
    axs[1].set(title="Inércia por K", xlabel="K (grupos)", ylabel="Soma de distâncias²")
    axs[1].set_xticks([2, 3, 4])
    fig.tight_layout()
    saida["comparacao"] = grafico(fig)
    return saida
