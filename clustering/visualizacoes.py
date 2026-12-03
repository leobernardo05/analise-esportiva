"""Gráficos da comparação de clustering, usando apenas CSVs e Matplotlib."""
from base64 import b64encode
from io import BytesIO

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VARIAVEIS = {
    "pontos": "Pontos", "rebotes_totais": "Rebotes",
    "assistencias": "Assistências", "roubos_bola": "Roubos de bola",
    "bloqueios": "Bloqueios", "faltas_pessoais": "Faltas",
    "cestas_3_convertidas": "Cestas de três",
}


def png(fig):
    memoria = BytesIO()
    fig.savefig(memoria, dpi=105, format="png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return b64encode(memoria.getvalue()).decode("ascii")


def desenhar(atr, perfil, variavel, comparacao):
    """7 visualizações para o algoritmo/equipe/configuração selecionados."""
    graficos = {}
    grupos = sorted(int(i) for i in atr["cluster"].unique())
    paleta = plt.get_cmap("tab10")
    cor = {g: paleta(i % 10) for i, g in enumerate(grupos)}
    rotulo = lambda g: "Ruído" if g == -1 else f"Grupo {g}"
    nome_var = VARIAVEIS[variavel]

    # 1. Scatter: representa 2D os rótulos produzidos em 7 dimensões.
    fig, ax = plt.subplots(figsize=(7.7, 4.3))
    for g in grupos:
        amostra = atr.loc[atr.cluster == g]
        ax.scatter(amostra.pontos, amostra.assistencias, s=22, alpha=.70,
                   color=cor[g], label=rotulo(g))
    ax.set(title="Dispersão: pontos × assistências (projeção 2D)",
           xlabel="Pontos por partida", ylabel="Assistências por partida")
    ax.legend(fontsize=8)
    fig.tight_layout()
    graficos["scatter"] = png(fig)

    # 2. Boxplot por grupo.
    fig, ax = plt.subplots(figsize=(7.7, 4.2))
    valores = [atr.loc[atr.cluster == g, variavel].dropna().to_numpy() for g in grupos]
    ax.boxplot(valores, tick_labels=[rotulo(g) for g in grupos], showmeans=True)
    ax.set(title=f"Boxplot — {nome_var} por grupo", ylabel=f"{nome_var} por partida")
    fig.tight_layout()
    graficos["boxplot"] = png(fig)

    # 3. Radar: normalização apenas para apresentação, sem alterar o modelo.
    cols = list(VARIAVEIS)
    minimo = atr[cols].min()
    amplitude = (atr[cols].max() - minimo).replace(0, 1)
    angulos = np.linspace(0, 2*np.pi, len(cols), endpoint=False)
    fig, ax = plt.subplots(figsize=(7.7, 5), subplot_kw={"projection": "polar"})
    for g in grupos:
        linha = perfil.loc[perfil.cluster == g].iloc[0]
        vals = ((linha[cols].astype(float) - minimo) / amplitude).to_numpy(dtype=float)
        ax.plot(np.r_[angulos, angulos[0]], np.r_[vals, vals[0]],
                label=rotulo(g), color=cor[g])
        ax.fill(np.r_[angulos, angulos[0]], np.r_[vals, vals[0]],
                alpha=.09, color=cor[g])
    ax.set_xticks(angulos)
    ax.set_xticklabels(list(VARIAVEIS.values()), fontsize=8)
    ax.set(title="Perfil estatístico (escala visual 0–1)", ylim=(0, 1))
    ax.legend(loc="upper left", bbox_to_anchor=(1.05, 1.05), fontsize=8)
    fig.tight_layout()
    graficos["radar"] = png(fig)

    # 4. Histograma por grupo, mesmas bordas de classes.
    fig, ax = plt.subplots(figsize=(7.7, 4.2))
    serie = atr[variavel].dropna()
    bins = np.histogram_bin_edges(serie, bins=12)
    if np.unique(bins).size < 2:
        bins = 12
    for g in grupos:
        ax.hist(atr.loc[atr.cluster == g, variavel].dropna(), bins=bins,
                alpha=.45, color=cor[g], label=rotulo(g))
    ax.set(title=f"Histograma — {nome_var}", xlabel=f"{nome_var} por partida",
           ylabel="Quantidade de partidas")
    ax.legend(fontsize=8)
    fig.tight_layout()
    graficos["histograma"] = png(fig)

    # 5. Frequência mensal na temporada mais recente da base.
    temp = atr.copy()
    temp["data_partida"] = pd.to_datetime(temp["data_partida"], errors="coerce")
    temp = temp.dropna(subset=["data_partida"])
    fig, ax = plt.subplots(figsize=(7.7, 4.2))
    if len(temp):
        temp["temporada"] = np.where(temp.data_partida.dt.month >= 10,
                                      temp.data_partida.dt.year,
                                      temp.data_partida.dt.year - 1)
        ano = int(temp.temporada.max())
        temp = temp.loc[temp.temporada == ano].copy()
        temp["mes"] = temp.data_partida.dt.to_period("M").astype(str)
        tabela = temp.groupby(["mes", "cluster"]).size().unstack(fill_value=0)
        for g in grupos:
            ax.plot(tabela.index, tabela[g] if g in tabela else np.zeros(len(tabela)),
                    marker="o", color=cor[g], label=rotulo(g))
        ax.set_title(f"Evolução mensal da frequência — {ano}/{ano+1}")
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    else:
        ax.text(.5, .5, "Datas indisponíveis", ha="center", va="center",
                transform=ax.transAxes)
    ax.set(xlabel="Mês", ylabel="Quantidade de partidas")
    fig.tight_layout()
    graficos["temporal"] = png(fig)

    # 6. Quantidade de jogos por cluster, com ruído separado.
    fig, ax = plt.subplots(figsize=(7.7, 3.5))
    contagens = atr.groupby("cluster").size().reindex(grupos, fill_value=0)
    ax.bar([rotulo(g) for g in grupos], contagens.values, color=[cor[g] for g in grupos])
    for i, n in enumerate(contagens.values):
        ax.text(i, n, str(int(n)), ha="center", va="bottom", fontsize=9)
    ax.set(title="Partidas por grupo", ylabel="Partidas", xlabel="Cluster")
    fig.tight_layout()
    graficos["contagem"] = png(fig)

    # 7. Comparação dos cinco algoritmos por Silhouette e configuração.
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    nomes = ["K-Means", "Hierárquico", "GMM", "Espectral"]
    for i, mod in enumerate(nomes):
        subset = comparacao.loc[(comparacao.modelo == mod) &
                               (comparacao.k.isin([2, 3, 4]))].sort_values("k")
        if len(subset):
            ax.plot(subset.k, subset.silhouette, marker="o", label=mod,
                    color=plt.get_cmap("tab10")(i))
    db = comparacao.loc[comparacao.modelo == "DBSCAN", "silhouette"].dropna()
    if len(db):
        ax.axhline(float(db.iloc[0]), linestyle="--", alpha=.7,
                   label="DBSCAN (eps fixo)", color="#777777")
    ax.set(title="Comparação de Silhouette entre algoritmos",
           xlabel="K (não se aplica ao DBSCAN)", ylabel="Silhouette Score")
    ax.set_xticks([2, 3, 4])
    ax.legend(fontsize=8)
    fig.tight_layout()
    graficos["comparacao"] = png(fig)
    return graficos
