"""Gráficos do relatório exploratório."""
import numpy as np
from scipy.stats import gaussian_kde

from compartilhado.graficos import plt, serializar_png


def imagem_em_memoria(fig):
    return serializar_png(fig, dpi=120)


def histograma(dados_time, variavel, nome_variavel, time_selecionado):
    valores_histograma = dados_time[variavel].dropna().to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5))
    _, limites, _ = ax.hist(
        valores_histograma, bins=10, color="#4285D4",
        edgecolor="white", alpha=0.75, label="Frequência observada"
    )
    if len(valores_histograma) >= 3 and np.unique(valores_histograma).size > 1:
        kde = gaussian_kde(valores_histograma, bw_method="scott")
        x = np.linspace(limites[0], limites[-1], 300)
        largura = limites[1] - limites[0]
        ax.plot(x, kde(x) * len(valores_histograma) * largura,
                color="#F97316", linewidth=2.5, label="KDE")
    ax.set_title(f"Distribuição de {nome_variavel} - {time_selecionado}")
    ax.set_xlabel(nome_variavel)
    ax.set_ylabel("Frequência de partidas")
    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    grafico_histograma = imagem_em_memoria(fig)
    plt.close(fig)
    return grafico_histograma


def boxplot(dados_time, variavel, nome_variavel, time_selecionado):
    valores_boxplot = dados_time[variavel].dropna()

    fig, ax = plt.subplots(figsize=(10, 4.5))

    ax.boxplot(
        valores_boxplot,
        vert=False,
        patch_artist=True,
        showmeans=True,
        whis=1.5,
        boxprops={
            "facecolor": "#93C5FD",
            "edgecolor": "#2563EB",
            "linewidth": 1.5
        },
        medianprops={
            "color": "#1D4ED8",
            "linewidth": 2
        },
        meanprops={
            "marker": "D",
            "markerfacecolor": "#F97316",
            "markeredgecolor": "#F97316",
            "markersize": 7
        },
        whiskerprops={
            "color": "#2563EB",
            "linewidth": 1.4
        },
        capprops={
            "color": "#2563EB",
            "linewidth": 1.4
        },
        flierprops={
            "marker": "o",
            "markerfacecolor": "#DC2626",
            "markeredgecolor": "#DC2626",
            "markersize": 5,
            "alpha": 0.9
        }
    )

    ax.set_title(
        f"Boxplot de {nome_variavel} - {time_selecionado}",
        fontsize=14
    )

    ax.set_xlabel(nome_variavel)
    ax.set_yticks([])
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()

    grafico_boxplot = imagem_em_memoria(fig)
    plt.close(fig)
    return grafico_boxplot


def barras_comparativas(medias_times, nome_variavel, time_selecionado):
    cores = [
        "#E65B3A" if nome == time_selecionado
        else "#94A3B8"
        for nome in medias_times.index
    ]

    # Altura proporcional ao número de equipes
    altura = max(6, len(medias_times) * 0.35)

    fig, ax = plt.subplots(figsize=(11, altura))

    barras = ax.barh(
        medias_times.index,
        medias_times.values,
        color=cores
    )

    # Mostra o valor médio ao lado de cada barra
    ax.bar_label(
        barras,
        fmt="%.2f",
        padding=4,
        fontsize=8
    )

    ax.set_title(
        f"Média de {nome_variavel} por equipe",
        fontsize=14
    )

    ax.set_xlabel(
        f"Média de {nome_variavel} por partida"
    )

    ax.set_ylabel("Equipe")

    ax.set_xlim(
        0,
        max(1, medias_times.max() * 1.15)
    )

    ax.grid(
        axis="x",
        alpha=0.2
    )

    ax.set_axisbelow(True)

    fig.tight_layout()

    grafico_barras = imagem_em_memoria(fig)
    plt.close(fig)
    return grafico_barras
