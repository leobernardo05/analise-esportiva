"""Dashboard de K-Means. Renderiza CSVs pré-calculados sem scikit-learn."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Blueprint, render_template, request

bp_clustering = Blueprint("clustering", __name__, template_folder="../templates")
RAIZ = Path(__file__).resolve().parents[1]
DIR = RAIZ / "data" / "processed" / "clustering"
VARIAVEIS = {
    "pontos": "Pontos", "rebotes_totais": "Rebotes", "assistencias": "Assistências",
    "roubos_bola": "Roubos de bola", "bloqueios": "Bloqueios", "faltas_pessoais": "Faltas",
    "cestas_3_convertidas": "Cestas de 3",
}


def grafico(fig):
    arq = BytesIO()
    fig.savefig(arq, format="png", dpi=115, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return b64encode(arq.getvalue()).decode("ascii")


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


@bp_clustering.route("/clustering")
def pagina_clustering():
    arquivos = [DIR / nome for nome in
                ("atribuicoes_kmeans.csv", "perfis_kmeans.csv", "comparacao_kmeans.csv")]
    if not all(a.exists() for a in arquivos):
        return render_template("clustering.html", erro=(
            "Os resultados do K-Means ainda não foram gerados. "
            "Execute localmente: python clustering/processar_kmeans.py; "
            "depois inclua os CSVs em data/processed/clustering/ no Git.")), 503
    todas = pd.read_csv(arquivos[0], dtype={"id_partida": "string"})
    perfis = pd.read_csv(arquivos[1])
    metricas = pd.read_csv(arquivos[2])
    times = sorted(todas["nome_time"].dropna().unique().tolist())
    if not times:
        return render_template("clustering.html", erro="Não há equipes com dados de clustering."), 503
    time = request.args.get("time", times[0])
    if time not in times:
        time = times[0]
    try:
        k = int(request.args.get("k", "3"))
    except ValueError:
        k = 3
    if k not in (2, 3, 4):
        k = 3
    variavel = request.args.get("variavel", "pontos")
    if variavel not in VARIAVEIS:
        variavel = "pontos"

    atr = todas[(todas["nome_time"] == time) & (todas["k"] == k)].copy()
    perfil = perfis[(perfis["nome_time"] == time) & (perfis["k"] == k)].copy()
    comp = metricas[metricas["nome_time"] == time].sort_values("k").copy()
    if atr.empty or perfil.empty or comp.empty:
        return render_template("clustering.html", erro="Resultados incompletos para o filtro escolhido."), 503
    figs = desenhar(atr, perfil, comp, variavel, k)
    tabela = perfil[["cluster", "qtd_partidas", *VARIAVEIS]].copy()
    tabela = tabela.rename(columns={"cluster": "Grupo", "qtd_partidas": "Partidas", **VARIAVEIS})
    tabela = tabela.round(2)
    comp_tabela = comp[["k", "silhouette", "inercia"]].round(4)
    melhork = int(comp.loc[comp["silhouette"].idxmax(), "k"]) if comp["silhouette"].notna().any() else None
    # Interpretacoes fundamentadas nas medias reais; nunca assumir perfil positivo/negativo sem olhar a tabela.
    interpretacoes = []
    for _, linha in perfil.sort_values("cluster").iterrows():
        g = int(linha["cluster"])
        mais_altas = []
        for c in VARIAVEIS:
            media_global = float(atr[c].mean())
            delta = (float(linha[c]) - media_global)
            if delta > 0:
                mais_altas.append((delta / (float(atr[c].std(ddof=0)) or 1), VARIAVEIS[c]))
        maiores = ", ".join(nome for _, nome in sorted(mais_altas, reverse=True)[:3])
        if not maiores:
            maiores = "sem destaque positivo evidente em relação à média da equipe"
        interpretacoes.append(f"Grupo {g}: {int(linha['qtd_partidas'])} partidas. "
                               f"Indicadores relativamente acima da média do time: {maiores}.")
    return render_template("clustering.html", erro=None, time=time, times=times, k=k,
                           variavel=variavel, variaveis=VARIAVEIS, graficos=figs,
                           perfis=tabela.to_html(index=False, classes="tabela", border=0),
                           metricas=comp_tabela.to_html(index=False, classes="tabela", border=0),
                           silhouette=float(comp.loc[comp["k"] == k, "silhouette"].iloc[0]),
                           inercia=float(comp.loc[comp["k"] == k, "inercia"].iloc[0]),
                           melhork=melhork, n_jogos=len(atr), interpretacoes=interpretacoes)
