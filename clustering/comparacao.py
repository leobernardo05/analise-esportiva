"""Página Flask do Projeto 2 / Parte 2; consulta resultados locais do clustering."""
from pathlib import Path

import pandas as pd
from flask import Blueprint, render_template, request

from .visualizacoes import VARIAVEIS, desenhar

bp_comparacao = Blueprint("comparacao_clustering", __name__)
DIRETORIO = Path(__file__).resolve().parents[1] / "data" / "processed" / "clustering"
METODOS = ("K-Means", "Hierárquico", "DBSCAN", "GMM", "Espectral")

TEORIA = {
    "K-Means": {
        "ideia": "Minimiza a soma das distâncias quadráticas das partidas a seus centroides.",
        "parametros": "K=2, 3 ou 4; inicialização k-means++; n_init=10; semente=42.",
        "matematica": "Inércia = soma ||xᵢ − μ(clusterᵢ)||².",
    },
    "Hierárquico": {
        "ideia": "Começa com grupos pequenos e os reúne progressivamente; o método Ward tenta minimizar o aumento da variância interna.",
        "parametros": "Agrupamento aglomerativo; ligação Ward; K=2, 3 ou 4.",
        "matematica": "Ward: escolha da fusão que menos aumenta a soma dos quadrados dentro dos grupos.",
    },
    "DBSCAN": {
        "ideia": "Procura regiões densas e trata pontos sem densidade suficiente como ruído (−1). Não requer escolher K.",
        "parametros": "eps=2.7; min_samples=5; distância euclidiana na escala padronizada.",
        "matematica": "Um ponto central tem ao menos min_samples observações, incluindo a própria, em raio eps.",
    },
    "GMM": {
        "ideia": "Supõe que os dados foram gerados por uma mistura de distribuições gaussianas e calcula probabilidades de associação.",
        "parametros": "K=2, 3 ou 4 componentes; covariância completa; n_init=3; reg_covar=1e-5.",
        "matematica": "p(x) = soma πₖ N(x | μₖ, Σₖ). A etiqueta final usa a componente de maior probabilidade.",
    },
    "Espectral": {
        "ideia": "Constrói um grafo de vizinhança e encontra grupos a partir de autovetores associados à matriz laplaciana.",
        "parametros": "K=2, 3 ou 4; afinidade por vizinhos próximos; até 10 vizinhos; semente=42.",
        "matematica": "O Laplaciano do grafo codifica relações entre partidas; os autovetores ajudam a separá-las.",
    },
}


def carregar_dados():
    caminhos = [DIRETORIO / n for n in ("atribuicoes_modelos.csv", "perfis_modelos.csv",
                                        "metricas_modelos.csv", "atribuicoes_kmeans.csv",
                                        "perfis_kmeans.csv", "comparacao_kmeans.csv")]
    faltantes = [c.name for c in caminhos if not c.is_file()]
    if faltantes:
        raise FileNotFoundError("Faltam CSVs do Projeto 2: " + ", ".join(faltantes) +
                                ". Execute processar_kmeans.py e processar_modelos.py localmente.")
    atrib, perf, metr, atrib_k, perf_k, metr_k = [pd.read_csv(c, dtype={"id_partida": "string"})
                                                 for c in caminhos]
    atrib_k["modelo"] = "K-Means"
    perf_k["modelo"] = "K-Means"
    metr_k["modelo"] = "K-Means"
    metr_k["grupos"] = metr_k.get("qtd_clusters_reais", metr_k["k"])
    metr_k["ruido"] = 0
    metr_k["partidas_silhouette"] = metr_k.get("silhouette_amostra", metr_k["qtd_partidas"])
    metr_k["configuracao"] = "K=" + metr_k["k"].astype(str)
    atrib = pd.concat([atrib, atrib_k], ignore_index=True)
    perf = pd.concat([perf, perf_k], ignore_index=True)
    metr = pd.concat([metr, metr_k], ignore_index=True)
    return atrib, perf, metr


@bp_comparacao.route("/clustering/comparar")
def pagina_comparativa():
    try:
        atribuicoes, perfis, metricas = carregar_dados()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        return render_template("comparacao.html", erro=str(exc)), 503

    equipes = sorted(atribuicoes["nome_time"].dropna().unique())
    if not equipes:
        return render_template("comparacao.html", erro="Sem equipes na base de clustering."), 503
    time = request.args.get("time", equipes[0])
    if time not in equipes:
        time = equipes[0]
    modelo = request.args.get("modelo", "Hierárquico")
    if modelo not in METODOS:
        modelo = "Hierárquico"
    try:
        k = int(request.args.get("k", 3))
    except ValueError:
        k = 3
    if k not in (2, 3, 4):
        k = 3
    k_escolhido = k
    if modelo == "DBSCAN":
        k = 0  # DBSCAN controla a densidade com eps/min_samples, não com K.
    variavel = request.args.get("variavel", "pontos")
    if variavel not in VARIAVEIS:
        variavel = "pontos"

    atr = atribuicoes.loc[(atribuicoes.nome_time == time) &
                          (atribuicoes.modelo == modelo) & (atribuicoes.k == k)].copy()
    perf = perfis.loc[(perfis.nome_time == time) &
                      (perfis.modelo == modelo) & (perfis.k == k)].copy()
    met = metricas.loc[(metricas.nome_time == time) &
                       (metricas.modelo == modelo) & (metricas.k == k)]
    resumo = metricas.loc[metricas.nome_time == time].copy()
    if atr.empty or perf.empty or met.empty:
        return render_template("comparacao.html", erro="Resultados ausentes para esses filtros."), 503

    sintese = sintetizar_comparacao(resumo, modelo, k)
    graficos = desenhar(atr, perf, variavel, resumo)
    quadro = perf[["cluster", "qtd_partidas", *VARIAVEIS]].copy()
    quadro["cluster"] = quadro["cluster"].map(lambda x: "Ruído" if x == -1 else f"Grupo {int(x)}")
    quadro = quadro.rename(columns={"cluster": "Grupo", "qtd_partidas": "Partidas", **VARIAVEIS})
    quadro = quadro.round(2)
    resumo = resumo[["modelo", "configuracao", "grupos", "ruido", "silhouette",
                     "partidas_silhouette"]].rename(columns={
        "modelo": "Algoritmo", "configuracao": "Configuração", "grupos": "Grupos",
        "ruido": "Ruídos", "silhouette": "Silhouette",
        "partidas_silhouette": "Amostra avaliada",
    }).round(3)
    destaques = []
    validos = perf.loc[perf.cluster != -1]
    for c, titulo in (("pontos", "pontos"), ("assistencias", "assistências"),
                      ("rebotes_totais", "rebotes"), ("cestas_3_convertidas", "cestas de três"),
                      ("faltas_pessoais", "faltas")):
        if len(validos):
            linha = validos.loc[validos[c].idxmax()]
            destaques.append(f"Maior média de {titulo}: grupo {int(linha.cluster)} "
                             f"({float(linha[c]):.2f} por partida).")
    silhouette = float(met.iloc[0].silhouette)
    return render_template("comparacao.html", erro=None, time=time, times=equipes,
                           modelo=modelo, metodos=METODOS, k=k_escolhido, variavel=variavel,
                           variaveis=VARIAVEIS, perfis=quadro.to_html(index=False, classes="tabela", border=0),
                           resumo=resumo.to_html(index=False, classes="tabela", border=0),
                           graficos=graficos, sintese=sintese, teoria=TEORIA[modelo], destaques=destaques,
                           n_partidas=len(atr), n_grupos=int(met.iloc[0].grupos),
                           n_ruidos=int(met.iloc[0].ruido), silhouette=silhouette)



def sintetizar_comparacao(metricas, modelo, k):
    """Compara configuracoes validas sem inferir superioridade estatistica."""
    tabela = metricas.copy()

    for coluna in ("silhouette", "grupos", "ruido", "k"):
        tabela[coluna] = pd.to_numeric(tabela[coluna], errors="coerce")

    validas = tabela.loc[
        tabela["silhouette"].notna()
        & (tabela["grupos"] >= 2)
    ].sort_values("silhouette", ascending=False)

    if validas.empty:
        return [
            "Nenhuma configuracao apresentou dois grupos validos "
            "e Silhouette calculavel.",
            "Nao e possivel escolher uma configuracao por essa metrica."
        ]

    melhor = validas.iloc[0]
    nome = str(melhor["modelo"])
    valor = float(melhor["silhouette"])
    config = str(melhor["configuracao"])

    textos = [
        f"Maior Silhouette observado: {nome}, {config}, "
        f"com {valor:.4f}. Esse resultado identifica a maior "
        "pontuacao entre as configuracoes avaliadas, nao "
        "comprova superioridade estatistica."
    ]

    if len(validas) > 1:
        segunda = validas.iloc[1]
        diferenca = valor - float(segunda["silhouette"])
        textos.append(
            f"A segunda configuracao foi {segunda['modelo']}, "
            f"{segunda['configuracao']}, com "
            f"{float(segunda['silhouette']):.4f}. "
            f"A diferenca entre as duas pontuacoes foi "
            f"{diferenca:.4f}. "
            + (
                "A proximidade recomenda cautela ao apontar "
                "um unico metodo preferencial."
                if diferenca < 0.02 else
                "A diferenca favorece a primeira configuracao "
                "nessa metrica, mas exige avaliacao de estabilidade "
                "e interpretabilidade."
            )
        )

    atual = tabela.loc[
        (tabela["modelo"] == modelo) & (tabela["k"] == k)
    ]

    if not atual.empty:
        linha = atual.iloc[0]
        pontuacao = linha["silhouette"]

        if pd.notna(pontuacao):
            textos.append(
                f"Configuracao selecionada: {modelo}, "
                f"{linha['configuracao']}, "
                f"Silhouette {float(pontuacao):.4f}. "
                f"Diferenca para o maior valor: "
                f"{valor - float(pontuacao):.4f}."
            )
        else:
            textos.append(
                f"Configuracao selecionada: {modelo}. "
                "Silhouette indisponivel porque nao existe "
                "uma separacao valida em pelo menos dois grupos."
            )

    dbscan = tabela.loc[tabela["modelo"] == "DBSCAN"]
    if not dbscan.empty:
        db = dbscan.iloc[0]
        n_grupos = int(db["grupos"]) if pd.notna(db["grupos"]) else 0
        ruido = int(db["ruido"]) if pd.notna(db["ruido"]) else 0

        if n_grupos < 2:
            textos.append(
                f"DBSCAN identificou {n_grupos} grupo(s) e "
                f"{ruido} observacao(oes) como ruido. "
                "Essa configuracao nao permite avaliar "
                "a separacao entre multiplos clusters."
            )
        else:
            textos.append(
                f"DBSCAN identificou {n_grupos} grupos e "
                f"{ruido} observacoes como ruido. "
                "Seu Silhouette desconsidera as observacoes "
                "classificadas como ruido, quando aplicavel; "
                "isso limita comparacoes diretas."
            )

    textos.append(
        "Silhouette mede coesao e separacao no espaco das sete "
        "variaveis padronizadas. Ele nao avalia diretamente "
        "qualidade esportiva, capacidade preditiva ou causalidade. "
        "A escolha final tambem requer perfis interpretaveis "
        "e exame da estabilidade dos agrupamentos."
    )

    return textos


