"""Análises descritivas dos resultados já processados."""
from math import isfinite

import pandas as pd

from .configuracao import VARIAVEIS

OFENSIVAS = ("pontos", "assistencias", "cestas_3_convertidas")
DESTAQUES = (*OFENSIVAS, "rebotes_totais", "faltas_pessoais")
LIMITE_INTERMEDIARIO = 0.35
LIMITE_ATIPICO = 1.0


def perfis_descritivos(observacoes, perfis):
    """Compara médias de perfis à população da análise em desvios-padrão."""
    colunas = list(VARIAVEIS)
    base = observacoes[colunas]
    medias = base.mean()
    desvios = base.std(ddof=0).replace(0, float("nan"))
    validos = perfis.loc[perfis.cluster != -1].set_index("cluster").sort_index()
    diferencas = (validos[colunas] - medias).div(desvios)
    grupos = []
    for rotulo, linha in diferencas.iterrows():
        valores = linha.dropna()
        ordenados = valores.abs().sort_values(ascending=False)
        membros = observacoes.loc[observacoes.cluster == rotulo]
        grupos.append({
            "rotulo": int(rotulo),
            "quantidade": len(membros),
            "diferencas": [{
                "nome": VARIAVEIS[coluna],
                "media": validos.at[rotulo, coluna],
                "referencia": medias[coluna],
                "delta": valores[coluna],
            } for coluna in ordenados.head(3).index],
            "maior_desvio": float(ordenados.iloc[0]) if len(valores) == len(colunas) else None,
            "intermediario": len(validos) > 1 and len(valores) == len(colunas)
            and ordenados.max() < LIMITE_INTERMEDIARIO,
            "atipico": (ordenados >= LIMITE_ATIPICO).any(),
            "ofensivo": len(validos) > 1 and linha[list(OFENSIVAS)].gt(1e-12).all(),
            "indicadores_defensivos": linha[["roubos_bola", "bloqueios"]].ge(
                LIMITE_INTERMEDIARIO
            ).all(),
        })

    maximos = []
    for coluna in DESTAQUES:
        valores = validos[coluna].dropna()
        if valores.empty:
            continue
        maior = valores.max()
        maximos.append({
            "nome": VARIAVEIS[coluna], "media": maior,
            "grupos": ", ".join(str(int(rotulo)) for rotulo in valores.index[valores == maior]),
        })
    return grupos, maximos


def questoes_equipes(dados, perfis, grupos, silhouette):
    """Usa uma observação por equipe em todas as comparações globais."""
    colunas = ["pontos", "assistencias"]
    pares = dados[colunas].dropna()
    pearson = pares.corr().at["pontos", "assistencias"]
    magnitude = None
    direcao = None
    if isfinite(pearson):
        absoluto = abs(pearson)
        magnitude = "fraca" if absoluto < 0.30 else "moderada" if absoluto < 0.70 else "forte"
        direcao = "positiva" if pearson > 0 else "negativa" if pearson < 0 else None

    medias = dados[list(VARIAVEIS)].mean()
    acima = dados[colunas].gt(medias[colunas]).all(axis=1)
    exemplos = dados.loc[acima].sort_values(
        ["pontos", "assistencias"], ascending=False
    ).head(3)
    pontos = medias["pontos"]
    rebotes = medias["rebotes_totais"]
    contrastes = dados.loc[dados.rebotes_totais.gt(rebotes) & dados.pontos.lt(pontos)]
    validos = perfis.set_index("cluster")

    for grupo in grupos:
        rotulo = grupo["rotulo"]
        grupo["equipes"] = sorted(dados.loc[dados.cluster == rotulo, "nome_time"])
        grupo["producao"] = [validos.at[rotulo, coluna] for coluna in OFENSIVAS]

    comparaveis = [grupo for grupo in grupos if grupo["maior_desvio"] is not None]
    mais_proximos = []
    if len(comparaveis) > 1:
        menor_desvio = min(grupo["maior_desvio"] for grupo in comparaveis)
        mais_proximos = [grupo for grupo in comparaveis if grupo["maior_desvio"] == menor_desvio]

    return {
        "grupos": grupos,
        "mais_proximos": mais_proximos,
        "intermediarios": [grupo for grupo in grupos if grupo["intermediario"]],
        "ruido": sorted(dados.loc[dados.cluster == -1, "nome_time"]),
        "ofensivos": [grupo for grupo in grupos if grupo["ofensivo"]],
        "referencia_ofensiva": [medias[coluna] for coluna in OFENSIVAS],
        "pearson": pearson if isfinite(pearson) else None,
        "magnitude": magnitude, "direcao": direcao, "n_pares": len(pares),
        "exemplos": exemplos.to_dict("records"),
        "referencia_pontos": pontos, "referencia_rebotes": rebotes,
        "contrastes": contrastes.sort_values("rebotes_totais", ascending=False).to_dict("records"),
        "silhouette": silhouette if isfinite(silhouette) else None,
    }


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
            "Nenhuma configuração apresentou dois grupos válidos "
            "e Silhouette calculável.",
            "A escolha exige outros critérios além da Silhouette."
        ]

    melhor = validas.iloc[0]
    nome = str(melhor["modelo"])
    valor = float(melhor["silhouette"])
    config = str(melhor["configuracao"])

    textos = [
        f"Maior Silhouette observado: {nome}, {config}, "
        f"com {valor:.4f}. Esse resultado identifica a maior "
        "pontuação entre as configurações avaliadas. A interpretação é "
        "descritiva."
    ]

    if len(validas) > 1:
        segunda = validas.iloc[1]
        diferenca = valor - float(segunda["silhouette"])
        textos.append(
            f"A segunda configuração foi {segunda['modelo']}, "
            f"{segunda['configuracao']}, com "
            f"{float(segunda['silhouette']):.4f}. "
            f"A diferença entre as duas pontuações foi "
            f"{diferenca:.4f}. "
            "Considere também os perfis, os tamanhos dos grupos e a cobertura."
        )

    atual = tabela.loc[
        (tabela["modelo"] == modelo) & (tabela["k"] == k)
    ]

    if not atual.empty:
        linha = atual.iloc[0]
        pontuacao = linha["silhouette"]

        if pd.notna(pontuacao):
            textos.append(
                f"Configuração selecionada: {modelo}, "
                f"{linha['configuracao']}, "
                f"Silhouette {float(pontuacao):.4f}. "
                f"Diferença para o maior valor: "
                f"{valor - float(pontuacao):.4f}."
            )
        else:
            textos.append(
                f"Configuração selecionada: {modelo}. "
                "Silhouette indisponível nesta configuração. São necessários "
                "pelo menos dois grupos válidos."
            )

    dbscan = tabela.loc[tabela["modelo"] == "DBSCAN"]
    if not dbscan.empty:
        db = dbscan.iloc[0]
        n_grupos = int(db["grupos"]) if pd.notna(db["grupos"]) else 0
        ruido = int(db["ruido"]) if pd.notna(db["ruido"]) else 0

        if n_grupos < 2:
            textos.append(
                f"DBSCAN identificou {n_grupos} grupo(s) e "
                f"{ruido} observação(ões) como ruído. "
                "Essa configuração não permite avaliar "
                "a separação entre múltiplos grupos."
            )
        else:
            textos.append(
                f"DBSCAN identificou {n_grupos} grupos e "
                f"{ruido} observações como ruído. "
                "Seu Silhouette desconsidera as observações "
                "classificadas como ruído. "
                "A cobertura deve acompanhar a comparação."
            )

    textos.append(
        "Silhouette mede coesão e separação no espaço das sete "
        "variáveis padronizadas. Sua interpretação exige considerar "
        "o conjunto de observações avaliadas. "
        "A escolha final também requer perfis interpretáveis "
        "e exame da estabilidade dos agrupamentos."
    )

    return textos
