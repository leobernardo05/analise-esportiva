"""Análises descritivas dos resultados já processados."""
from math import isfinite

from .visualizacoes import VARIAVEIS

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
