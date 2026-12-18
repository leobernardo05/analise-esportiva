"""Nomes exibidos e validação dos parâmetros comuns às três páginas."""
METODOS = ("K-Means", "Hierárquico", "DBSCAN", "GMM", "Espectral")
VARIAVEIS = {
    "pontos": "Pontos", "rebotes_totais": "Rebotes",
    "assistencias": "Assistências", "roubos_bola": "Roubos de bola",
    "bloqueios": "Bloqueios", "faltas_pessoais": "Faltas",
    "cestas_3_convertidas": "Cestas de três",
}

# A primeira página usa o rótulo curto original em gráficos e tabelas.
VARIAVEIS_KMEANS = {**VARIAVEIS, "cestas_3_convertidas": "Cestas de 3"}


def filtros(args):
    try:
        k = int(args.get("k", 3))
    except ValueError:
        k = 3
    variavel = args.get("variavel", "pontos")
    return (k if k in (2, 3, 4) else 3,
            variavel if variavel in VARIAVEIS else "pontos")
