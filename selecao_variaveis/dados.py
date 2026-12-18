"""Previsão de um jogo por vez, para uma equipe em uma temporada."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


ESTATISTICAS = tuple(
    "FGM FGA FG_PCT FG3M FG3A FG3_PCT FTM FTA FT_PCT OREB DREB REB "
    "AST STL BLK TOV PF PTS".split()
)
FONTES = (*ESTATISTICAS, "WL")
CHAVES = ["Team_ID", "Game_ID", "GAME_DATE"]
EXCLUSOES = {
    **dict.fromkeys(CHAVES + ["TEAM_NAME"], "Identificação ou ordenação"),
    "MATCHUP": "Texto de confronto sem codificação",
    **dict.fromkeys(["W", "L", "W_PCT"], "Acumulado inclui o jogo atual"),
    "MIN": "Duração realizada, afetada por prorrogações",
    **dict.fromkeys(FONTES, "Resultado do próprio jogo"),
}


@dataclass
class Amostras:
    x_treino: pd.DataFrame
    y_treino: pd.Series
    x_avaliacao: pd.DataFrame
    y_avaliacao: pd.Series
    excluidas: dict[str, str]
    medianas: pd.Series
    equipe: str = ""
    historicos_treino: pd.DataFrame | None = None


def ordenar_jogos(dados):
    """Rejeita ambiguidades de ordem em vez de inferir horários pelo ID."""
    jogos = dados.copy()
    jogos["GAME_DATE"] = pd.to_datetime(jogos["GAME_DATE"], errors="raise").dt.normalize()
    if jogos[CHAVES].isna().any().any():
        raise ValueError("Chave ou data ausente")
    for chave in ("Game_ID", "GAME_DATE"):
        if jogos.duplicated(["Team_ID", chave]).any():
            raise ValueError(f"{chave} duplicado para a equipe")
    return jogos.sort_values(["GAME_DATE", "Team_ID"]).reset_index(drop=True)


def selecionar_equipe(dados, equipe, alvo):
    if alvo not in ESTATISTICAS:
        raise ValueError("Alvo fora das estatísticas de partida")
    jogos = dados.loc[dados["TEAM_NAME"].eq(equipe)]
    if jogos.empty or jogos["Team_ID"].nunique() != 1:
        raise ValueError("Equipe ausente ou ambígua")
    return ordenar_jogos(jogos)


def historicos(dados, janela=5):
    """Cada linha contém somente médias dos jogos anteriores da equipe."""
    if not isinstance(janela, int) or janela < 1:
        raise ValueError("Janela deve ser um inteiro positivo")
    jogos = ordenar_jogos(dados)
    valores = jogos[list(FONTES)].apply(pd.to_numeric, errors="raise")
    valores = valores.replace([np.inf, -np.inf], np.nan)
    medias = valores.groupby(jogos["Team_ID"]).transform(
        lambda serie: serie.shift(1).rolling(janela, min_periods=janela).mean()
    )
    return jogos[CHAVES].join(medias.add_prefix("media_"))


def separar_temporal(base, fracao=0.8, minimo_treino=20, minimo_avaliacao=5):
    """Base de uma equipe, indexada por data."""
    if not isinstance(base.index, pd.DatetimeIndex) or base.index.hasnans:
        raise ValueError("Índice de datas inválido")
    if not base.index.is_unique or not base.index.is_monotonic_increasing:
        raise ValueError("Datas devem ser únicas e crescentes")
    if not 0 < fracao < 1 or min(minimo_treino, minimo_avaliacao) < 1:
        raise ValueError("Parâmetros de divisão inválidos")
    corte = int(len(base) * fracao)
    if corte < minimo_treino or len(base) - corte < minimo_avaliacao:
        raise ValueError("Dados insuficientes para treino e avaliação")
    return base.iloc[:corte].copy(), base.iloc[corte:].copy()


def identificar_inadequadas(treino, alvo):
    motivos = EXCLUSOES.copy()
    for nome in treino:
        if nome not in {"media_" + fonte for fonte in FONTES}:
            motivos.setdefault(nome, "Fora da lista de históricos permitidos")
        elif treino[nome].isna().all():
            motivos[nome] = "Sem observações no treino"
        elif treino[nome].nunique() <= 1:
            motivos[nome] = "Constante no treino"

    # Preserva o histórico do alvo ao quebrar identidades lineares.
    for grupo in (("PTS", "FGM", "FG3M", "FTM"), ("REB", "OREB", "DREB")):
        nomes = ["media_" + item for item in grupo]
        if all(n in treino and n not in motivos for n in nomes):
            remover = nomes[1] if alvo == grupo[0] else nomes[0]
            motivos[remover] = "Redundância estrutural entre " + ", ".join(nomes)
    return motivos


def tratar_ausencias(treino, avaliacao):
    medianas = treino.median()
    if medianas.isna().any():
        raise ValueError("Histórico sem mediana no treino")
    return treino.fillna(medianas), avaliacao.fillna(medianas), medianas


def preparar_dados(dados, equipe, alvo, janela=5, fracao=0.8,
                   minimo_treino=20, minimo_avaliacao=5):
    jogos = selecionar_equipe(dados, equipe, alvo)
    base = historicos(jogos, janela).drop(columns=["Team_ID", "Game_ID"])
    base[alvo] = pd.to_numeric(jogos[alvo]).replace([np.inf, -np.inf], np.nan)
    base = base.set_index("GAME_DATE").iloc[janela:].dropna(subset=[alvo])
    treino, avaliacao = separar_temporal(base, fracao, minimo_treino, minimo_avaliacao)
    y_treino, y_avaliacao = treino.pop(alvo), avaliacao.pop(alvo)
    if y_treino.nunique() < 2:
        raise ValueError("Alvo constante no treino")
    motivos = identificar_inadequadas(treino, alvo)
    colunas = [nome for nome in treino if nome not in motivos]
    if not colunas:
        raise ValueError("Sem históricos utilizáveis no treino")
    x, teste, medianas = tratar_ausencias(treino[colunas], avaliacao[colunas])
    return Amostras(x, y_treino, teste, y_avaliacao, motivos, medianas, equipe, treino)
