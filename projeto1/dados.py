"""Entrada de dados e nomes de exibição do relatório exploratório."""
import pandas as pd

from compartilhado.caminhos import ORIGINAL, PROCESSADOS

variaveis = {
    "PTS": "Pontos",
    "REB": "Rebotes totais",
    "AST": "Assistências",
    "STL": "Roubos de bola",
    "BLK": "Bloqueios",
    "PF": "Faltas pessoais",
    "FG3M": "Cestas de 3 convertidas"
}

# Correspondência de nomes da base tratada
nomes_variaveis_tratadas = {
    "pontos": "Pontos",
    "rebotes_totais": "Rebotes totais",
    "assistencias": "Assistências",
    "roubos_bola": "Roubos de bola",
    "bloqueios": "Bloqueios",
    "faltas_pessoais": "Faltas pessoais",
    "cestas_3_convertidas": "Cestas de 3 convertidas"
}

arquivos_outliers = {
    "IQR": "outliers_iqr.csv",
    "Z-score": "outliers_zscore.csv",
    "Grubbs": "outliers_grubbs.csv",
    "ECOD": "outliers_ecod.csv",
    "K-NN": "outliers_knn.csv",
    "DBSCAN": "outliers_dbscan.csv",
    "LOF": "outliers_lof.csv"
}


def carregar_partidas():
    df = pd.read_csv(
        ORIGINAL,
        dtype={
            "Game_ID": "string",
            "Team_ID": "string"
        }
    )

    # Conversão de datas
    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="coerce"
    )
    return df


def identificar_times(df):
    return (
        df[["TEAM_NAME", "Team_ID"]]
        .drop_duplicates(subset=["TEAM_NAME"])
        .set_index("TEAM_NAME")["Team_ID"]
        .astype(str)
        .to_dict()
    )


def carregar_outliers():
    resultados_outliers = {}

    for metodo, arquivo in arquivos_outliers.items():

        caminho = PROCESSADOS / arquivo

        if caminho.exists():
            resultados_outliers[metodo] = pd.read_csv(
                caminho,
                dtype={"id_partida": "string"}
            )
    return resultados_outliers
