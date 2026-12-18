"""Leitura dos resultados offline. Nenhum modelo é treinado aqui."""
import pandas as pd

from compartilhado.caminhos import PROCESSADOS

DIRETORIO = PROCESSADOS / "clustering"
DADOS = PROCESSADOS / "dados_tratados.csv"
KMEANS = ("atribuicoes_kmeans.csv", "perfis_kmeans.csv", "comparacao_kmeans.csv")
EQUIPES = ("equipes_atribuicoes.csv", "equipes_perfis.csv", "equipes_metricas.csv")


class ResultadosAusentes(FileNotFoundError):
    """Faltam arquivos de resultados do processamento de equipes."""


def carregar_kmeans():
    arquivos = [DIRETORIO / nome for nome in KMEANS]
    if not all(a.exists() for a in arquivos):
        raise FileNotFoundError("Resultados de K-Means ausentes")
    return (pd.read_csv(arquivos[0], dtype={"id_partida": "string"}),
            pd.read_csv(arquivos[1]), pd.read_csv(arquivos[2]))


def carregar_equipes():
    caminhos = [DIRETORIO / nome for nome in EQUIPES]
    if not all(x.is_file() for x in caminhos):
        raise ResultadosAusentes("Resultados das equipes ausentes")
    return tuple(pd.read_csv(x) for x in caminhos)


def carregar_jogos(variavel):
    jogos = pd.read_csv(DADOS, usecols=["nome_time", "data_partida", variavel])
    jogos[variavel] = pd.to_numeric(jogos[variavel], errors="coerce")
    return jogos


def carregar_dados():
    """Combina os cinco modelos de partidas para a página comparativa."""
    nomes = ("atribuicoes_modelos.csv", "perfis_modelos.csv", "metricas_modelos.csv", *KMEANS)
    caminhos = [DIRETORIO / nome for nome in nomes]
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
