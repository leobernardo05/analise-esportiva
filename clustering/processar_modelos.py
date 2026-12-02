"""Projeto 2 - Parte 2: agrupamentos alternativos, calculados localmente.

Execute na raiz do repositório:
    python clustering/processar_modelos.py

Resultados em data/processed/clustering/*.csv. Não modifica a base original.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / "data" / "processed" / "dados_tratados.csv"
DESTINO = RAIZ / "data" / "processed" / "clustering"
COLUNAS = ["pontos", "rebotes_totais", "assistencias", "roubos_bola",
           "bloqueios", "faltas_pessoais", "cestas_3_convertidas"]


def executar_modelo(nome, k, X):
    """Retorna os clusters. Ruído do DBSCAN recebe rótulo -1."""
    if nome == "Hierárquico":
        modelo = AgglomerativeClustering(n_clusters=k, linkage="ward")
        return modelo.fit_predict(X)
    if nome == "DBSCAN":
        modelo = DBSCAN(eps=2.7, min_samples=5)
        return modelo.fit_predict(X)
    if nome == "GMM":
        modelo = GaussianMixture(n_components=k, covariance_type="full",
                                 reg_covar=1e-5, n_init=3, random_state=42)
        return modelo.fit_predict(X)
    if nome == "Espectral":
        # Grafo dos vizinhos mais próximos, com inicialização reproduzível.
        modelo = SpectralClustering(n_clusters=k, affinity="nearest_neighbors",
                                   n_neighbors=min(10, len(X) - 1),
                                   assign_labels="kmeans", n_init=10,
                                   random_state=42)
        return modelo.fit_predict(X)
    raise ValueError(f"Modelo desconhecido: {nome}")


def avaliar(X, rotulos, nome):
    """Silhouette somente quando há pelo menos 2 clusters não vazios.

    DBSCAN: ruídos (-1) são excluídos do cálculo. A comparação com outros
    modelos exige cautela, pois o conjunto avaliado pode não ser o mesmo.
    """
    valido = rotulos != -1 if nome == "DBSCAN" else np.ones(len(rotulos), dtype=bool)
    xs, ys = X[valido], rotulos[valido]
    q = len(np.unique(ys))
    if not (2 <= q < len(xs)):
        return np.nan, int(valido.sum())
    return float(silhouette_score(xs, ys, sample_size=min(1000, len(xs))
                                  if len(xs) > 1000 else None,
                                  random_state=42)), int(valido.sum())


def main():
    if not ORIGEM.exists():
        raise FileNotFoundError(f"Não encontrei {ORIGEM}. Rode python explorar.py")
    dados = pd.read_csv(ORIGEM, dtype={"id_partida": "string", "id_time": "string"})
    obrigatorias = ["nome_time", "id_partida", "data_partida", *COLUNAS]
    ausentes = sorted(set(obrigatorias) - set(dados.columns))
    if ausentes:
        raise ValueError(f"Colunas ausentes na base tratada: {ausentes}")
    dados[COLUNAS] = dados[COLUNAS].apply(pd.to_numeric, errors="coerce")
    dados["data_partida"] = pd.to_datetime(dados["data_partida"], errors="coerce")
    atribuicoes, perfis, metricas = [], [], []
    modelos = ("Hierárquico", "DBSCAN", "GMM", "Espectral")

    for time, parte in dados.groupby("nome_time", dropna=True):
        parte = parte.dropna(subset=COLUNAS).copy()
        if len(parte) < 5:
            print(f"IGNORADO {time}: menos de 5 partidas válidas")
            continue
        X = StandardScaler().fit_transform(parte[COLUNAS].to_numpy(dtype=float))
        for nome in modelos:
            for k in ((0,) if nome == "DBSCAN" else (2, 3, 4)):
                try:
                    with warnings.catch_warnings(record=True) as avisos:
                        warnings.simplefilter("always")
                        rotulos = np.asarray(executar_modelo(nome, k, X), dtype=int)
                    if avisos:
                        print(f"  AVISO {time} / {nome} K={k}: {str(avisos[0].message)[:110]}")
                except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                    print(f"  FALHA {time} / {nome} K={k}: {e}")
                    continue
                sil, n_avaliado = avaliar(X, rotulos, nome)
                n_ruido = int((rotulos == -1).sum())
                n_grupos = len(set(rotulos) - {-1})
                classificadas = parte[["nome_time", "id_partida", "data_partida", *COLUNAS]].copy()
                classificadas.insert(1, "modelo", nome)
                classificadas.insert(2, "k", k)
                classificadas["cluster"] = rotulos
                atribuicoes.append(classificadas)
                perfil = classificadas.groupby("cluster", as_index=False)[COLUNAS].mean()
                perfil.insert(0, "k", k)
                perfil.insert(0, "modelo", nome)
                perfil.insert(0, "nome_time", time)
                perfil["qtd_partidas"] = perfil["cluster"].map(classificadas.groupby("cluster").size()).astype(int)
                perfis.append(perfil)
                metricas.append(dict(nome_time=time, modelo=nome, k=k,
                                     qtd_partidas=len(parte), grupos=n_grupos,
                                     ruido=n_ruido, partidas_silhouette=n_avaliado,
                                     silhouette=sil,
                                     configuracao=("eps=2.7; min_samples=5" if nome == "DBSCAN"
                                                   else f"K={k}")))
        print(f"OK {time}: {len(parte)} partidas")

    if not atribuicoes:
        raise ValueError("Não foi possível calcular resultados para nenhuma equipe.")
    DESTINO.mkdir(parents=True, exist_ok=True)
    pd.concat(atribuicoes, ignore_index=True).to_csv(
        DESTINO / "atribuicoes_modelos.csv", index=False, encoding="utf-8")
    pd.concat(perfis, ignore_index=True).to_csv(
        DESTINO / "perfis_modelos.csv", index=False, encoding="utf-8")
    quadro = pd.DataFrame(metricas)
    quadro.to_csv(DESTINO / "metricas_modelos.csv", index=False, encoding="utf-8")
    print("\nRESUMO POR ALGORITMO (média de silhouettes válidas):")
    print(quadro.groupby("modelo")["silhouette"].mean().round(3).to_string())
    print("\nArquivos exportados para:", DESTINO)
    print("NOTA: DBSCAN usa eps=2.7 e min_samples=5; K não se aplica.")
    print("Silhouette do DBSCAN exclui ruído e pode ficar indefinida (<2 grupos).")


if __name__ == "__main__":
    main()
