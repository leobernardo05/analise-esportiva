"""Projeto 2, Parte 3: clustering de perfis de TODAS as equipes.

Execute na raiz: python clustering/processar_equipes.py
Entrada: data/processed/dados_tratados.csv
Saida: data/processed/clustering/equipes_*.csv
O modelo aprende a partir de UMA linha por equipe (medias das 7 estatisticas).
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / 'data' / 'processed' / 'dados_tratados.csv'
DESTINO = RAIZ / 'data' / 'processed' / 'clustering'
COLUNAS = ['pontos', 'rebotes_totais', 'assistencias', 'roubos_bola',
           'bloqueios', 'faltas_pessoais', 'cestas_3_convertidas']
KS = (2, 3, 4)


def silhouette_valida(X, labels, ignorar_ruido=False):
    mascara = labels != -1 if ignorar_ruido else np.ones(len(labels), dtype=bool)
    dados, grupos = X[mascara], labels[mascara]
    if not (2 <= len(np.unique(grupos)) < len(grupos)):
        return np.nan, int(mascara.sum())
    return float(silhouette_score(dados, grupos)), int(mascara.sum())


def executar_modelo(nome, k, X):
    if nome == 'K-Means':
        modelo = KMeans(n_clusters=k, init='k-means++', n_init=10, random_state=42)
        return modelo.fit_predict(X), {'inercia': float(modelo.inertia_), 'configuracao': f'K={k}; k-means++; n_init=10'}
    if nome == 'Hierárquico':
        return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(X), {'configuracao': f'K={k}; Ward'}
    if nome == 'GMM':
        mod = GaussianMixture(n_components=k, covariance_type='full', reg_covar=1e-4,
                              n_init=3, random_state=42)
        return mod.fit_predict(X), {'configuracao': f'K={k}; gaussianas; covariancia completa', 'bic': float(mod.bic(X))}
    if nome == 'Espectral':
        n = min(8, len(X)-1)
        mod = SpectralClustering(n_clusters=k, affinity='nearest_neighbors', n_neighbors=n,
                                 assign_labels='kmeans', n_init=10, random_state=42)
        return mod.fit_predict(X), {'configuracao': f'K={k}; {n} vizinhos'}
    raise ValueError(nome)


def escolher_dbscan(X):
    """Procura eps entre 0.75 e 3.25; exige >=2 clusters, >=70% cobertura.

    Se nenhum candidato atender, seleciona a maior cobertura e informa N/D.
    O procedimento e a grade ficam registrados no CSV para transparência.
    """
    candidatos = []
    for eps in np.arange(0.75, 3.26, .25):
        rotulos = DBSCAN(eps=float(eps), min_samples=3).fit_predict(X)
        score, n_av = silhouette_valida(X, rotulos, ignorar_ruido=True)
        cobertura = n_av / len(X)
        grupos = len(set(rotulos) - {-1})
        candidatos.append((float(eps), rotulos, score, cobertura, grupos))
    validos = [c for c in candidatos if c[3] >= .70 and c[4] >= 2 and np.isfinite(c[2])]
    if validos:
        escolhido = max(validos, key=lambda c: (c[2], c[3], -c[0]))
        criterio = 'melhor silhouette com cobertura >= 70% e >=2 clusters'
    else:
        # Melhor cobertura, dando preferência a pelo menos um grupo; evita falhar.
        escolhido = max(candidatos, key=lambda c: (c[3], c[4], -c[0]))
        criterio = 'fallback: maior cobertura; silhouette pode ser N/D'
    return escolhido[1], {'configuracao': f'eps={escolhido[0]:.2f}; min_samples=3',
                           'eps': escolhido[0], 'criterio_eps': criterio,
                           'cobertura': round(escolhido[3], 4)}


def main():
    if not ORIGEM.is_file():
        raise FileNotFoundError(f'Falta {ORIGEM}. Execute python explorar.py.')
    dados = pd.read_csv(ORIGEM, dtype={'id_time': 'string', 'id_partida': 'string'})
    obrig = ['nome_time', 'data_partida', *COLUNAS]
    faltam = [c for c in obrig if c not in dados.columns]
    if faltam:
        raise ValueError(f'Colunas ausentes: {faltam}')
    dados[COLUNAS] = dados[COLUNAS].apply(pd.to_numeric, errors='coerce')
    dados['data_partida'] = pd.to_datetime(dados['data_partida'], errors='coerce')
    validas = dados.dropna(subset=['nome_time', *COLUNAS]).copy()
    contagens = validas.groupby('nome_time').size().rename('qtd_jogos')
    # 1 linha = perfil medio de uma equipe, nao partida individual.
    perfis_equipes = validas.groupby('nome_time')[COLUNAS].mean().join(contagens).reset_index()
    perfis_equipes = perfis_equipes.sort_values('nome_time').reset_index(drop=True)
    if len(perfis_equipes) < 6:
        raise ValueError('A Parte 3 exige pelo menos seis equipes com dados válidos.')
    X = StandardScaler().fit_transform(perfis_equipes[COLUNAS].to_numpy(dtype=float))
    atribuicoes, perfis, metricas = [], [], []
    for nome in ('K-Means', 'Hierárquico', 'DBSCAN', 'GMM', 'Espectral'):
        for k in ((0,) if nome == 'DBSCAN' else KS):
            try:
                with warnings.catch_warnings(record=True) as alertas:
                    warnings.simplefilter('always')
                    if nome == 'DBSCAN':
                        rotulos, dados_modelo = escolher_dbscan(X)
                    else:
                        rotulos, dados_modelo = executar_modelo(nome, k, X)
                    if alertas:
                        print(f'AVISO {nome}, K={k}: {str(alertas[0].message)[:130]}')
            except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
                print(f'FALHA {nome}, K={k}: {e}')
                continue
            rotulos = np.asarray(rotulos, dtype=int)
            sil, avaliados = silhouette_valida(X, rotulos, nome == 'DBSCAN')
            grupos = len(set(rotulos) - {-1})
            ruido = int((rotulos == -1).sum())
            tabela = perfis_equipes.copy()
            tabela.insert(1, 'modelo', nome)
            tabela.insert(2, 'k', k)
            tabela['cluster'] = rotulos
            atribuicoes.append(tabela)
            medias = tabela.groupby('cluster', as_index=False)[COLUNAS].mean()
            medias.insert(0, 'k', k)
            medias.insert(0, 'modelo', nome)
            medias['qtd_equipes'] = medias['cluster'].map(tabela.groupby('cluster').size()).astype(int)
            perfis.append(medias)
            metricas.append({'modelo': nome, 'k': k, 'grupos': grupos, 'ruido': ruido,
                             'qtd_equipes': len(tabela), 'equipes_avaliadas': avaliados,
                             'silhouette': sil, 'inercia': dados_modelo.get('inercia', np.nan),
                             'bic': dados_modelo.get('bic', np.nan),
                             'configuracao': dados_modelo['configuracao'],
                             'criterio_eps': dados_modelo.get('criterio_eps', ''),
                             'cobertura': dados_modelo.get('cobertura', 1.0)})
            print(f'OK {nome:<12} K={k} | grupos={grupos} ruido={ruido} silhouette={sil:.3f}')

    if not atribuicoes:
        raise RuntimeError('Nenhum modelo produziu atribuições. Reveja o dataset e o ambiente.')
    DESTINO.mkdir(parents=True, exist_ok=True)
    pd.concat(atribuicoes, ignore_index=True).to_csv(DESTINO / 'equipes_atribuicoes.csv', index=False)
    pd.concat(perfis, ignore_index=True).to_csv(DESTINO / 'equipes_perfis.csv', index=False)
    pd.DataFrame(metricas).to_csv(DESTINO / 'equipes_metricas.csv', index=False)
    print(f'\n{len(perfis_equipes)} EQUIPES analisadas. Arquivos em: {DESTINO}')
    print('Unidade de agrupamento: equipe (medias dos jogos).')
    print('O DBSCAN pode ter silhouette N/D; os ruídos não entram em seu cálculo.')


if __name__ == '__main__':
    main()
