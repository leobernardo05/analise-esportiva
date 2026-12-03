"""Projeto 2 - Parte 1: K-Means por equipe em 7 estatísticas.

Processamento OFFLINE: rode localmente antes de abrir o dashboard.
A versão web consome os CSVs salvos, sem precisar de scikit-learn na Vercel.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
ORIGEM = RAIZ / 'data' / 'processed' / 'dados_tratados.csv'
DESTINO = RAIZ / 'data' / 'processed' / 'clustering'
COLUNAS = ['pontos', 'rebotes_totais', 'assistencias', 'roubos_bola',
           'bloqueios', 'faltas_pessoais', 'cestas_3_convertidas']


def main():
    # PASSO A: ler e validar dados tratados do Projeto 1.
    if not ORIGEM.is_file():
        raise FileNotFoundError(f'Arquivo {ORIGEM} não encontrado. Execute: python explorar.py')
    dados = pd.read_csv(ORIGEM, dtype={'id_partida': 'string', 'id_time': 'string'})
    obrigatorias = ['nome_time', 'id_partida', 'data_partida', *COLUNAS]
    faltantes = [c for c in obrigatorias if c not in dados.columns]
    if faltantes:
        raise ValueError(f'A base tratada está sem as colunas: {faltantes}')
    dados['data_partida'] = pd.to_datetime(dados['data_partida'], errors='coerce')
    dados[COLUNAS] = dados[COLUNAS].apply(pd.to_numeric, errors='coerce')

    atribuicoes, perfis, metricas = [], [], []
    for nome_time, partidas in dados.groupby('nome_time', dropna=True):
        # PASSO B: analisar cada time separadamente e excluir faltantes nas 7 variáveis.
        partidas = partidas.dropna(subset=COLUNAS).copy()
        if len(partidas) < 5:
            print(f'IGNORADO: {nome_time} possui menos de cinco partidas válidas.')
            continue

        # PASSO C: transformar escalas distintas em valores z comparáveis.
        X = StandardScaler().fit_transform(partidas[COLUNAS].to_numpy(dtype=float))
        for k in (2, 3, 4):
            # PASSO D: ajustar grupos, sempre na matriz padronizada.
            modelo = KMeans(n_clusters=k, init='k-means++', n_init=10,
                            random_state=42)
            rotulos = modelo.fit_predict(X)
            grupos_encontrados = len(np.unique(rotulos))

            # PASSO E: avaliar coesão + separação. Cálculo amostrado se muito grande.
            tamanho_amostra = min(len(partidas), 1000)
            silhouette = (float(silhouette_score(
                X, rotulos, sample_size=tamanho_amostra if len(partidas) > 1000 else None,
                random_state=42)) if 1 < grupos_encontrados < len(partidas) else np.nan)

            # PASSO F: salvar o grupo de cada partida, em unidades reais.
            classificadas = partidas[['nome_time', 'id_partida', 'data_partida', *COLUNAS]].copy()
            classificadas['k'] = k
            classificadas['cluster'] = rotulos.astype(int)
            atribuicoes.append(classificadas)

            # O perfil é a média ORIGINAL (não padronizada) de cada grupo.
            perfil = classificadas.groupby('cluster', as_index=False)[COLUNAS].mean()
            perfil.insert(0, 'k', k)
            perfil.insert(0, 'nome_time', nome_time)
            contagens = classificadas.groupby('cluster').size()
            perfil['qtd_partidas'] = perfil['cluster'].map(contagens).astype(int)
            perfis.append(perfil)

            metricas.append(dict(nome_time=nome_time, k=k, qtd_partidas=len(partidas),
                                 qtd_clusters_reais=grupos_encontrados,
                                 silhouette=silhouette, inercia=float(modelo.inertia_),
                                 silhouette_amostra=tamanho_amostra))
        print(f'OK: {nome_time} - {len(partidas)} partidas válidas')

    if not atribuicoes:
        raise ValueError('Nenhuma equipe com partidas válidas para calcular K-Means.')
    DESTINO.mkdir(parents=True, exist_ok=True)
    pd.concat(atribuicoes, ignore_index=True).to_csv(
        DESTINO / 'atribuicoes_kmeans.csv', index=False, encoding='utf-8')
    pd.concat(perfis, ignore_index=True).to_csv(
        DESTINO / 'perfis_kmeans.csv', index=False, encoding='utf-8')
    pd.DataFrame(metricas).to_csv(
        DESTINO / 'comparacao_kmeans.csv', index=False, encoding='utf-8')

    quadro = pd.DataFrame(metricas)
    print('\nRESUMO: média de Silhouette das equipes para cada K (apenas referência):')
    print(quadro.groupby('k')['silhouette'].mean().round(3).to_string())
    print('\nArquivos gerados em', DESTINO)
    for path in sorted(DESTINO.glob('*.csv')):
        print(' -', path.name, '-', path.stat().st_size, 'bytes')
    print('\nCada K gera uma nova classificação dos MESMOS jogos; não some as contagens.')


if __name__ == '__main__':
    main()
