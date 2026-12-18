"""Gráficos para a comparação entre equipes."""
import numpy as np
import pandas as pd

from compartilhado.graficos import plt
from .visualizacoes import png
from .configuracao import VARIAVEIS

CORES = plt.get_cmap('tab10')


def imagem(fig):
    return png(fig)


def rotulo(i):
    return 'Ruído' if int(i) == -1 else f'Grupo {int(i)}'


def graficos_equipes(a, p, m, var, partidas):
    saida = {}
    grupos = sorted(a['cluster'].unique())
    cores = {g: CORES(i % 10) for i, g in enumerate(grupos)}
    nome = VARIAVEIS[var]

    # 1. Scatter 2D: os grupos foram calculados nas SETE variáveis.
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for g in grupos:
        sub = a[a.cluster == g]
        ax.scatter(sub.pontos, sub.assistencias, s=45, alpha=.85,
                   color=cores[g], label=rotulo(g))
        for _, r in sub.iterrows():
            ax.annotate(str(r['nome_time']).split()[-1], (r.pontos, r.assistencias),
                        fontsize=6, xytext=(3, 3), textcoords='offset points')
    ax.set(title='Equipes: pontos × assistências (projeção 2D)',
           xlabel='Média de pontos por partida', ylabel='Média de assistências por partida')
    ax.legend(fontsize=8)
    fig.tight_layout(); saida['scatter'] = imagem(fig)

    # 2. Boxplot: distribuição das MÉDIAS das equipes em cada cluster.
    fig, ax = plt.subplots(figsize=(8, 4.1))
    valores = [a.loc[a.cluster == g, var].to_numpy() for g in grupos]
    ax.boxplot(valores, tick_labels=[rotulo(g) for g in grupos], showmeans=True)
    ax.set(title=f'Dispersão das médias das equipes — {nome}', ylabel=f'Média de {nome.lower()} por equipe')
    fig.tight_layout(); saida['boxplot'] = imagem(fig)

    # 3. Radar: normalização MIN-MAX apenas para VISUALIZAÇÃO entre equipes.
    cols = list(VARIAVEIS)
    mi, ma = a[cols].min(), a[cols].max()
    amplitude = (ma - mi).replace(0, 1)
    ang = np.linspace(0, 2*np.pi, len(cols), endpoint=False)
    fig, ax = plt.subplots(figsize=(8, 5), subplot_kw={'projection': 'polar'})
    for g in grupos:
        linha = p.loc[p.cluster == g].iloc[0]
        v = ((linha[cols].astype(float) - mi) / amplitude).to_numpy(dtype=float)
        ax.plot(np.r_[ang, ang[0]], np.r_[v, v[0]], color=cores[g], label=rotulo(g))
        ax.fill(np.r_[ang, ang[0]], np.r_[v, v[0]], color=cores[g], alpha=.09)
    ax.set_xticks(ang); ax.set_xticklabels(list(VARIAVEIS.values()), fontsize=8)
    ax.set(title='Perfil médio dos grupos (escala visual 0–1)', ylim=(0, 1))
    ax.legend(loc='upper left', bbox_to_anchor=(1.06, 1.05), fontsize=8)
    fig.tight_layout(); saida['radar'] = imagem(fig)

    # 4. Histograma: equipes, e não partidas, em cada classe.
    fig, ax = plt.subplots(figsize=(8, 4.1))
    serie = a[var].dropna()
    bordas = np.histogram_bin_edges(serie, bins=min(10, max(4, len(serie)//3)))
    for g in grupos:
        ax.hist(a.loc[a.cluster == g, var], bins=bordas, alpha=.5, label=rotulo(g), color=cores[g])
    ax.set(title=f'Distribuição das médias das equipes — {nome}',
           xlabel=f'Média de {nome.lower()} por partida', ylabel='Número de equipes')
    ax.legend(fontsize=8)
    fig.tight_layout(); saida['histograma'] = imagem(fig)

    # 5. Evolução mensal da variável nas partidas reais dos times de cada grupo.
    fig, ax = plt.subplots(figsize=(8, 4.2))
    jogos = partidas[['nome_time', 'data_partida', var]].merge(
        a[['nome_time', 'cluster']], on='nome_time', how='inner')
    jogos['data_partida'] = pd.to_datetime(jogos['data_partida'], errors='coerce')
    jogos = jogos.dropna(subset=['data_partida', var])
    if len(jogos):
        jogos['temporada'] = np.where(jogos.data_partida.dt.month >= 10,
                                      jogos.data_partida.dt.year, jogos.data_partida.dt.year - 1)
        ano = int(jogos.temporada.max())
        jogos = jogos.loc[jogos.temporada == ano].copy()
        jogos['mes'] = jogos.data_partida.dt.to_period('M').astype(str)
        tabela = jogos.groupby(['mes', 'cluster'])[var].mean().unstack()
        for g in grupos:
            if g in tabela:
                ax.plot(tabela.index, tabela[g], marker='o', label=rotulo(g), color=cores[g])
        ax.set_title(f'Média mensal de {nome.lower()} — temporada {ano}/{ano+1}')
        ax.tick_params(axis='x', rotation=45, labelsize=8)
        ax.legend(fontsize=8)
    else:
        ax.text(.5, .5, 'Sem datas para o gráfico temporal', ha='center', transform=ax.transAxes)
    ax.set(xlabel='Mês', ylabel=f'{nome} por partida')
    fig.tight_layout(); saida['temporal'] = imagem(fig)

    # 6. Barras: quantidade de equipes por grupo.
    fig, ax = plt.subplots(figsize=(8, 3.6))
    contagens = a.groupby('cluster').size().reindex(grupos)
    ax.bar([rotulo(g) for g in grupos], contagens, color=[cores[g] for g in grupos])
    for i, n in enumerate(contagens):
        ax.text(i, n, str(n), ha='center', va='bottom')
    ax.set(title='Quantidade de equipes por grupo', xlabel='Grupo', ylabel='Equipes')
    fig.tight_layout(); saida['barras'] = imagem(fig)

    # 7. Comparação K 2/3/4 e DBSCAN (valor depende de eps e ruído).
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, nome_metodo in enumerate(('K-Means', 'Hierárquico', 'GMM', 'Espectral')):
        sub = m.loc[(m.modelo == nome_metodo) & m.k.isin((2,3,4))].sort_values('k')
        if not sub.empty:
            ax.plot(sub.k, sub.silhouette, marker='o', label=nome_metodo, color=CORES(i))
    db = m.loc[m.modelo == 'DBSCAN', 'silhouette'].dropna()
    if not db.empty:
        ax.axhline(float(db.iloc[0]), ls='--', label='DBSCAN (eps ajustado)', color='#737373')
    ax.set(title='Silhouette dos algoritmos — todas as equipes',
           xlabel='K (não se aplica ao DBSCAN)', ylabel='Silhouette Score')
    ax.set_xticks([2,3,4]); ax.legend(fontsize=8)
    fig.tight_layout(); saida['comparacao'] = imagem(fig)
    return saida
