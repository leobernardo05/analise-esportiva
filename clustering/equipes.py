"""Página da Parte 3: comparação dos perfis de TODAS as equipes.

Consome CSVs de processamento offline. Nenhum scikit-learn exigido na web.
"""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from flask import Blueprint, render_template, request

from .visualizacoes import VARIAVEIS
from .comparacao import TEORIA, sintetizar_comparacao
from .interpretacao import perfis_descritivos, questoes_equipes

bp_equipes = Blueprint('equipes_clustering', __name__)
RAIZ = Path(__file__).resolve().parents[1]
DIR = RAIZ / 'data' / 'processed' / 'clustering'
DADOS = RAIZ / 'data' / 'processed' / 'dados_tratados.csv'
MODELOS = ('K-Means', 'Hierárquico', 'DBSCAN', 'GMM', 'Espectral')
CORES = plt.get_cmap('tab10')


def imagem(fig):
    f = BytesIO()
    fig.savefig(f, format='png', dpi=105, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return b64encode(f.getvalue()).decode('ascii')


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



@bp_equipes.route('/clustering/equipes')
def pagina_equipes():
    caminhos = [DIR / x for x in ('equipes_atribuicoes.csv','equipes_perfis.csv','equipes_metricas.csv')]
    if not all(x.is_file() for x in caminhos):
        return render_template('equipes.html', erro=(
            'Faltam resultados da Parte 3. Execute python clustering/processar_equipes.py '
            'e mantenha os três CSVs gerados em data/processed/clustering/.')), 503
    try:
        atr, perf, met = [pd.read_csv(x) for x in caminhos]
        modelo = request.args.get('modelo', 'K-Means')
        if modelo not in MODELOS: modelo = 'K-Means'
        try: k = int(request.args.get('k', '3'))
        except ValueError: k = 3
        if k not in (2,3,4): k = 3
        var = request.args.get('variavel','pontos')
        if var not in VARIAVEIS: var = 'pontos'
        usar_k = 0 if modelo == 'DBSCAN' else k
        a = atr.loc[(atr.modelo == modelo) & (atr.k == usar_k)].copy()
        p = perf.loc[(perf.modelo == modelo) & (perf.k == usar_k)].copy()
        met_sel = met.loc[(met.modelo == modelo) & (met.k == usar_k)].copy()
        if a.empty or p.empty or met_sel.empty:
            raise ValueError('Nenhum resultado disponível para esta configuração.')
        jogos = pd.read_csv(DADOS, usecols=['nome_time','data_partida',var])
        jogos[var] = pd.to_numeric(jogos[var], errors='coerce')
        graficos = graficos_equipes(a,p,met,var,jogos)
        quadro = a[['nome_time','cluster','qtd_jogos',*VARIAVEIS]].copy()
        quadro['cluster'] = quadro['cluster'].map(rotulo)
        quadro = quadro.rename(columns={'nome_time':'Equipe','cluster':'Grupo',
                                       'qtd_jogos':'Jogos válidos', **VARIAVEIS}).round(2)
        perfil = p[['cluster','qtd_equipes',*VARIAVEIS]].copy()
        perfil['cluster'] = perfil['cluster'].map(rotulo)
        perfil = perfil.rename(columns={'cluster':'Grupo','qtd_equipes':'Equipes', **VARIAVEIS}).round(2)
        comparacao = met[['modelo','configuracao','grupos','ruido','silhouette','equipes_avaliadas','inercia','bic']].copy()
        comparacao = comparacao.rename(columns={'modelo':'Algoritmo','configuracao':'Parâmetros',
                                               'grupos':'Grupos','ruido':'Ruídos',
                                               'silhouette':'Silhouette','equipes_avaliadas':'Equipes avaliadas',
                                               'inercia':'Inércia (K-Means)', 'bic':'BIC (GMM)'})
        sil = float(met_sel.iloc[0].silhouette)
        sintese = sintetizar_comparacao(met, modelo, usar_k)
        grupos, destaques = perfis_descritivos(a, p)
        pesquisa = questoes_equipes(a, p, grupos, sil)
        return render_template('equipes.html', erro=None, metodos=MODELOS, modelo=modelo, k=k,
                               variavel=var, variaveis=VARIAVEIS,
                               sil=sil, n_equipes=len(a), n_grupos=int(met_sel.iloc[0].grupos),
                               n_ruidos=int(met_sel.iloc[0].ruido),
                               configuracao=str(met_sel.iloc[0].configuracao),
                               criterio_eps=str(met_sel.iloc[0].criterio_eps),
                               tabelas={'equipes':quadro.to_html(index=False,classes='tabela', border=0, float_format="{:.2f}".format),
                                        'perfis':perfil.to_html(index=False, classes='tabela', border=0, float_format='{:.2f}'.format),
                                        'comparacao':comparacao.to_html(index=False, classes='tabela', border=0,
                                                                       float_format='{:.4f}'.format, na_rep='N/D')},
                               pesquisa=pesquisa,
                               graficos=graficos,destaques=destaques,sintese=sintese,teoria=TEORIA[modelo])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return render_template('equipes.html', erro=str(e)), 503
