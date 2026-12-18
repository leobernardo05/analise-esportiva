"""Página dos perfis das equipes."""
from flask import Blueprint, render_template, request

from .configuracao import METODOS as MODELOS, VARIAVEIS, filtros
from .dados import ResultadosAusentes, carregar_equipes, carregar_jogos
from .graficos_equipes import graficos_equipes, imagem as imagem, rotulo
from .interpretacao import TEORIA, perfis_descritivos, questoes_equipes, sintetizar_comparacao

bp_equipes = Blueprint("equipes_clustering", __name__)


@bp_equipes.route("/clustering/equipes")
def pagina_equipes():
    try:
        atr, perf, met = carregar_equipes()
        modelo = request.args.get("modelo", "K-Means")
        if modelo not in MODELOS:
            modelo = "K-Means"
        k, var = filtros(request.args)
        usar_k = 0 if modelo == 'DBSCAN' else k
        a = atr.loc[(atr.modelo == modelo) & (atr.k == usar_k)].copy()
        p = perf.loc[(perf.modelo == modelo) & (perf.k == usar_k)].copy()
        met_sel = met.loc[(met.modelo == modelo) & (met.k == usar_k)].copy()
        if a.empty or p.empty or met_sel.empty:
            raise ValueError('Nenhum resultado disponível para esta configuração.')
        jogos = carregar_jogos(var)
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
    except ResultadosAusentes:
        return render_template("equipes.html", erro=(
            "Faltam resultados da Parte 3. Execute python clustering/processar_equipes.py "
            "e mantenha os três CSVs gerados em data/processed/clustering/.")), 503
    except (OSError, ValueError, KeyError, TypeError) as e:
        return render_template('equipes.html', erro=str(e)), 503
