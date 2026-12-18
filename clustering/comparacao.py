"""Página de comparação dos algoritmos por partida."""
from flask import Blueprint, render_template, request

from .configuracao import METODOS, VARIAVEIS, filtros
from .dados import carregar_dados
from .interpretacao import TEORIA, perfis_descritivos, sintetizar_comparacao
from .visualizacoes import desenhar

bp_comparacao = Blueprint("comparacao_clustering", __name__)


@bp_comparacao.route("/clustering/comparar")
def pagina_comparativa():
    try:
        atribuicoes, perfis, metricas = carregar_dados()
    except (FileNotFoundError, ValueError, KeyError) as exc:
        return render_template("comparacao.html", erro=str(exc)), 503

    equipes = sorted(atribuicoes["nome_time"].dropna().unique())
    if not equipes:
        return render_template("comparacao.html", erro="Sem equipes na base de clustering."), 503
    time = request.args.get("time", equipes[0])
    if time not in equipes:
        time = equipes[0]
    modelo = request.args.get("modelo", "Hierárquico")
    if modelo not in METODOS:
        modelo = "Hierárquico"
    k_escolhido, variavel = filtros(request.args)
    k = 0 if modelo == "DBSCAN" else k_escolhido

    atr = atribuicoes.loc[(atribuicoes.nome_time == time) &
                          (atribuicoes.modelo == modelo) & (atribuicoes.k == k)].copy()
    perf = perfis.loc[(perfis.nome_time == time) &
                      (perfis.modelo == modelo) & (perfis.k == k)].copy()
    met = metricas.loc[(metricas.nome_time == time) &
                       (metricas.modelo == modelo) & (metricas.k == k)]
    resumo = metricas.loc[metricas.nome_time == time].copy()
    if atr.empty or perf.empty or met.empty:
        return render_template("comparacao.html", erro="Resultados ausentes para esses filtros."), 503

    sintese = sintetizar_comparacao(resumo, modelo, k)
    graficos = desenhar(atr, perf, variavel, resumo)
    quadro = perf[["cluster", "qtd_partidas", *VARIAVEIS]].copy()
    quadro["cluster"] = quadro["cluster"].map(lambda x: "Ruído" if x == -1 else f"Grupo {int(x)}")
    quadro = quadro.rename(columns={"cluster": "Grupo", "qtd_partidas": "Partidas", **VARIAVEIS})
    quadro = quadro.round(2)
    resumo = resumo[["modelo", "configuracao", "grupos", "ruido", "silhouette",
                     "partidas_silhouette"]].rename(columns={
        "modelo": "Algoritmo", "configuracao": "Configuração", "grupos": "Grupos",
        "ruido": "Ruídos", "silhouette": "Silhouette",
        "partidas_silhouette": "Amostra avaliada",
    })
    grupos, destaques = perfis_descritivos(atr, perf)
    silhouette = float(met.iloc[0].silhouette)
    return render_template("comparacao.html", erro=None, time=time, times=equipes,
                           modelo=modelo, metodos=METODOS, k=k_escolhido, variavel=variavel,
                           variaveis=VARIAVEIS, perfis=quadro.to_html(index=False, classes="tabela", border=0, float_format="{:.2f}".format),
                           resumo=resumo.to_html(index=False, classes="tabela", border=0, float_format="{:.4f}".format, na_rep="N/D"),
                           graficos=graficos, sintese=sintese, teoria=TEORIA[modelo], destaques=destaques, grupos=grupos,
                           n_partidas=len(atr), n_grupos=int(met.iloc[0].grupos),
                           n_ruidos=int(met.iloc[0].ruido), silhouette=silhouette)
