"""Página de agrupamento das partidas por K-Means."""
from flask import Blueprint, render_template, request

from .configuracao import VARIAVEIS_KMEANS as VARIAVEIS, filtros
from .dados import carregar_kmeans
from .graficos_kmeans import desenhar, grafico as grafico
from .interpretacao import perfis_descritivos

bp_clustering = Blueprint("clustering", __name__, template_folder="../templates")


@bp_clustering.route("/clustering")
def pagina_clustering():
    try:
        todas, perfis, metricas = carregar_kmeans()
    except FileNotFoundError:
        return render_template("clustering.html", erro=(
            "Os resultados do K-Means ainda não foram gerados. "
            "Execute localmente: python clustering/processar_kmeans.py; "
            "depois inclua os CSVs em data/processed/clustering/ no Git.")), 503
    times = sorted(todas["nome_time"].dropna().unique().tolist())
    if not times:
        return render_template("clustering.html", erro="Não há equipes com dados de clustering."), 503
    time = request.args.get("time", times[0])
    if time not in times:
        time = times[0]
    k, variavel = filtros(request.args)

    atr = todas[(todas["nome_time"] == time) & (todas["k"] == k)].copy()
    perfil = perfis[(perfis["nome_time"] == time) & (perfis["k"] == k)].copy()
    comp = metricas[metricas["nome_time"] == time].sort_values("k").copy()
    if atr.empty or perfil.empty or comp.empty:
        return render_template("clustering.html", erro="Resultados incompletos para o filtro escolhido."), 503
    figs = desenhar(atr, perfil, comp, variavel, k)
    tabela = perfil[["cluster", "qtd_partidas", *VARIAVEIS]].copy()
    tabela = tabela.rename(columns={"cluster": "Grupo", "qtd_partidas": "Partidas", **VARIAVEIS})
    tabela = tabela.round(2)
    comp_tabela = comp[["k", "silhouette", "inercia"]].round(4)
    melhork = int(comp.loc[comp["silhouette"].idxmax(), "k"]) if comp["silhouette"].notna().any() else None
    grupos, destaques = perfis_descritivos(atr, perfil)
    melhor_silhouette = comp["silhouette"].max()
    tamanhos_sugeridos = perfis.loc[(perfis.nome_time == time) & (perfis.k == melhork)]
    tamanhos_sugeridos = tamanhos_sugeridos.sort_values("cluster")["qtd_partidas"].tolist()
    return render_template("clustering.html", erro=None, time=time, times=times, k=k,
                           variavel=variavel, variaveis=VARIAVEIS, graficos=figs,
                           perfis=tabela.to_html(index=False, classes="tabela", border=0, float_format="{:.2f}".format),
                           metricas=comp_tabela.to_html(index=False, classes="tabela", border=0, float_format="{:.4f}".format, na_rep="N/D"),
                           silhouette=float(comp.loc[comp["k"] == k, "silhouette"].iloc[0]),
                           inercia=float(comp.loc[comp["k"] == k, "inercia"].iloc[0]),
                           melhork=melhork, n_jogos=len(atr), grupos=grupos, destaques=destaques,
                           melhor_silhouette=melhor_silhouette, tamanhos_sugeridos=tamanhos_sugeridos)
