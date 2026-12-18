"""Composição da página inicial. A aplicação registra o endpoint inicio."""
from flask import render_template, request

from analise_complementar import preparar_relatorio
from compartilhado.caminhos import RAIZ
from .dados import nomes_variaveis_tratadas, variaveis
from .estatisticas import (
    calcular_assimetrias, comparar_equipes, descritivas, resumir_distribuicao, visao_geral,
)
from .graficos import barras_comparativas, boxplot, histograma
from .interpretacao import detalhar_outliers, interpretar


def pagina_inicial(df, resultados_outliers):
    times = sorted(
        df["TEAM_NAME"].dropna().unique()
    )

    time_selecionado = request.args.get(
        "time", times[0]
    )

    if time_selecionado not in times:
        time_selecionado = times[0]

    variavel = request.args.get(
        "variavel", "PTS"
    )

    if variavel not in variaveis:
        variavel = "PTS"

    nome_variavel = variaveis[variavel]

    # Base filtrada pela equipe
    dados_time = df[
        df["TEAM_NAME"] == time_selecionado
    ].copy()

    resumo, cv = resumir_distribuicao(dados_time, variavel)
    assimetrias = calcular_assimetrias(dados_time, variaveis)
    assimetria = next(item for item in assimetrias if item["codigo"] == variavel)
    medias, comparacao = comparar_equipes(df, variavel, time_selecionado)
    metodos, outliers = detalhar_outliers(
        resultados_outliers, time_selecionado, nomes_variaveis_tratadas
    )
    relatorio = preparar_relatorio(df, variaveis, time_selecionado, variavel, RAIZ)
    return render_template(
        "index.html",
        times=times, time=time_selecionado, variaveis=variaveis,
        variavel=variavel, nome_variavel=nome_variavel,
        estatisticas=descritivas(dados_time, variaveis), assimetrias=assimetrias,
        insight_cv=cv, insight_q1=resumo["q1"], insight_q3=resumo["q3"],
        insight_assimetria=assimetria["coeficiente"], insight_direcao=assimetria["direcao"],
        interpretacoes=interpretar(nome_variavel, resumo, cv, assimetria),
        resumo_boxplot=resumo, resumo_metodos=metodos, outliers=outliers,
        grafico_histograma=histograma(dados_time, variavel, nome_variavel, time_selecionado),
        grafico_boxplot=boxplot(dados_time, variavel, nome_variavel, time_selecionado),
        grafico_barras=barras_comparativas(medias, nome_variavel, time_selecionado),
        **visao_geral(df, dados_time), **comparacao, **relatorio,
    )
