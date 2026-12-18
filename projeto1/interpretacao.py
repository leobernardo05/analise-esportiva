"""Interpretação dos indicadores e detalhamento das anomalias pré-calculadas."""


def interpretar(nome_variavel, resumo, cv, assimetria_selecionada):
    media = resumo["media"]
    mediana = resumo["mediana"]
    q1, q3 = resumo["q1"], resumo["q3"]
    iqr = resumo["iqr"]
    limite_inferior = resumo["limite_inferior"]
    limite_superior = resumo["limite_superior"]
    quantidade_outliers = resumo["quantidade_outliers"]

    # Interpretação da tendência central
    if media > mediana:
        interpretacao_central = (
            f"A média de {nome_variavel.lower()} "
            f"({media:.2f}) é superior à mediana "
            f"({mediana:.2f}). Isso indica que valores "
            f"elevados podem estar influenciando a média."
        )

    elif media < mediana:
        interpretacao_central = (
            f"A média de {nome_variavel.lower()} "
            f"({media:.2f}) é inferior à mediana "
            f"({mediana:.2f}). Valores baixos podem "
            f"estar influenciando o resultado médio."
        )

    else:
        interpretacao_central = (
            f"A média e a mediana de "
            f"{nome_variavel.lower()} são iguais "
            f"({media:.2f}), indicando coincidência "
            f"entre essas duas medidas centrais."
        )

    # Interpretação da dispersão
    if cv is not None:

        interpretacao_dispersao = (
            f"O coeficiente de variação é de "
            f"{cv:.2f}%, indicando a dispersão "
            f"relativa dos valores em relação à média."
        )

        if media < 1:
            interpretacao_dispersao += (
                " Como a média é muito pequena, "
                "o CV deve ser interpretado com cautela."
            )

    else:
        interpretacao_dispersao = (
            "O coeficiente de variação não foi "
            "calculado porque a média não é positiva."
        )

    # Interpretação do intervalo interquartil
    interpretacao_iqr = (
        f"Metade central dos registros de "
        f"{nome_variavel.lower()} está aproximadamente "
        f"entre {q1:.2f} e {q3:.2f}, "
        f"com intervalo interquartil de {iqr:.2f}."
    )

    # Interpretação dos outliers
    interpretacao_outliers = (
        f"Foram identificadas {quantidade_outliers} "
        f"observações fora dos limites de "
        f"{limite_inferior:.2f} e "
        f"{limite_superior:.2f}, utilizando "
        f"a regra de 1,5 × IQR."
    )

    coef = assimetria_selecionada["coeficiente"]

    if coef is not None:

        interpretacao_assimetria = (
            f"O coeficiente de assimetria de "
            f"{nome_variavel.lower()} é {coef:.3f}. "
            f"A distribuição apresenta assimetria "
            f"{assimetria_selecionada['intensidade'].lower()}, "
            f"com direção "
            f"{assimetria_selecionada['direcao'].lower()}."
        )

    else:
        interpretacao_assimetria = (
            "Não há dados suficientes para calcular "
            "a assimetria desta variável."
        )

    return [
        interpretacao_central,
        interpretacao_dispersao,
        interpretacao_iqr,
        interpretacao_outliers,
        interpretacao_assimetria
    ]


def detalhar_outliers(resultados_outliers, time_selecionado, nomes_variaveis_tratadas):
    resumo_metodos = []
    outliers = []

    for metodo, dados_metodo in resultados_outliers.items():

        dados_equipe = dados_metodo[
            dados_metodo["time"] == time_selecionado
        ]

        quantidade_partidas = (
            dados_equipe["id_partida"].nunique()
        )

        resumo_metodos.append({
            "metodo": metodo,
            "quantidade": int(quantidade_partidas)
        })


        # ==================================
        # 10. DETALHAMENTO DOS OUTLIERS
        # ==================================

        for _, linha in dados_equipe.iterrows():

            registro = {
                "metodo": metodo,
                "partida": linha["id_partida"],
                "data": linha["data_partida"],
                "variavel": "Análise multivariada",
                "valor": "—",
                "detalhe": "Anomalia identificada"
            }

            if metodo == "IQR":

                registro["variavel"] = (
                    nomes_variaveis_tratadas.get(
                        linha["variavel"],
                        linha["variavel"]
                    )
                )

                registro["valor"] = linha["valor"]

                registro["detalhe"] = (
                    f"{linha['tipo']} | "
                    f"Limites: "
                    f"{linha['limite_inferior']:.2f} "
                    f"a {linha['limite_superior']:.2f}"
                )

            elif metodo == "Z-score":

                registro["variavel"] = (
                    nomes_variaveis_tratadas.get(
                        linha["variavel"],
                        linha["variavel"]
                    )
                )

                registro["valor"] = linha["valor"]

                registro["detalhe"] = (
                    f"Z-score: "
                    f"{linha['z_score']:.2f}"
                )

            elif metodo == "Grubbs":

                registro["variavel"] = (
                    nomes_variaveis_tratadas.get(
                        linha["variavel"],
                        linha["variavel"]
                    )
                )

                registro["valor"] = linha["valor"]

                registro["detalhe"] = (
                    f"G: {linha['G']:.2f} | "
                    f"G crítico: "
                    f"{linha['G_critico']:.2f}"
                )

            elif metodo in ["ECOD", "K-NN"]:

                registro["valor"] = round(
                    linha["pontuacao_anomalia"], 2
                )

                registro["detalhe"] = (
                    "Pontuação de anomalia"
                )

            elif metodo == "LOF":
                registro["valor"] = round(linha["pontuacao_anomalia"], 2)
                registro["detalhe"] = "Pontuação de anomalia LOF"

            elif metodo == "DBSCAN":

                registro["valor"] = linha["rotulo"]

                registro["detalhe"] = (
                    "Observação classificada como ruído"
                )

            outliers.append(registro)


    # Ordenação por data
    outliers.sort(
        key=lambda registro: str(registro["data"]),
        reverse=True
    )
    return resumo_metodos, outliers
