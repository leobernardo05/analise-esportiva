"""Indicadores calculados a partir das partidas da temporada."""
import pandas as pd


def visao_geral(df, dados_time):
    total_registros = len(df)
    total_colunas = len(df.columns)
    total_times = df["TEAM_NAME"].nunique()

    # Partidas únicas da base
    total_partidas_base = df["Game_ID"].nunique()

    # Registros da equipe selecionada
    total_jogos_time = len(dados_time)

    # Qualidade dos dados
    total_ausentes = int(
        df.isna().sum().sum()
    )

    total_duplicados = int(
        df.duplicated().sum()
    )

    # Período analisado
    data_inicial = df["GAME_DATE"].min()
    data_final = df["GAME_DATE"].max()

    periodo = "Não informado"

    if (
        pd.notna(data_inicial)
        and pd.notna(data_final)
    ):
        periodo = (
            f"{data_inicial:%d/%m/%Y} "
            f"até {data_final:%d/%m/%Y}"
        )
    return dict(total_registros=total_registros, total_colunas=total_colunas,
                total_times=total_times, total_partidas_base=total_partidas_base,
                total_partidas=total_partidas_base, total_jogos_time=total_jogos_time,
                total_ausentes=total_ausentes, total_duplicados=total_duplicados,
                periodo=periodo)


def descritivas(dados_time, variaveis):
    estatisticas = []

    for codigo, nome in variaveis.items():

        valores = dados_time[codigo].dropna()

        if valores.empty:
            continue

        # Moda
        modas = valores.mode()

        moda = (
            float(modas.iloc[0])
            if not modas.empty
            else None
        )

        # Quartis
        q1 = valores.quantile(0.25)
        q3 = valores.quantile(0.75)

        # Intervalo interquartil
        iqr = q3 - q1

        # Amplitude
        amplitude = valores.max() - valores.min()

        # Estatísticas
        estatisticas.append({
            "nome": nome,
            "media": valores.mean(),
            "mediana": valores.median(),
            "moda": moda,
            "desvio": valores.std(ddof=1),
            "variancia": valores.var(ddof=1),
            "minimo": valores.min(),
            "maximo": valores.max(),
            "amplitude": amplitude,
            "q1": q1,
            "q3": q3,
            "iqr": iqr
        })
    return estatisticas


def calcular_assimetrias(dados_time, variaveis):
    assimetrias = []

    for codigo, nome in variaveis.items():

        valores = dados_time[codigo].dropna()

        # A assimetria exige pelo menos 3 valores
        # e variação entre as observações.
        if len(valores) >= 3 and valores.std() > 0:

            coeficiente = float(valores.skew())

            if abs(coeficiente) < 0.5:
                intensidade = "Aproximadamente simétrica"

            elif abs(coeficiente) < 1:
                intensidade = "Moderada"

            else:
                intensidade = "Forte"

            if coeficiente > 0:
                direcao = "Positiva (à direita)"

            elif coeficiente < 0:
                direcao = "Negativa (à esquerda)"

            else:
                direcao = "Nula"

        else:
            coeficiente = None
            intensidade = "Não calculável"
            direcao = "Não calculável"

        assimetrias.append({
            "codigo": codigo,
            "nome": nome,
            "coeficiente": coeficiente,
            "direcao": direcao,
            "intensidade": intensidade
        })
    return assimetrias


def resumir_distribuicao(dados_time, variavel):
    valores_analise = dados_time[variavel].dropna()

    media = valores_analise.mean()
    mediana = valores_analise.median()

    desvio = valores_analise.std(ddof=1)

    q1 = valores_analise.quantile(0.25)
    q3 = valores_analise.quantile(0.75)

    iqr = q3 - q1

    # Coeficiente de variação
    cv = (
        (desvio / media) * 100
        if media > 0
        else None
    )

    # Limites para identificação de outliers
    limite_inferior = q1 - 1.5 * iqr
    limite_superior = q3 + 1.5 * iqr

    outliers_variavel = valores_analise[
        (valores_analise < limite_inferior)
        | (valores_analise > limite_superior)
    ]

    quantidade_outliers = len(outliers_variavel)

    moda_boxplot = valores_analise.mode()
    moda_boxplot_valor = (
        float(moda_boxplot.iloc[0])
        if not moda_boxplot.empty
        else None
    )

    resumo_boxplot = {
        "media": media,
        "mediana": mediana,
        "moda": moda_boxplot_valor,
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "limite_inferior": limite_inferior,
        "limite_superior": limite_superior,
        "quantidade_outliers": quantidade_outliers
    }
    return resumo_boxplot, cv


def comparar_equipes(df, variavel, time_selecionado):
    medias_times = (
        df.groupby("TEAM_NAME")[variavel]
        .mean()
        .sort_values(ascending=True)
    )
    time_maior_media = medias_times.idxmax()
    maior_media = medias_times.max()

    time_menor_media = medias_times.idxmin()
    menor_media = medias_times.min()

    media_time_selecionado = medias_times[
        time_selecionado
    ]
    return medias_times, dict(time_maior_media=time_maior_media, maior_media=maior_media,
                              time_menor_media=time_menor_media, menor_media=menor_media,
                              media_time_selecionado=media_time_selecionado)
