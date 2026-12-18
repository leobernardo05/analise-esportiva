"""Consulta somente arquivos locais pré-calculados. Sem treinamento no servidor."""
import gzip
from hashlib import sha256
import json
import zlib

from flask import Blueprint, current_app, render_template, request

from compartilhado.caminhos import PROCESSADOS

bp_selecao = Blueprint("selecao", __name__)
PASTA = PROCESSADOS / "selecao"
NOMES = dict(PTS="Pontos", REB="Rebotes", AST="Assistências", STL="Roubos de bola",
             BLK="Bloqueios", PF="Faltas pessoais", FG3M="Cestas de três", FGM="Cestas de quadra",
             FGA="Tentativas de quadra", FG_PCT="Aproveitamento de quadra",
             FG3A="Tentativas de três", FG3_PCT="Aproveitamento de três",
             FTM="Lances livres convertidos", FTA="Lances livres tentados",
             FT_PCT="Aproveitamento nos lances livres", OREB="Rebotes ofensivos",
             DREB="Rebotes defensivos", TOV="Perdas de bola", WL="Vitórias")
TECNICAS = {
    "Pearson": ("Pearson", "r", "r = Σ(dx·dy) / √(Σdx²·Σdy²). Associação linear entre desvios das médias."),
    "Spearman": ("Spearman", "ρ", "ρ = corr(postos de X, postos de Y). Associação monotônica com postos médios nos empates."),
    "Individual": ("Significância individual", "p ajustado", "H₀ de correlação nula. t = r√((n−2)/(1−r²)), com n−2 graus de liberdade."),
    "Condicional": ("Significância condicional", "p ajustado", "H₀ de βⱼ = 0 dados os demais preditores. t = βⱼ/EP(βⱼ) com n−k−1 graus de liberdade. Ajuste linear com intercepto após redução."),
    "VIF diagnóstico": ("VIF · multicolinearidade", "VIF", "VIFⱼ = 1/(1−Rⱼ²). Regressão de cada preditor sobre os demais. Acima de 5 requer atenção e acima de 10 indica redundância elevada."),
    "Informação mútua": ("Informação mútua", "nats", "I = E[ln(p(x,y)/(p(x)p(y)))]. Dependência sem direção, estimada por vizinhos. Zero não comprova independência."),
    "Random Forest": ("Random Forest", "Importância", "Δ = impureza do nó − média ponderada das impurezas filhas. Importâncias normalizadas e agregadas nas árvores. Correlatos podem dividir crédito."),
    "LASSO": ("LASSO", "β por desvio padrão", "min ‖y−b−Zβ‖²/(2n) + αΣ|βⱼ|. Padronização por dobra e menor erro quadrático temporal. Apenas coeficientes ativos recebem posição."),
}
PADRAO = ("Pearson", "Spearman", "Informação mútua", "Random Forest", "LASSO")


def avaliacao(codigo, alvo, arquivo):
    """Não misturar uma avaliação anterior com rankings regenerados."""
    try:
        with gzip.open(PROCESSADOS / "avaliacao" / f"{codigo}.json.gz") as f:
            resultado = json.load(f)[alvo]
        if resultado["origem"] == sha256(arquivo.read_bytes()).hexdigest():
            return resultado
    except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError):
        return None


def unidade(codigo):
    if codigo.endswith("_PCT") or codigo == "WL":
        return "proporção (0 a 1)"
    return NOMES[codigo].lower() + " por partida"


def catalogo():
    disponiveis = {}
    for arq in PASTA.glob("*.json.gz"):
        codigo, _, alvo = arq.name.removesuffix(".json.gz").partition("-")
        if codigo.isdigit() and alvo in NOMES and alvo != "WL":
            disponiveis.setdefault(codigo, {})[alvo] = arq
    return disponiveis


def ler(arquivo, equipe, alvo):
    d = json.loads(gzip.decompress(arquivo.read_bytes()))
    if (d["equipe"], d["alvo"]) != (equipe, alvo) or set(d["metodos"]) != set(TECNICAS):
        raise ValueError("Resultados incompatíveis")
    obrigatorios = {"versoes", "jogos", "janela", "treino", "avaliacao", "fim_treino",
                    "removidas", "excluidas", "vif_final", "preditores"}
    if not obrigatorios.issubset(d) or not d["vif_final"]:
        raise ValueError("Metadados incompletos")
    colunas = {r["var"] for r in d["metodos"]["Pearson"]["linhas"]}
    for m in d["metodos"].values():
        if (len(m["linhas"]) != d["preditores"] or not m["linhas"]
                or len(colunas) != d["preditores"] or not colunas.issubset(NOMES)
                or {r["var"] for r in m["linhas"]} != colunas
                or not {"parametros", "criterio", "estabilidade"}.issubset(m)
                or not {"treinos", "jaccard", "status", "sem_ranking"}.issubset(m["estabilidade"])
                or any(not {"pos", "valor", "p", "q", "status", "motivo"}.issubset(r)
                       for r in m["linhas"])):
            raise ValueError("Resultado incompleto")
    return d


@bp_selecao.route("/selecao-variaveis")
def pagina():
    from selecao_variaveis.hibrido import VIF, VOTOS, combinar

    arquivos = catalogo()
    ids = current_app.config["NBA_EQUIPES"]
    times = sorted(t for t in ids if ids[t] in arquivos)
    if not times:
        return render_template("selecao.html", erro="Resultados offline indisponíveis.")
    args = request.args
    time = args.get("time", times[0])
    if time not in times:
        return render_template("selecao.html", erro="Equipe inválida ou sem resultados."), 400
    opcoes = arquivos[ids[time]]
    alvos = [a for a in NOMES if a in opcoes]
    alvo = args.get("alvo", alvos[0])
    metodo = args.get("metodo", "Pearson")
    top = args.get("top", "5")
    escolhidos = args.getlist("comparar") if "comparar" in args or "enviado" in args else PADRAO
    if (alvo not in alvos or metodo not in TECNICAS or top not in ("3", "5", "10")
            or set(escolhidos) - set(TECNICAS)):
        return render_template("selecao.html", erro="Filtro inválido ou combinação indisponível."), 400
    try:
        d = ler(opcoes[alvo], time, alvo)
    except (OSError, EOFError, zlib.error, TypeError, ValueError, KeyError, AttributeError):
        return render_template("selecao.html", erro="Resultado offline indisponível ou incompleto.")
    metodos = d["metodos"]
    aviso = ""
    try:
        h = combinar(metodos, escolhidos)
    except ValueError as exc:
        aviso = str(exc)
        h = dict(linhas=[], ativos=[], vazios=[])
    top = int(top)
    linhas = [r for r in metodos[metodo]["linhas"] if r["pos"]]
    significancia = metodo in ("Individual", "Condicional")
    for r in linhas:
        r["medida"] = r["q"] if significancia else r["valor"]
    for r in h["linhas"]:
        r["recorrencia"] = sum(p <= top for p in r["posicoes"].values())
    vif = {r["var"]: r for r in metodos[VIF]["linhas"]}
    unidade_alvo = unidade(alvo)
    unidade_metrica = {"LASSO": f"{unidade_alvo} por DP de X", "Informação mútua": "nats",
                       "Random Forest": "fração da importância"}.get(metodo, "adimensional")
    return render_template("selecao.html", time=time, times=times, alvo=alvo, alvos=alvos,
                           avaliacao=avaliacao(ids[time], alvo, opcoes[alvo]), unidade=unidade,
                           unidade_alvo=unidade_alvo, unidade_metrica=unidade_metrica,
                           top=top, metodo=metodo, nomes=NOMES, tecnicas=TECNICAS, dados=d,
                           metodos=metodos, votos=VOTOS, escolhidos=escolhidos, h=h, aviso=aviso,
                           linhas=linhas, sig=significancia, vif=vif, diagnostico=VIF)
