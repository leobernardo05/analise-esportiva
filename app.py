"""Entrada WSGI do NBA Analytics para Flask e Vercel."""
from flask import Flask

from projeto1.dados import carregar_outliers, carregar_partidas, identificar_times
from projeto1.graficos import imagem_em_memoria as imagem_em_memoria
from projeto1.rotas import pagina_inicial
from clustering.web import bp_clustering
from clustering.comparacao import bp_comparacao
from clustering.equipes import bp_equipes
from projeto3_web import bp_selecao

app = Flask(__name__)
df = carregar_partidas()
ids_times = identificar_times(df)
app.config["NBA_EQUIPES"] = ids_times
resultados_outliers = carregar_outliers()


@app.context_processor
def contexto_escudos():
    return {"ids_times": ids_times}


@app.route("/")
def inicio():
    return pagina_inicial(df, resultados_outliers)


app.register_blueprint(bp_clustering)
app.register_blueprint(bp_comparacao)
app.register_blueprint(bp_equipes)
app.register_blueprint(bp_selecao)

if __name__ == "__main__":
    app.run(debug=True)
