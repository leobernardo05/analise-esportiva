import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from selecao_variaveis.dados import Amostras, preparar_dados
from selecao_variaveis.estabilidade import estabilidade, rankings
from selecao_variaveis.metodos import (
    informacao_mutua, lasso, random_forest, reduzir, significancia, vif,
)
from selecao_variaveis.metodos.base_ml import janela


def amostra(y, **x):
    return Amostras(pd.DataFrame(x), pd.Series(y, name="PTS"), None, None, {}, None)


class EtapaTresTest(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(123)
        self.x, self.z = self.rng.normal(size=(2, 250))

    def test_dependencia(self):
        for y in (self.x, self.x**2):
            a = amostra(y, sinal=self.x, independente=self.z)
            for metodo in (informacao_mutua, random_forest):
                r = metodo(a)
                self.assertEqual(r, metodo(a))
                self.assertEqual(r[0].variavel, "sinal")
                self.assertGreater(r[0].valor_metrica, r[1].valor_metrica)
                self.assertIsNone(r[0].direcao)

    def test_lasso_escala_e_zeros(self):
        def ajustar(escala):
            return lasso(amostra(-3*self.x, sinal=self.x*escala, ruido=self.z))
        r, s = ajustar(1)
        self.assertAlmostEqual(r.valor_metrica, -3*self.x.std(), places=4)
        self.assertAlmostEqual(r.valor_metrica, ajustar(100)[0].valor_metrica)
        self.assertEqual(s.status, "eliminada")
        self.assertIsNone(s.posicao)
        self.assertIn("alpha", dict(r.parametros))

    def test_reducao(self):
        a = amostra(self.x + self.rng.normal(size=250), media_PTS=self.x,
                    copia=2*self.x, quase=self.x+.01*self.z, livre=self.rng.normal(size=250))
        b, removidas = reduzir(a)
        self.assertEqual(set(removidas), {"copia", "quase"})
        self.assertIn("media_PTS", b.x_treino)
        self.assertLessEqual(vif(b)[-1].valor_metrica, 10)
        r = significancia(a, reduzir_colinearidade=True)
        self.assertEqual(sum(v.analise == "individual" for v in r), 4)
        self.assertEqual(sum(v.valor_p is not None for v in r[4:]), 2)
        self.assertEqual(a.x_treino.shape[1], 4)

    def test_insuficiencia_e_constantes(self):
        a = amostra(self.x[:5], x=self.z[:5])
        self.assertEqual(estabilidade(a)["status"], "inviável")
        for metodo in (lasso, random_forest, informacao_mutua):
            self.assertIsNone(metodo(a)[0].posicao)
            x = self.x.copy()
            x[0] = np.nan
            r = metodo(amostra(self.x, constante=np.ones(len(x)), x=x))
            self.assertEqual(r[0].variavel, "x")
            self.assertEqual(r[-1].status, "indefinido")

    def test_imputacao_por_janela(self):
        a = amostra(range(30), x=[np.nan]+list(range(1, 30)))
        b = janela(a, range(12), range(12, 16))
        self.assertEqual(b.x_treino.x.iloc[0], 6)
        self.assertLess(b.x_treino.index.max(), b.x_avaliacao.index.min())

    def test_estabilidade(self):
        a = amostra(self.x[:56], sinal=self.x[:56], ruido=self.z[:56])
        s = estabilidade(a, top=1)
        for nome in ("Pearson", "Random Forest", "Informação mútua", "LASSO"):
            self.assertEqual(s[nome]["treinos"], (20, 32, 44))
            self.assertEqual(s[nome]["frequencias"]["sinal"], 1)
            self.assertEqual(s[nome]["jaccard"], 1)

    def test_isolamento(self):
        caminho = Path(__file__).resolve().parents[1] / "data/original/stats_times_regular_final.csv"
        dados = pd.read_csv(caminho)
        for time, alvo in (("Atlanta Hawks", "PTS"), ("Boston Celtics", "REB")):
            a = preparar_dados(dados, time, alvo)
            antes = rankings(a)
            a.x_avaliacao = a.y_avaliacao = None
            self.assertEqual(antes, rankings(a))
            for lista in antes.values():
                self.assertTrue(all(r.equipe == time and r.alvo == alvo and r.parametros
                                    for r in lista))
                self.assertEqual(set(a.x_treino), {r.variavel for r in lista})
