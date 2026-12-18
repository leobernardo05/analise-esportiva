import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from selecao_variaveis.dados import Amostras, preparar_dados
from selecao_variaveis.metodos import pearson, significancia, spearman, vif
from selecao_variaveis.metodos.comum import ordenar
from selecao_variaveis.resultados import Metodo, Resultado


def amostra(y, **colunas):
    return Amostras(pd.DataFrame(colunas), pd.Series(y, name="y"), None, None, {}, None)


class MetodosTest(unittest.TestCase):
    def test_linear(self):
        x = np.arange(-4., 5.)
        linhas = pearson(amostra(x, b=-x, a=x, c=x**2))
        self.assertEqual([r.variavel for r in linhas], ["a", "b", "c"])
        np.testing.assert_allclose([r.valor_metrica for r in linhas], [1, -1, 0], atol=1e-14)
        self.assertEqual(linhas[1].direcao, "negativa")

    def test_postos(self):
        x = np.array([0, 0, 1, 2, 3, 4])
        r = spearman(amostra(x**3, x=x))[0]
        self.assertTrue(r.empates)
        self.assertAlmostEqual(r.valor_metrica, 1)
        self.assertLess(r.pearson, r.valor_metrica)

    def test_ausentes(self):
        a = amostra([1, 2, 3, 4], constante=[1]*4, curta=[1, np.nan, 2, np.inf],
                    parcial=[1, 2, 3, np.nan])
        for metodo in (pearson, spearman):
            r, c, d = metodo(a)
            self.assertEqual((r.n, d.n), (3, 2))
            self.assertIsNone(c.valor_p)
            self.assertIsNone(d.posicao)
        self.assertIsNone(next(r for r in vif(a) if r.variavel == "constante").valor_metrica)

    def test_bh(self):
        linhas = [Resultado(Metodo.SIGNIFICANCIA, str(i), 0, None, "", "", "",
                            valor_p=p, alfa=.05) for i, p in enumerate([.04, .01, .03, .002])]
        r = ordenar(linhas, True)
        np.testing.assert_allclose([v.p_ajustado for v in r], [.008, .02, .04, .04])
        self.assertEqual([v.variavel for v in r], ["3", "1", "2", "0"])

    def test_ortogonal(self):
        x = np.array([-1, -1, 1, 1]*2)
        z = np.array([-1, 1, -1, 1]*2)
        a = amostra(5 + 2*x - z + x*z, x=x, z=z)
        np.testing.assert_allclose([r.valor_metrica for r in vif(a)], [1, 1])
        r, s = significancia(a)[2:]
        np.testing.assert_allclose([r.valor_metrica, s.valor_metrica], [2, -1])
        self.assertEqual(r.gl, 5)
        self.assertAlmostEqual(r.estatistica, 2*np.sqrt(5))
        self.assertLess(r.valor_p, s.valor_p)

    def test_bloqueios(self):
        x = np.arange(12.)
        for z in (2*x, x + .01*x**2):
            a = amostra(x**3, x=x, z=z)
            for r in vif(a):
                self.assertGreater(r.valor_metrica, 10)
                self.assertIsNone(r.posicao)
                self.assertEqual(r.posicao_diagnostica is None, np.array_equal(z, 2*x))
            for r in significancia(a)[2:]:
                self.assertIsNone(r.valor_metrica)
                self.assertIsNone(r.valor_p)
        for a in (amostra(x, x=x), amostra(x[:2], x=x[:2])):
            self.assertIsNone(significancia(a)[-1].valor_p)

    def test_equipes_e_isolamento(self):
        arquivo = Path(__file__).resolve().parents[1] / "data/original/stats_times_regular_final.csv"
        dados = pd.read_csv(arquivo)
        for equipe, alvo in (("Atlanta Hawks", "PTS"), ("Boston Celtics", "REB")):
            a = preparar_dados(dados, equipe, alvo)
            indice = a.x_treino.index.copy()
            for metodo in (pearson, spearman, significancia, vif):
                antes = metodo(a)
                a.x_avaliacao += 100
                a.y_avaliacao += 100
                self.assertEqual(antes, metodo(a))
                self.assertTrue(all((r.equipe, r.alvo) == (equipe, alvo) for r in antes))
                self.assertEqual({r.variavel for r in antes}, set(a.x_treino))
                self.assertTrue(indice.equals(a.x_treino.index))
            a.x_treino = a.x_treino.iloc[::-1]
            with self.assertRaises(ValueError):
                pearson(a)
