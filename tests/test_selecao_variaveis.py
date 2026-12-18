import unittest
from pathlib import Path

import pandas as pd

from selecao_variaveis.dados import (
    ESTATISTICAS, FONTES, historicos, preparar_dados, selecionar_equipe,
)
from selecao_variaveis.resultados import Metodo, Resultado


class DadosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        caminho = Path(__file__).resolve().parents[1] / "data/original/stats_times_regular_final.csv"
        cls.dados = pd.read_csv(caminho)
        cls.time = "Atlanta Hawks"
        cls.jogos = selecionar_equipe(cls.dados, cls.time, "PTS")

    def preparar(self, dados, alvo="PTS"):
        return preparar_dados(dados, self.time, alvo)

    def test_ordem_e_equipes(self):
        h = historicos(self.dados.iloc[::-1])
        for equipe, jogos in self.dados.groupby("Team_ID"):
            bloco = h[h.Team_ID == equipe]
            self.assertTrue(bloco.iloc[:5].media_PTS.isna().all())
            anteriores = jogos.sort_values("GAME_DATE").iloc[:5]
            self.assertEqual(bloco.iloc[5].media_PTS, anteriores.PTS.mean())

    def test_presente_e_futuro(self):
        original = self.preparar(self.jogos)
        data = original.x_avaliacao.index[0]
        alterados = self.jogos.copy()
        indice = pd.to_datetime(alterados.GAME_DATE) >= data
        alterados.loc[indice, list(FONTES)] = 0
        novo = self.preparar(alterados)
        pd.testing.assert_frame_equal(original.x_treino, novo.x_treino)
        pd.testing.assert_series_equal(original.y_treino, novo.y_treino)
        pd.testing.assert_series_equal(original.medianas, novo.medianas)
        pd.testing.assert_series_equal(original.x_avaliacao.iloc[0], novo.x_avaliacao.iloc[0])
        self.assertNotEqual(original.x_avaliacao.media_PTS.iloc[1],
                            novo.x_avaliacao.media_PTS.iloc[1])

    def test_alvos_e_colunas(self):
        for alvo in ESTATISTICAS:
            with self.subTest(alvo=alvo):
                a = self.preparar(self.dados, alvo)
                self.assertLess(a.x_treino.index.max(), a.x_avaliacao.index.min())
                self.assertIn("media_" + alvo, a.x_treino)
                self.assertTrue(set(a.x_treino) <= {"media_" + c for c in FONTES})
                self.assertEqual(len(a.x_treino.columns), len(FONTES) - 2)
                self.assertTrue(a.x_treino.columns.equals(a.x_avaliacao.columns))
                self.assertTrue(a.x_treino.index.equals(a.y_treino.index))
                self.assertTrue(a.x_avaliacao.index.equals(a.y_avaliacao.index))
                self.assertEqual(a.y_treino.iloc[0], self.jogos[alvo].iloc[5])

    def test_ausencias_e_constantes(self):
        jogos = self.jogos.copy()
        jogos.loc[:60, "BLK"] = 0
        jogos["PF"] = float("nan")
        jogos.loc[10, "PTS"] = float("nan")
        jogos.loc[len(jogos)-2, "AST"] = float("nan")
        a = self.preparar(jogos)
        self.assertNotIn("media_BLK", a.x_treino)
        self.assertNotIn("media_PF", a.x_treino)
        self.assertEqual(a.x_avaliacao.media_AST.iloc[-1], a.x_treino.media_AST.median())
        self.assertEqual(len(a.y_treino) + len(a.y_avaliacao), len(jogos) - 6)
        self.assertFalse(a.x_treino.isna().any().any())

    def test_invalidos(self):
        for dados in (self.jogos.iloc[:8], self.jogos.iloc[:29],
                      self.jogos.iloc[:0], self.jogos.assign(PTS=1),
                      self.jogos.assign(GAME_DATE="2025-10-21"),
                      self.jogos.assign(Game_ID=1)):
            with self.assertRaises(ValueError):
                self.preparar(dados)
        for alvo in ("Team_ID", "WL", "W_PCT", "inexistente"):
            with self.assertRaises(ValueError):
                self.preparar(self.jogos, alvo)

    def test_vif(self):
        self.assertEqual(len(Metodo), 7)
        linha = Resultado(Metodo.VIF, "media_AST", None, None, "", "pendente", "")
        self.assertIn("multicolinearidade", linha.finalidade)
        with self.assertRaises(ValueError):
            Resultado(Metodo.VIF, "media_AST", None, 1, "", "pendente", "")
