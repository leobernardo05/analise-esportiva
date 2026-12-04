import re
import unittest
from pathlib import Path

import pandas as pd

from app import app
from clustering.interpretacao import perfis_descritivos, questoes_equipes


class RevisaoClusteringTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = app.test_client()
        pasta = Path(__file__).resolve().parents[1] / "data" / "processed" / "clustering"
        cls.atribuicoes = pd.read_csv(pasta / "equipes_atribuicoes.csv")
        cls.perfis = pd.read_csv(pasta / "equipes_perfis.csv")

    def test_rotas_e_visualizadores(self):
        for rota in ("/", "/clustering", "/clustering/comparar", "/clustering/equipes"):
            with self.subTest(rota=rota):
                resposta = self.client.get(rota)
                self.assertEqual(resposta.status_code, 200)
                html = resposta.get_data(as_text=True)
                if rota != "/":
                    self.assertEqual(html.count('aria-controls="grafico-'), 7)
                    self.assertEqual(html.count('src="data:image/png;base64,'), 7)
                if rota == "/clustering/equipes":
                    secao = html.split('class="questoes-pesquisa"', 1)[1]
                    self.assertEqual(secao.count('class="resposta-pesquisa"'), 6)

    def test_referencias_iguais_entre_configuracoes(self):
        resultados = []
        for modelo, k in (("K-Means", 2), ("Espectral", 4), ("DBSCAN", 0)):
            dados = self.atribuicoes.loc[self.atribuicoes.modelo.eq(modelo) & self.atribuicoes.k.eq(k)]
            perfis = self.perfis.loc[self.perfis.modelo.eq(modelo) & self.perfis.k.eq(k)]
            grupos, _ = perfis_descritivos(dados, perfis)
            pesquisa = questoes_equipes(dados, perfis, grupos, float("nan"))
            self.assertEqual(pesquisa["n_pares"], 30)
            self.assertAlmostEqual(pesquisa["referencia_pontos"], dados.pontos.mean())
            self.assertAlmostEqual(pesquisa["referencia_rebotes"], dados.rebotes_totais.mean())
            self.assertAlmostEqual(pesquisa["pearson"], dados.pontos.corr(dados.assistencias))
            esperadas = dados.loc[dados.pontos.lt(dados.pontos.mean()) &
                                  dados.rebotes_totais.gt(dados.rebotes_totais.mean()), "nome_time"]
            self.assertEqual({equipe["nome_time"] for equipe in pesquisa["contrastes"]}, set(esperadas))
            for grupo in grupos:
                nomes = dados.loc[dados.cluster.eq(grupo["rotulo"]), "nome_time"]
                self.assertEqual(grupo["equipes"], sorted(nomes))
            for grupo in pesquisa["mais_proximos"]:
                self.assertEqual(grupo["maior_desvio"], min(g["maior_desvio"] for g in grupos))
            resultados.append(pesquisa["pearson"])
        self.assertAlmostEqual(min(resultados), max(resultados))

    def test_dbscan_independe_de_k(self):
        for rota in ("/clustering/comparar", "/clustering/equipes"):
            secoes = []
            for k in (2, 4):
                resposta = self.client.get(rota, query_string={"modelo": "DBSCAN", "k": k})
                self.assertEqual(resposta.status_code, 200)
                html = resposta.get_data(as_text=True)
                self.assertIn("<b>N/D</b>", html)
                secoes.append(re.findall(r'src="data:image/png;base64,([^"]+)"', html))
            self.assertEqual(len(secoes[0]), 7)
            self.assertEqual(secoes[0], secoes[1])
