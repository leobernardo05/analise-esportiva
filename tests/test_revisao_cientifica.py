from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.linear_model import lasso_path
from sklearn.preprocessing import StandardScaler

from app import app
from compartilhado.caminhos import ORIGINAL
from projeto3_web import catalogo, ler
from selecao_variaveis.auditar_lasso import alpha_max, comparar
from selecao_variaveis.avaliar import avaliar, metricas, verificar_estabilidade
from selecao_variaveis.dados import ESTATISTICAS, preparar_dados
from selecao_variaveis.arquivos import PASTA, carregar, gravar, resumo
from selecao_variaveis.processar import atualizar, valido


class RevisaoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a = preparar_dados(pd.read_csv(ORIGINAL), "Atlanta Hawks", "PTS")
        cls.arquivo = PASTA / "1610612737.json.gz"
        cls.m = carregar(cls.arquivo, "Atlanta Hawks")["PTS"]["resultado"]["metodos"]

    def test_pearson_cleveland(self):
        from selecao_variaveis.metodos.base_ml import janela
        from selecao_variaveis.metodos.pearson import pearson
        a = preparar_dados(pd.read_csv(ORIGINAL), "Cleveland Cavaliers", "TOV")
        linhas = pearson(janela(a, range(33), []))
        wl = next(r for r in linhas if r.variavel == "media_WL")
        self.assertAlmostEqual(wl.valor_p, 1)
        self.assertLessEqual(wl.valor_p, 1)
        self.assertAlmostEqual(wl.p_ajustado, 1)

    def test_grade_relativa(self):
        z = StandardScaler().fit_transform(self.a.x_treino)
        y = self.a.y_treino.to_numpy()
        valores, _, _ = lasso_path(z, y-y.mean(), alphas=22, eps=.001, max_iter=30000)
        np.testing.assert_allclose(valores, alpha_max(z, y)*np.geomspace(1, .001, 22))
        self.assertAlmostEqual(alpha_max(z, 10*y), 10*alpha_max(z, y))

    def test_comparacao_sem_avaliacao(self):
        params = self.m["LASSO"]["parametros"]
        treino = replace(self.a, x_avaliacao=None, y_avaliacao=None)
        fixa = comparar(treino, params, False)
        self.assertEqual(fixa["alpha"], params["alpha"])
        self.assertEqual(fixa["ativos"], 0)
        relativa = comparar(treino, params, True)
        self.assertLessEqual(relativa["alpha"], relativa["limite"])

    def test_metricas(self):
        y = np.array([1., 3.])
        m = metricas(y, np.array([1., 1.]))
        self.assertEqual(m["mae"], 1)
        self.assertAlmostEqual(m["rmse"], np.sqrt(2))
        self.assertEqual(m["r2"], -1)
        self.assertIsNone(metricas(y*0, y)["r2"])

    def test_regressao_fixa(self):
        a = avaliar(self.a, self.m)
        self.assertEqual(a["nomes"], ["TOV", "FGA", "FT_PCT"])
        self.assertAlmostEqual(a["modelo"]["mae"], 12.5227258931)
        self.assertAlmostEqual(a["referencia"]["rmse"], 15.4310447753)
        outro = avaliar(replace(self.a, y_avaliacao=self.a.y_avaliacao+10), self.m)
        self.assertEqual(a["nomes"], outro["nomes"])
        with self.assertRaises(ValueError):
            avaliar(replace(self.a, x_avaliacao=self.a.x_treino), self.m)

    def test_cobertura(self):
        arquivos = catalogo()
        for equipe, codigo in app.config["NBA_EQUIPES"].items():
            itens = carregar(arquivos[codigo], equipe)
            self.assertEqual(set(itens), set(ESTATISTICAS))
            for alvo, item in itens.items():
                dados, teste = ler(item, equipe, alvo)
                verificar_estabilidade(dados["metodos"])
                self.assertEqual(teste["n"], dados["avaliacao"])
                self.assertGreater(teste["inicio"], dados["fim_treino"])

    def test_integridade_logica(self):
        self.assertEqual(resumo({"a": 1, "b": 2}), resumo({"b": 2, "a": 1}))
        equipe = "Atlanta Hawks"
        for bloco, campo in (("resultado", "treino"), ("avaliacao", "n")):
            item = carregar(self.arquivo, equipe)["PTS"]
            item[bloco][campo] += 1
            with self.assertRaises(ValueError):
                ler(item, equipe, "PTS")

    def test_reuso_e_gravacao_atomica(self):
        equipe = "Atlanta Hawks"
        chave = carregar(self.arquivo, equipe)["PTS"]["resultado"]["assinatura"]
        with TemporaryDirectory() as pasta:
            destino = Path(pasta) / self.arquivo.name
            original = self.arquivo.read_bytes()
            destino.write_bytes(original)
            itens = carregar(destino, equipe)
            with patch("selecao_variaveis.processar.calcular") as calcular:
                self.assertEqual(atualizar(destino, equipe, ESTATISTICAS, chave, {}), 0)
                calcular.assert_not_called()
            with patch.object(Path, "replace", side_effect=OSError):
                with self.assertRaises(OSError):
                    gravar(destino, equipe, itens)
            self.assertEqual(destino.read_bytes(), original)
            self.assertEqual(list(Path(pasta).iterdir()), [destino])
            self.assertFalse(valido(itens["PTS"], equipe, "REB", chave))

    def test_recalcular_somente_alvo_danificado(self):
        import gzip
        import json

        equipe = "Atlanta Hawks"
        with TemporaryDirectory() as pasta:
            destino = Path(pasta) / self.arquivo.name
            dados = json.loads(gzip.decompress(self.arquivo.read_bytes()))
            original = carregar(self.arquivo, equipe)
            resultado = original["PTS"]["resultado"]
            dados["alvos"]["PTS"]["avaliacao"]["modelo"]["mae"] += 1
            destino.write_bytes(gzip.compress(json.dumps(dados).encode()))
            with patch("selecao_variaveis.processar.calcular", return_value=resultado) as calc:
                chave = resultado["assinatura"]
                self.assertEqual(atualizar(destino, equipe, ESTATISTICAS, chave, {}), 1)
                calc.assert_called_once_with(equipe, "PTS", chave, {})
            itens = carregar(destino, equipe)
            self.assertEqual(itens["REB"], original["REB"])
            self.assertAlmostEqual(itens["PTS"]["avaliacao"]["modelo"]["mae"], 12.5227258931)

    def test_interface(self):
        r = app.test_client().get("/selecao-variaveis?alvo=FT_PCT&metodo=Condicional")
        self.assertEqual(r.status_code, 200)
        for termo in ("proporção (0 a 1)", "ponto percentual", "Critérios de classificação",
                      "Votos", "RMSE", "Média móvel", "Pearson e Spearman"):
            self.assertIn(termo, r.text)
