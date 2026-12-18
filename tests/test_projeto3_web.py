import gzip
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import app
from compartilhado.caminhos import RAIZ
from projeto3_web import catalogo, ler, TECNICAS
from selecao_variaveis.hibrido import combinar, normalizar, VIF
from selecao_variaveis.arquivos import carregar
from selecao_variaveis.processar import PRINCIPAIS, valido


def bloco(*pares):
    return {"linhas": [dict(var=v, pos=i, valor=x) for i, (v, x) in enumerate(pares, 1)]}


class HibridoTest(unittest.TestCase):
    def test_empate_e_magnitude(self):
        itens = bloco(("X", -.8), ("Y", .8), ("Z", .1))
        notas = normalizar("Pearson", itens["linhas"])
        self.assertEqual(notas["X"][1], notas["Y"][1])
        self.assertAlmostEqual(notas["X"][1], 2.5 / 3)
        self.assertAlmostEqual(notas["Z"][1], 1 / 3)

    def test_ausencias_e_vif(self):
        dados = {"Pearson": bloco(("X", .8), ("Y", .2)), "Spearman": bloco(("Y", .5)),
                 "LASSO": bloco(), VIF: bloco(("X", 1))}
        h = combinar(dados, list(dados))
        self.assertEqual(h["vazios"], ["LASSO"])
        self.assertEqual(h["ativos"], ["Pearson", "Spearman"])
        self.assertEqual([r["nota"] for r in h["linhas"]], [.75, .5])
        self.assertEqual(h["linhas"][1]["posicoes"], {"Pearson": 1})
        self.assertEqual(combinar(dados, ["Pearson", "LASSO"])["linhas"], [])
        with self.assertRaises(ValueError):
            combinar(dados, ["Pearson", "Pearson", VIF])

    def test_desempate_final(self):
        d = {"Pearson": bloco(("B", .9), ("A", .4)), "Spearman": bloco(("A", .8), ("B", .5))}
        self.assertEqual(combinar(d, list(d))["linhas"][0]["var"], "A")


class ProjetoWebTest(unittest.TestCase):
    def get(self, **params):
        return app.test_client().get("/selecao-variaveis", query_string=params)

    def test_catalogo_e_integridade(self):
        arquivos = catalogo()
        self.assertEqual(len(arquivos), 30)
        for time, codigo in app.config["NBA_EQUIPES"].items():
            itens = carregar(arquivos[codigo], time)
            self.assertTrue(set(PRINCIPAIS).issubset(itens))
            for alvo, arquivo in itens.items():
                d, _ = ler(arquivo, time, alvo)
                self.assertTrue(valido(arquivo, time, alvo, d["assinatura"]))
                self.assertFalse(valido(arquivo, time, alvo, "assinatura antiga"))
                self.assertEqual(d["treino"] + d["avaliacao"] + d["janela"], d["jogos"])
                for m in d["metodos"].values():
                    pos = [r["pos"] for r in m["linhas"] if r["pos"]]
                    self.assertEqual(pos, list(range(1, len(pos)+1)))
                    self.assertTrue(all(r["n"] <= d["treino"] for r in m["linhas"]))

    def test_sem_dados(self):
        with TemporaryDirectory() as pasta, patch("projeto3_web.PASTA", Path(pasta)):
            self.assertIn("indisponíveis", self.get().text)
            arquivo = Path(pasta) / "1610612737.json.gz"
            for conteudo in (b"corrompido", gzip.compress(json.dumps({}).encode())):
                arquivo.write_bytes(conteudo)
                self.assertIn("incompleto", self.get().text)

    def test_atlanta(self):
        html = self.get().text
        for trecho in ("0,2460", "525,1113", "0,9559", "Sem candidatos em LASSO"):
            self.assertIn(trecho, html)
        self.assertIn("0,2986", self.get(metodo="Spearman").text)
        html = self.get(metodo="LASSO", top=10).text
        self.assertIn("Nenhum coeficiente ativo", html)
        self.assertNotIn('id="ranking-individual"', html)
        self.assertIn("Zerados", html)

    def test_metodos_e_top(self):
        for metodo in TECNICAS:
            self.assertEqual(self.get(metodo=metodo).status_code, 200)
        for top in (3, 5, 10):
            html = self.get(time="Boston Celtics", alvo="REB", metodo="Random Forest", top=top).text
            self.assertIn("Boston Celtics · REB", html)
            for tipo in ("individual", "hibrido"):
                corpo = re.search(f'id="ranking-{tipo}".*?<tbody>(.*?)</tbody>', html, re.S)
                self.assertEqual(corpo[1].count("<tr>"), top)

    def test_filtros(self):
        for k in ("time", "alvo", "top", "metodo", "comparar"):
            self.assertEqual(self.get(**{k: "../invalido"}).status_code, 400)
        self.assertIn("Escolha ao menos dois", self.get(comparar=["Pearson", VIF]).text)
        self.assertIn("dois rankings", self.get(comparar=["Pearson", "LASSO"]).text)

    def test_sintese_dinamica(self):
        for time, alvo, metodo, esperado in (
            ("Atlanta Hawks", "PTS", "Pearson", "reduziu a raiz do erro"),
            ("Boston Celtics", "REB", "Random Forest", "superou a média móvel"),
            ("Chicago Bulls", "AST", "Condicional", "teve erros maiores"),
            ("Atlanta Hawks", "OREB", "Condicional", "AST atinge o nível"),
            ("Atlanta Hawks", "PTS", "LASSO", "faltaram listas válidas"),
            ("Atlanta Hawks", "BLK", "LASSO", "maior coeficiente ativo"),
        ):
            with self.subTest(time=time, alvo=alvo, metodo=metodo):
                html = self.get(time=time, alvo=alvo, metodo=metodo).text
                self.assertIn(esperado, html)
                self.assertLess(html.index('class="sintese"'), html.index('id="individual"'))
                self.assertIn("Todos os preditores e justificativas", html)
                self.assertIn("Posições por método", html)

    def test_servidor_leve(self):
        subprocess.run([sys.executable, "-c", (
            "import sys; from app import app; "
            "assert app.test_client().get('/selecao-variaveis').status_code == 200; "
            "assert not {'sklearn', 'selecao_variaveis.metodos', 'selecao_variaveis.processar'}"
            ".intersection(sys.modules)"
        )], cwd=RAIZ, check=True)
