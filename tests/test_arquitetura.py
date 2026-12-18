"""Regressões das fronteiras web, relatórios e processamento offline."""
from base64 import b64decode
from importlib import import_module
import re
import subprocess
import sys
import unittest

from flask import template_rendered
import pandas as pd

from app import app
from compartilhado.caminhos import ORIGINAL, RAIZ
from clustering.configuracao import METODOS, filtros
from clustering.dados import carregar_dados, carregar_equipes
from selecao_variaveis.dados import preparar_dados
from selecao_variaveis.estabilidade import rankings


class ArquiteturaTest(unittest.TestCase):
    def test_inicio_isolado(self):
        # Processo novo para que os imports dos demais testes não ocultem dependências.
        subprocess.run([sys.executable, "-c", (
            "import sys; from app import app; "
            "assert 'sklearn' not in sys.modules; "
            "assert 'selecao_variaveis' not in sys.modules; "
            "assert 'inicio' in app.view_functions"
        )], cwd=RAIZ, check=True)
        mapa = {r.rule: r.endpoint for r in app.url_map.iter_rules()}
        self.assertEqual(mapa["/"], "inicio")
        self.assertEqual(mapa["/clustering"], "clustering.pagina_clustering")
        self.assertEqual(mapa["/clustering/comparar"], "comparacao_clustering.pagina_comparativa")
        self.assertEqual(mapa["/clustering/equipes"], "equipes_clustering.pagina_equipes")

    def test_processamento_offline(self):
        for modulo in ("kmeans", "modelos", "equipes"):
            script = import_module("clustering.processar_" + modulo)
            self.assertTrue(callable(script.main))
        for atribuicoes, perfis, metricas in (carregar_dados(), carregar_equipes()):
            for tabela in (atribuicoes, perfis, metricas):
                self.assertEqual(set(tabela.modelo), set(METODOS))
                for nome, grupo in tabela.groupby("modelo"):
                    self.assertEqual(set(grupo.k), {0} if nome == "DBSCAN" else {2, 3, 4})
        self.assertEqual(filtros({"k": "inválido", "variavel": "?"}), (3, "pontos"))

    def pagina(self, rota, **args):
        dados = {}

        def capturar(sender, template, context, **kwargs):
            dados.update(context)

        with template_rendered.connected_to(capturar, app):
            resposta = app.test_client().get(rota, query_string=args)
        self.assertEqual(resposta.status_code, 200)
        html = resposta.get_data(as_text=True)
        self.assertIn("<table", html)
        self.assertIn('href="/#estatisticas"', html)
        self.assertIn('href="/clustering/equipes"', html)
        self.assertIn("/static/css/style.css", html)
        for chave, valor in args.items():
            self.assertEqual(dados[chave], valor)
        figuras = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
        self.assertEqual(len(set(figuras)), 3 if rota == "/" else 7)
        for figura in figuras:
            png = b64decode(figura, validate=True)
            self.assertTrue(png.startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertIn(b"IEND", png[-12:])
        if rota != "/":
            self.assertIn('id="dados-completos-grupos"', html)
            self.assertIn("/static/js/visualizador-clustering.js", html)
            self.assertIn("/static/css/clustering.css", html)
            for destino in re.findall(r'aria-controls="(grafico-[^"]+)"', html):
                self.assertIn(f'id="{destino}"', html)
        return dados

    def test_indicadores_e_filtros(self):
        dados = self.pagina("/", time="Boston Celtics", variavel="AST")
        original = pd.read_csv(ORIGINAL)
        valores = original.loc[original.TEAM_NAME == dados["time"], "AST"]
        self.assertAlmostEqual(dados["resumo_boxplot"]["media"], valores.mean())
        self.assertEqual(dados["total_jogos_time"], len(valores))
        self.assertIn("Boston Celtics", dados["ids_times"])

    def test_graficos_e_tabelas(self):
        opcoes = dict(time="Boston Celtics", k=2)
        a = self.pagina("/clustering", variavel="pontos", **opcoes)
        b = self.pagina("/clustering", variavel="assistencias", **opcoes)
        self.assertEqual(a["perfis"], b["perfis"])
        self.assertEqual(a["graficos"]["scatter"], b["graficos"]["scatter"])
        self.assertNotEqual(a["graficos"]["boxplot"], b["graficos"]["boxplot"])
        self.pagina("/clustering/comparar", modelo="GMM", k=4, variavel="bloqueios")
        equipes = self.pagina("/clustering/equipes", modelo="Espectral", k=3, variavel="pontos")
        self.assertEqual(equipes["n_equipes"], 30)
        self.assertEqual(equipes["tabelas"]["equipes"].count("<tr>"), 30)

    def test_referencia_atlanta(self):
        amostras = preparar_dados(pd.read_csv(ORIGINAL), "Atlanta Hawks", "PTS")
        r = rankings(amostras)
        self.assertEqual(len({linha.metodo for grupo in r.values() for linha in grupo}), 7)
        self.assertAlmostEqual(r["Pearson"][0].valor_metrica, .2460254781)
        self.assertAlmostEqual(r["Spearman"][0].valor_metrica, .2985754612)
        self.assertAlmostEqual(r["VIF diagnóstico"][-1].valor_metrica, 525.1112562, places=5)
        self.assertEqual(sum(v.valor_p is not None for v in r["Condicional"]), 14)
        self.assertTrue(all(v.valor_metrica == 0 and v.posicao is None for v in r["LASSO"]))
