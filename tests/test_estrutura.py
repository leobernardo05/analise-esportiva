from pathlib import Path
import unittest

from app import app


RAIZ = Path(__file__).resolve().parents[1]


class EstruturaTest(unittest.TestCase):
    def test_css_publicado(self):
        for pasta, extensao in (("css", "*.css"), ("js", "*.js")):
            for fonte in (RAIZ / "static" / pasta).glob(extensao):
                with self.subTest(arquivo=fonte.name):
                    publicado = RAIZ / "public" / fonte.relative_to(RAIZ)
                    self.assertEqual(fonte.read_bytes(), publicado.read_bytes())

    def test_templates_e_estaticos(self):
        for nome in app.jinja_env.list_templates():
            with self.subTest(template=nome):
                app.jinja_env.get_template(nome)
        cliente = app.test_client()
        for arquivo in ("css/style.css", "css/clustering.css", "css/selecao.css", "js/visualizador-clustering.js"):
            with cliente.get("/static/" + arquivo) as resposta:
                self.assertEqual(resposta.status_code, 200)
                self.assertEqual(resposta.data, (RAIZ / "static" / arquivo).read_bytes())
