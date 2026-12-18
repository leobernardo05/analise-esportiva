"""Formato compartilhado entre processamento offline e consulta Flask."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from compartilhado.caminhos import PROCESSADOS

PASTA = PROCESSADOS / "selecao"


def resumo(objeto):
    texto = json.dumps(objeto, sort_keys=True, ensure_ascii=False, allow_nan=False,
                       separators=(",", ":"))
    return sha256(texto.encode("utf-8")).hexdigest()


def empacotar(resultado, avaliacao):
    teste = dict(avaliacao, origem=resumo(resultado))
    return dict(resultado=resultado, avaliacao=teste, sha256=resumo(teste))


def conferir(item, equipe, alvo):
    d, teste = item["resultado"], item["avaliacao"]
    if (d["equipe"] != equipe or d["alvo"] != alvo or teste["origem"] != resumo(d)
            or item["sha256"] != resumo(teste) or teste["n"] != d["avaliacao"]):
        raise ValueError(f"Combinação inconsistente em {equipe}/{alvo}")
    return d, teste


def carregar(arquivo, equipe):
    with gzip.open(arquivo, "rt", encoding="utf-8") as f:
        dados = json.load(f)
    if (str(dados["Team_ID"]) + ".json.gz" != arquivo.name or dados["equipe"] != equipe
            or not isinstance(dados["alvos"], dict) or not dados["alvos"]):
        raise ValueError(f"Equipe inconsistente em {arquivo}")
    return dados["alvos"]


def gravar(arquivo, equipe, alvos):
    for alvo, item in alvos.items():
        conferir(item, equipe, alvo)
    dados = dict(Team_ID=int(arquivo.name.split(".")[0]), equipe=equipe, alvos=alvos)
    # A ordem original das chaves também determina a apresentação das tabelas.
    bruto = json.dumps(dados, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with NamedTemporaryFile(dir=arquivo.parent, suffix=".tmp", delete=False) as f:
        temporario = Path(f.name)
    try:
        temporario.write_bytes(gzip.compress(bruto.encode("utf-8"), mtime=0))
        temporario.replace(arquivo)
    finally:
        temporario.unlink(missing_ok=True)
