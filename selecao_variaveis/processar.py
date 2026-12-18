"""Execute python -m selecao_variaveis.processar na raiz do projeto."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
from hashlib import sha256
from functools import lru_cache
from importlib.metadata import version
import json
import os
from pathlib import Path

from compartilhado.caminhos import ORIGINAL, PROCESSADOS

PASTA = PROCESSADOS / "selecao"
PRINCIPAIS = ("PTS", "REB", "AST", "STL", "BLK", "PF", "FG3M")


def assinatura():
    raiz = Path(__file__).parent
    fontes = [raiz / nome for nome in ("dados.py", "resultados.py", "estabilidade.py", "processar.py")]
    h = sha256(ORIGINAL.read_bytes().replace(b"\r\n", b"\n"))
    for p in fontes + sorted((raiz / "metodos").glob("*.py")):
        h.update(p.read_bytes().replace(b"\r\n", b"\n"))
    versoes = {n: version(n) for n in ("numpy", "scipy", "pandas", "scikit-learn")}
    h.update(json.dumps(versoes).encode())
    return h.hexdigest(), versoes


def calcular(equipe, alvo, chave, versoes):
    import pandas as pd
    from .dados import preparar_dados
    from .estabilidade import rankings, estabilidade
    from .metodos import reduzir, vif

    dados = pd.read_csv(ORIGINAL)
    a = preparar_dados(dados, equipe, alvo)
    reduzida, remocoes = reduzir(a)
    resultados = rankings(a)
    historico = estabilidade(a)
    metodos = {}
    for nome, linhas in resultados.items():
        registros = []
        for r in linhas:
            registros.append(dict(var=r.variavel.removeprefix("media_"),
                                  valor=r.valor_metrica, pos=r.posicao or r.posicao_diagnostica,
                                  p=r.valor_p, q=r.p_ajustado, status=r.status,
                                  motivo=r.justificativa, n=r.n, gl=r.gl))
        metodos[nome] = dict(linhas=registros, parametros=dict(linhas[0].parametros),
                             criterio=linhas[0].criterio_selecao, estabilidade=historico[nome])
    return dict(assinatura=chave, versoes=versoes, equipe=equipe, alvo=alvo,
                jogos=int((dados.TEAM_NAME == equipe).sum()), janela=5,
                treino=len(a.y_treino), avaliacao=len(a.y_avaliacao),
                fim_treino=str(a.y_treino.index[-1].date()), preditores=len(a.x_treino.columns),
                removidas=remocoes, excluidas={k:v for k,v in a.excluidas.items() if k.startswith("media_")},
                vif_final={r.variavel:r.valor_metrica for r in vif(reduzida)}, metodos=metodos)


def gerar(caminho, equipe, alvo, chave, versoes):
    from threadpoolctl import threadpool_limits
    import numpy
    import scipy.linalg
    with threadpool_limits(limits=1):
        resultado = calcular(equipe, alvo, chave, versoes)
    bruto = json.dumps(resultado, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    temporario = caminho.with_suffix(".tmp")
    temporario.write_bytes(gzip.compress(bruto.encode(), mtime=0))
    temporario.replace(caminho)


@lru_cache
def assinaturas_anteriores(chave):
    # Apenas pares auditados de versões que preservam todos os casos já válidos.
    mapa = Path(__file__).with_name("compatibilidade.json")
    return json.loads(mapa.read_text(encoding="utf-8")).get(chave, [])


def valido(arquivo, equipe, alvo, chave):
    try:
        d = json.loads(gzip.decompress(arquivo.read_bytes()))
        compativel = d["assinatura"] == chave or d["assinatura"] in assinaturas_anteriores(chave)
        return (compativel and d["equipe"] == equipe and d["alvo"] == alvo
                and len(d["metodos"]) == 8 and all(len(m["linhas"]) == d["preditores"]
                for m in d["metodos"].values()))
    except (OSError, EOFError, ValueError, KeyError, TypeError):
        return False


def main():
    import pandas as pd
    from .dados import ESTATISTICAS
    parser = argparse.ArgumentParser()
    parser.add_argument("--todos", action="store_true")
    parser.add_argument("--processos", type=int, default=4)
    args = parser.parse_args()
    alvos = ESTATISTICAS if args.todos else PRINCIPAIS
    for lib in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[lib] = "1"
    PASTA.mkdir(exist_ok=True)
    times = pd.read_csv(ORIGINAL).groupby("TEAM_NAME").Team_ID.first()
    chave, versoes = assinatura()
    tarefas = {}
    erros = 0
    with ProcessPoolExecutor(args.processos) as pool:
        for equipe, codigo in times.items():
            for alvo in alvos:
                arq = PASTA / f"{codigo}-{alvo}.json.gz"
                if not valido(arq, equipe, alvo, chave):
                    tarefas[pool.submit(gerar, arq, equipe, alvo, chave, versoes)] = (equipe, alvo)
        print(f"{len(times)*len(alvos)-len(tarefas)} reutilizados", flush=True)
        for i, tarefa in enumerate(as_completed(tarefas), 1):
            try:
                tarefa.result()
                estado = "OK"
            except Exception as exc:
                estado = f"FALHA {exc!r}"
                erros += 1
            print(f"{i}/{len(tarefas)}", *tarefas[tarefa], estado, flush=True)
    if erros:
        raise SystemExit(f"{erros} combinações falharam")


if __name__ == "__main__":
    main()
