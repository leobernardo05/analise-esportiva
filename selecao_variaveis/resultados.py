"""Contrato de uma linha de resultado. Nenhuma técnica é executada aqui."""

from dataclasses import dataclass
from enum import Enum


class Metodo(str, Enum):
    PEARSON = "Pearson"
    SPEARMAN = "Spearman"
    SIGNIFICANCIA = "Significância estatística"
    VIF = "VIF"
    INFORMACAO_MUTUA = "Informação mútua"
    RANDOM_FOREST = "Random Forest Importance"
    LASSO = "LASSO"


@dataclass(frozen=True)
class Resultado:
    metodo: Metodo
    variavel: str
    valor_metrica: float | None
    posicao: int | None
    criterio_selecao: str
    status: str
    justificativa: str
    equipe: str = ""
    alvo: str = ""
    n: int = 0
    valor_p: float | None = None
    p_ajustado: float | None = None
    estatistica: float | None = None
    hipotese_nula: str = ""
    alfa: float | None = None
    analise: str = ""
    gl: int | None = None
    posicao_diagnostica: int | None = None
    pearson: float | None = None
    empates: bool = False
    parametros: tuple = ()

    @property
    def magnitude(self):
        return None if self.valor_metrica is None else abs(self.valor_metrica)

    @property
    def direcao(self):
        if self.metodo in (Metodo.VIF, Metodo.INFORMACAO_MUTUA, Metodo.RANDOM_FOREST) or self.valor_metrica is None:
            return None
        if self.valor_metrica == 0:
            return "nula"
        return "positiva" if self.valor_metrica > 0 else "negativa"

    @property
    def finalidade(self):
        if self.metodo == Metodo.VIF:
            return "diagnóstico de multicolinearidade"
        return "seleção de variáveis"

    def __post_init__(self):
        if self.metodo == Metodo.VIF and self.posicao is not None:
            raise ValueError("VIF não participa do ranking preditivo")
