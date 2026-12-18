"""Caminhos independentes do diretório de execução."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
ORIGINAL = RAIZ / "data" / "original" / "stats_times_regular_final.csv"
PROCESSADOS = RAIZ / "data" / "processed"
