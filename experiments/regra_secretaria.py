"""Regra próxima da prática da vigilância (`secretaria`) nos quatro testes da matriz.

Testa todo caso nos primeiros 28 dias e, depois, uma amostra de 10%
(`agents/sequential/agent.py::HealthDepartmentAgentRunner`). Roda nos mesmos 30
surtos (3001-3030) do conjunto principal e grava
`results/v6_avaliacao/<teste>/secretaria.csv`, no formato das outras unidades,
para que a comparação use os resultados já calculados dos demais agentes.

Uso:
    python -m experiments.regra_secretaria --workers 6      # roda o que falta
    python -m experiments.regra_secretaria --analisa        # bootstrap
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from experiments.avaliacao_v7 import MATRIZ, SAIDA, SEEDS, SEEDS_TREINO  # noqa: E402

AGENTE = "secretaria"
GRUPO_DO_TESTE = {"teste_rio": "rio", "teste_recife_2016_sup": "recifesup",
                  "teste_recife_2021_sup": "recifesup", "teste_sintetico": "sintetico"}


CACHE = SAIDA / "_episodios_secretaria"


def _episodio(args):
    teste, seed = args
    cache = CACHE / f"{teste}_{seed}.json"
    if cache.exists():  # relançar retoma de onde parou
        return pd.read_json(cache, typ="series").to_dict()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from experiments import robustez as R
    from experiments.evaluate import _make_runner
    from dengue_envs.wrappers import make_env

    env = make_env(R.config_ambiente(teste))
    linha = {"agente": AGENTE, "teste": teste, "seed": seed}
    linha.update(R.roda_episodio(_make_runner(AGENTE, {}), env, seed))
    env.close()
    CACHE.mkdir(parents=True, exist_ok=True)
    pd.Series(linha).to_json(cache)
    return linha


def roda(workers: int) -> None:
    tarefas = [(t, s) for t in MATRIZ if not (SAIDA / t / f"{AGENTE}.csv").exists() for s in SEEDS]
    if not tarefas:
        return
    with ProcessPoolExecutor(workers) as ex:
        linhas = list(ex.map(_episodio, tarefas))
    df = pd.DataFrame(linhas)
    for t, g in df.groupby("teste"):
        g.sort_values("seed").to_csv(SAIDA / t / f"{AGENTE}.csv", index=False)


def analisa(n_replicas: int = 10_000) -> None:
    from experiments import bootstrap as B

    destino = SAIDA / "v7_secretaria"
    destino.mkdir(parents=True, exist_ok=True)
    for teste in MATRIZ:
        g = GRUPO_DO_TESTE[teste]
        partes = []
        for nome in (AGENTE, "clinical", "sequencial_clinico", "sequencial_confia_outro"):
            df = pd.read_csv(SAIDA / teste / f"{nome}.csv")
            partes.append(df.assign(braco=nome, seed_treino=0))
        for s in SEEDS_TREINO:
            df = pd.read_csv(SAIDA / teste / f"{g}_C_s{s}.csv")
            partes.append(df.assign(braco=f"C|{g}", seed_treino=s))
        tab = pd.concat(partes, ignore_index=True).rename(columns={"seed": "seed_aval"})
        comps = [(AGENTE, "clinical"), (AGENTE, "sequencial_clinico"), (f"C|{g}", AGENTE)]
        bracos, cmp_ = B.analisa(tab, comparacoes=comps, n_replicas=n_replicas)
        bracos.to_csv(destino / f"bracos_{teste}.csv", index=False)
        cmp_.to_csv(destino / f"comparacoes_{teste}.csv", index=False)
        with pd.option_context("display.width", 200):
            print(teste)
            print(bracos[["braco", "media", "media_lo", "media_hi", "metrica"]].round(3).to_string(index=False))
            print(cmp_[["x", "y", "diferenca", "dif_lo", "dif_hi", "metrica"]].round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--analisa", action="store_true")
    a = ap.parse_args()
    if not a.analisa:
        roda(a.workers)
    analisa()
