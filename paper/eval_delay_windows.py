"""Zero-shot laboratory-delay sweep on the already trained Rio per-case PPO.

The policy was trained with a five-day laboratory delay. This script changes
only lab_delay_days at evaluation time and compares the trained policy with
the clinician-guided sequential baseline on the same outbreak seeds.

Usage (from the repo root, project virtualenv):
    python paper/eval_delay_windows.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

from experiments import robustez as R  # noqa: E402
from experiments.evaluate import _make_runner  # noqa: E402
from dengue_envs.wrappers import make_env  # noqa: E402
from agents.ppo.agent import PPOAgentRunner  # noqa: E402

ATRASOS = (1, 2, 5, 7, 10, 14)
SEEDS_SURTO = (3001, 3002, 3003, 3004, 3005)
SEEDS_TREINO = (45, 46, 47, 48, 49)
SAIDA = _RAIZ / "paper" / "img" / "delay_windows.csv"


def _linha(agente: str, atraso: int, seed: int, m: dict) -> dict:
    return {
        "agente": agente,
        "atraso_dias": atraso,
        "seed": seed,
        "recompensa": m["recompensa"],
        "acuracia": m["acuracia"],
        "exames": m["exames"],
        "casos": m["casos"],
        "sensibilidade_dengue": m.get("sensibilidade_dengue"),
        "especificidade_dengue": m.get("especificidade_dengue"),
    }


def _episodio(runner, env, seed: int) -> dict:
    base = R.roda_episodio(runner, env, seed)
    metricas = env.unwrapped.get_episode_metrics()
    base["sensibilidade_dengue"] = float(metricas["Sensibilidade (Dengue)"])
    base["especificidade_dengue"] = float(metricas["Especificidade"])
    return base


def main() -> None:
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    linhas = []
    # Baseline does not depend on a checkpoint. One pass per delay.
    for atraso in ATRASOS:
        cfg = R.config_ambiente("teste_rio", lab_delay_days=int(atraso))
        env = make_env(cfg)
        regra = _make_runner("sequencial_clinico", {})
        t0 = time.perf_counter()
        for seed in SEEDS_SURTO:
            linhas.append(_linha("baseline", atraso, seed, _episodio(regra, env, seed)))
        print(f"baseline delay={atraso} in {time.perf_counter() - t0:.1f}s", flush=True)
        env.close()
        pd.DataFrame(linhas).to_csv(SAIDA, index=False)

    for st in SEEDS_TREINO:
        caminho = _RAIZ / "results" / "ppo_v6" / f"rio_C_s{st}" / "policy_final.pth"
        runner = PPOAgentRunner(policy_path=str(caminho), device="cpu")
        for atraso in ATRASOS:
            cfg = R.config_ambiente("teste_rio", lab_delay_days=int(atraso))
            env = make_env(cfg)
            t0 = time.perf_counter()
            for seed in SEEDS_SURTO:
                linhas.append(_linha(f"ppo_rio_s{st}", atraso, seed, _episodio(runner, env, seed)))
            env.close()
            print(f"ppo s{st} delay={atraso} in {time.perf_counter() - t0:.1f}s", flush=True)
            pd.DataFrame(linhas).to_csv(SAIDA, index=False)
    print("wrote", SAIDA, flush=True)


if __name__ == "__main__":
    main()
