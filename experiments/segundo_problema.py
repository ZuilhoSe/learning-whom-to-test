"""Segundo problema: manutenção com inspeção de resultado atrasado, intercalação ajustável.

Pergunta que responde (revisão para a NMI): o ganho do crédito por caso (braço C)
sobre o PPO padrão (braço A) é próprio da dengue, ou aparece em qualquer problema
em que um decisor intercala decisões sobre muitas entidades cujos desfechos chegam
com atraso? E ele cresce com o grau de intercalação?

O problema (deliberadamente fora da saúde):
- Equipamentos chegam com um alarme ao longo do episódio, `taxa` por dia, até somar
  `n_unidades`. Cada um está com defeito (prob. `p_defeito`) ou não; o decisor vê só
  a intensidade do alarme s, que é mais alta, em média, nos defeituosos.
- Ações: inspecionar (custo, laudo volta depois de `atraso` dias, com sensibilidade e
  especificidade), consertar ou liberar. Depois do laudo a unidade volta à fila e é
  obrigatório consertar ou liberar (máscara de ação).
- Consertar um defeituoso rende +10; consertar um bom custa -5 (serviço inútil).
  Liberar um bom rende +5; liberar um defeituoso custa -30, mas essa falha só é paga
  quando acontece, em média `media_falha` dias depois, no meio das decisões sobre
  outras unidades — o mesmo tipo de atraso que o desfecho de um caso de dengue.
- Um passo é uma decisão sobre uma unidade; o dia avança quando as decisões do dia
  acabam. Unidades por dia × atraso = quantas decisões alheias separam o pedido de
  inspeção do laudo. A varredura muda só a `taxa`, com o mesmo total de unidades.

A interface de crédito é a do ambiente da dengue (`info`: case_id, day, r_case,
case_done, episode_uid), então os braços A, C, D e R são as MESMAS classes de
`agents/ppo/credit.py` usadas no artigo, com os mesmos hiperparâmetros.

O ótimo exato entre as políticas que veem só a unidade é calculado por integração
numérica sobre s (cada unidade é um problema separado), e cada braço é reportado
como fração desse ótimo.

Uso:
    python -m experiments.segundo_problema --workers 8          # treina e avalia a grade
    python -m experiments.segundo_problema --analisa            # tabela + bootstrap
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

SAIDA = _RAIZ / "results" / "segundo_problema"
TAXAS = (1, 4, 16, 64)          # unidades por dia
BRACOS = ("A", "C", "D", "R")
MODO = {"A": "gae", "C": "per_case", "D": "case_reward", "R": "rrd"}
SEEDS = (45, 46, 47, 48, 49)
SEEDS_AVAL = tuple(range(5001, 5031))
INSPECIONAR, CONSERTAR, LIBERAR = 0, 1, 2

# Calibrado para que escolher quem inspecionar importe: o ótimo inspeciona 54% das
# unidades e vale 1,86 por unidade; nunca inspecionar vale 1,05 e inspecionar todas 1,00.
# Deixar passar um defeito é o erro mais caro, como descartar uma arbovirose.
PARAM = dict(n_unidades=300, p_defeito=0.3, atraso=5, media_falha=10.0, custo=4.0,
             sens=0.90, espec=0.95, r_conserta_def=10.0, r_conserta_bom=-5.0,
             r_libera_bom=5.0, r_libera_def=-30.0, alarme_def=(3.0, 2.0), alarme_bom=(2.0, 3.0))
ESCALA = 0.1   # reward_scale do artigo


class ManutencaoEnv(gym.Env):
    """Uma decisão por passo; o dia avança quando acabam as decisões do dia."""

    metadata: dict = {}
    # Contador da CLASSE: os 8 ambientes de um DummyVectorEnv vivem no mesmo processo, e um
    # contador por instância repetiria o episode_uid entre eles (o crédito por caso e o RRD
    # agrupam transições por esse identificador).
    _episodios = itertools.count(1)

    def __init__(self, taxa: float, escala: float = ESCALA, semente=None, **kw):
        self.p = {**PARAM, **kw}
        self.taxa = float(taxa)
        self.escala = float(escala)
        self.observation_space = spaces.Dict({
            "context": spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32),
            "mask": spaces.MultiBinary(3),
        })
        self.action_space = spaces.Discrete(3)
        self._uid = 0
        self.rng = np.random.default_rng(semente)

    # -- episódio
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        p, rng = self.p, self.rng
        n = p["n_unidades"]
        self.defeito = rng.random(n) < p["p_defeito"]
        a_d, b_d = p["alarme_def"]
        a_b, b_b = p["alarme_bom"]
        self.alarme = np.where(self.defeito, rng.beta(a_d, b_d, n), rng.beta(a_b, b_b, n))
        # chegadas: `taxa` por dia em média, até completar n
        dias, dia, k = np.empty(n, int), 0, 0
        while k < n:
            m = min(n - k, rng.poisson(self.taxa))
            dias[k:k + m] = dia
            k += m
            dia += 1
        self.chegada = dias
        self.horizonte = int(dias.max()) + p["atraso"] + 3 * int(p["media_falha"]) + 2
        self.inspecionado = np.zeros(n, bool)
        self.laudo = np.zeros(n, int)          # 0 nenhum, 1 positivo, 2 negativo
        self.volta = {}                         # dia -> unidades cujo laudo chega
        self.falhas = {}                        # dia -> soma das falhas a pagar
        self.feito = np.zeros(n, bool)
        self.t = 0
        self.episode_uid = (os.getpid() << 24) + next(ManutencaoEnv._episodios)
        self.acertos = 0
        self.inspecoes = 0
        self._prepara_dia()
        r0 = self._avanca_vazios()
        assert r0 == 0.0
        return self._obs(), {}

    def _prepara_dia(self):
        hoje = list(np.flatnonzero(self.chegada == self.t)) + self.volta.pop(self.t, [])
        self.rng.shuffle(hoje)
        self.fila = [int(u) for u in hoje if not self.feito[u]]

    def _avanca_dia(self) -> float:
        self.t += 1
        r = self.falhas.pop(self.t, 0.0)
        self._prepara_dia()
        return r

    def _avanca_vazios(self) -> float:
        r = 0.0
        while not self.fila and self.t < self.horizonte:
            r += self._avanca_dia()
        return r

    def _obs(self):
        if not self.fila:
            return {"context": np.zeros(5, np.float32), "mask": np.ones(3, np.int8)}
        u = self.fila[0]
        lp = self.laudo[u]
        ctx = np.array([self.alarme[u], float(self.inspecionado[u]), float(lp == 1), float(lp == 2),
                        min(1.0, self.t / max(1, self.horizonte))], np.float32)
        mask = np.array([0 if self.inspecionado[u] else 1, 1, 1], np.int8)
        return {"context": ctx, "mask": mask}

    def step(self, acao: int):
        p = self.p
        u = self.fila.pop(0)
        dia = self.t
        acao = int(acao)
        if acao == INSPECIONAR and self.inspecionado[u]:
            acao = CONSERTAR  # máscara violada (não deveria acontecer)
        r_imediata, r_caso = 0.0, 0.0
        if acao == INSPECIONAR:
            self.inspecionado[u] = True
            self.inspecoes += 1
            pos = self.rng.random() < (p["sens"] if self.defeito[u] else 1 - p["espec"])
            self.laudo[u] = 1 if pos else 2
            self.volta.setdefault(dia + p["atraso"], []).append(u)
            r_imediata = r_caso = -p["custo"]
        else:
            self.feito[u] = True
            if acao == CONSERTAR:
                r_imediata = p["r_conserta_def"] if self.defeito[u] else p["r_conserta_bom"]
                self.acertos += int(self.defeito[u])
            else:
                if self.defeito[u]:
                    quando = dia + 1 + int(self.rng.geometric(1.0 / p["media_falha"]))
                    self.falhas[quando] = self.falhas.get(quando, 0.0) + p["r_libera_def"]
                    r_caso = p["r_libera_def"]   # a falha, atribuída à decisão que a causou
                else:
                    r_imediata = p["r_libera_bom"]
                    self.acertos += 1
            r_caso += r_imediata
        r_dia = 0.0
        if not self.fila:
            r_dia = self._avanca_dia() + self._avanca_vazios()
        fim = self.t >= self.horizonte or (self.feito.all() and not self.falhas)
        if fim:  # falhas ainda agendadas vencem no fim
            r_dia += sum(self.falhas.values())
            self.falhas = {}
        info = {"case_id": u + 1, "day": dia, "r_case": r_caso, "case_done": bool(self.feito[u]),
                "episode_uid": self.episode_uid}
        return self._obs(), (r_imediata + r_dia) * self.escala, bool(fim), False, info


# ---------------------------------------------------------------- ótimo por unidade

def posterior(s: float, p=PARAM) -> float:
    """P(defeito | alarme s)."""
    from scipy.stats import beta

    fd = beta.pdf(s, *p["alarme_def"]) * p["p_defeito"]
    fb = beta.pdf(s, *p["alarme_bom"]) * (1 - p["p_defeito"])
    return float(fd / (fd + fb))


def valor_otimo(p=PARAM, grade: int = 4001):
    """Valor esperado por unidade da melhor política que vê só a unidade (integração em s)."""
    from scipy.stats import beta

    s = np.linspace(0, 1, grade)[1:-1]
    fd = beta.pdf(s, *p["alarme_def"]) * p["p_defeito"]
    fb = beta.pdf(s, *p["alarme_bom"]) * (1 - p["p_defeito"])
    marg = fd + fb
    q = fd / marg                                    # P(defeito | s)

    def melhor_final(qd):
        cons = qd * p["r_conserta_def"] + (1 - qd) * p["r_conserta_bom"]
        lib = qd * p["r_libera_def"] + (1 - qd) * p["r_libera_bom"]
        return np.maximum(cons, lib)

    pp = q * p["sens"] + (1 - q) * (1 - p["espec"])  # P(laudo positivo | s)
    q_pos = q * p["sens"] / pp
    q_neg = q * (1 - p["sens"]) / (1 - pp)
    v_insp = -p["custo"] + pp * melhor_final(q_pos) + (1 - pp) * melhor_final(q_neg)
    v = np.maximum(melhor_final(q), v_insp)
    ds = s[1] - s[0]
    return float((v * marg).sum() * ds), float(((v_insp > melhor_final(q)) * marg).sum() * ds)


# ---------------------------------------------------------------- redes e treino

def _redes(device="cpu"):
    import torch
    from torch import nn

    class Ator(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 3))

        def forward(self, obs, state=None, info=None):
            x = torch.as_tensor(obs["context"], dtype=torch.float32, device=device)
            lg = self.net(x)
            m = torch.as_tensor(obs["mask"], dtype=torch.bool, device=device)
            return lg.masked_fill(~m, float("-inf")), state

    class Critico(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(5, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))

        def forward(self, obs, **kw):
            x = torch.as_tensor(obs["context"], dtype=torch.float32, device=device)
            return self.net(x).squeeze(-1)

    return Ator().to(device), Critico().to(device)


def treina(braco: str, taxa: int, seed: int, passos: int = 150_000) -> dict:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import torch
    from tianshou.algorithm.modelfree.ppo import PPO
    from tianshou.algorithm.modelfree.reinforce import DiscreteActorPolicy
    from tianshou.algorithm.optim import AdamOptimizerFactory
    from tianshou.data import Collector, VectorReplayBuffer
    from tianshou.env import DummyVectorEnv
    from tianshou.trainer import OnPolicyTrainer, OnPolicyTrainerParams

    from agents.ppo.credit import CaseRewardPPO, PerCasePPO, RRDPPO

    torch.set_num_threads(1)
    destino = SAIDA / f"taxa{taxa}" / f"{braco}_s{seed}.json"
    if destino.exists():
        return json.loads(destino.read_text())
    np.random.seed(seed)
    torch.manual_seed(seed)
    n_env = 8
    envs = DummyVectorEnv([lambda i=i: ManutencaoEnv(taxa, semente=seed * 1000 + i) for i in range(n_env)])
    ator, critico = _redes()
    modelo = ManutencaoEnv(taxa)
    pol = DiscreteActorPolicy(actor=ator, action_space=modelo.action_space,
                              observation_space=modelo.observation_space, deterministic_eval=True)
    cls = {"gae": PPO, "per_case": PerCasePPO, "case_reward": CaseRewardPPO, "rrd": RRDPPO}[MODO[braco]]
    extra = {} if braco == "A" else {"credit_scale": ESCALA}
    alg = cls(policy=pol, critic=critico, optim=AdamOptimizerFactory(lr=3e-4), gamma=0.99, gae_lambda=0.95,
              eps_clip=0.2, ent_coef=0.02, vf_coef=0.5, max_grad_norm=0.5, **extra)
    buf = VectorReplayBuffer(total_size=2000, buffer_num=n_env, ignore_obs_next=True)
    coletor = Collector(alg, envs, buf)
    params = OnPolicyTrainerParams(train_collector=coletor, test_collector=None, max_epochs=10,
                                   epoch_num_steps=passos // 10, collection_step_num_env_steps=2000,
                                   update_step_num_repetitions=10, batch_size=256, test_in_train=False,
                                   test_step_num_episodes=1)
    t0 = time.time()
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        OnPolicyTrainer(alg, params).run()
    res = avalia(ator, taxa)
    res.update(braco=braco, taxa=taxa, seed=seed, segundos=round(time.time() - t0))
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_text(json.dumps(res))
    return res


def avalia(ator, taxa: int) -> dict:
    import torch

    rec, acc, insp = [], [], []
    for s in SEEDS_AVAL:
        env = ManutencaoEnv(taxa, escala=1.0)
        obs, _ = env.reset(seed=s)
        total, fim = 0.0, False
        while not fim:
            with torch.no_grad():
                lg, _ = ator({k: v[None] for k, v in obs.items()})
            obs, r, fim, _, _ = env.step(int(lg.argmax(-1)))
            total += r
        rec.append(total)
        acc.append(env.acertos / env.p["n_unidades"])
        insp.append(env.inspecoes)
    return {"recompensa": rec, "acuracia": acc, "inspecoes": insp}


def regra_fixa(nome: str, taxa: int) -> dict:
    """Políticas de referência: nunca inspecionar (limiar no alarme) e inspecionar todos."""
    p = PARAM
    q_lim = (p["r_libera_bom"] - p["r_conserta_bom"]) / (
        p["r_conserta_def"] - p["r_conserta_bom"] + p["r_libera_bom"] - p["r_libera_def"])
    rec, insp = [], []
    for s in SEEDS_AVAL:
        env = ManutencaoEnv(taxa, escala=1.0)
        obs, _ = env.reset(seed=s)
        total, fim = 0.0, False
        while not fim:
            c = obs["context"]
            if nome == "inspeciona_todos":
                a = INSPECIONAR if c[1] == 0 else (CONSERTAR if c[2] == 1 else LIBERAR)
            else:  # "sem_inspecao": a melhor regra que nunca inspeciona (limiar na posterior)
                a = CONSERTAR if posterior(c[0]) > q_lim else LIBERAR
            obs, r, fim, _, _ = env.step(a)
            total += r
        rec.append(total)
        insp.append(env.inspecoes)
    return {"recompensa": rec, "inspecoes": insp}


def roda(workers: int, passos: int) -> None:
    tarefas = [(b, t, s) for s in SEEDS for t in TAXAS for b in BRACOS
               if not (SAIDA / f"taxa{t}" / f"{b}_s{s}.json").exists()]
    print(time.strftime("%d/%m %H:%M"), f"{len(tarefas)} treinos a fazer", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(treina, b, t, s, passos): (b, t, s) for b, t, s in tarefas}
        for f in as_completed(fut):
            try:
                r = f.result()
                print(time.strftime("%d/%m %H:%M"), "OK", fut[f], f"{np.mean(r['recompensa']):.0f}",
                      f"{r['segundos']}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%d/%m %H:%M"), "FALHOU", fut[f], repr(e), flush=True)


def analisa() -> None:
    import pandas as pd

    v_unid, frac_insp = valor_otimo()
    otimo = v_unid * PARAM["n_unidades"]
    linhas = []
    for t in TAXAS:
        for nome in ("sem_inspecao", "inspeciona_todos"):
            r = regra_fixa(nome, t)
            linhas.append({"taxa": t, "braco": nome, "seed": 0, "recompensa": np.mean(r["recompensa"]),
                           "inspecoes": np.mean(r["inspecoes"])})
        for f in sorted((SAIDA / f"taxa{t}").glob("*.json")):
            r = json.loads(f.read_text())
            linhas.append({"taxa": t, "braco": r["braco"], "seed": r["seed"], "recompensa": np.mean(r["recompensa"]),
                           "inspecoes": np.mean(r["inspecoes"])})
    df = pd.DataFrame(linhas)
    df["fracao_otimo"] = df.recompensa / otimo
    df.to_csv(SAIDA / "por_semente.csv", index=False)
    resumo = df.groupby(["taxa", "braco"]).agg(recompensa=("recompensa", "mean"), dp=("recompensa", "std"),
                                               fracao_otimo=("fracao_otimo", "mean"),
                                               inspecoes=("inspecoes", "mean"), n=("seed", "count")).reset_index()
    resumo.to_csv(SAIDA / "resumo.csv", index=False)
    # C - A por taxa, bootstrap sobre sementes de treino
    rng = np.random.default_rng(0)
    comp = []
    for t in TAXAS:
        for x, y in (("C", "A"), ("C", "D"), ("C", "R")):
            a = df[(df.taxa == t) & (df.braco == x)].recompensa.to_numpy()
            b = df[(df.taxa == t) & (df.braco == y)].recompensa.to_numpy()
            if len(a) and len(b):
                d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(10000)]
                comp.append({"taxa": t, "x": x, "y": y, "diferenca": a.mean() - b.mean(),
                             "lo": np.quantile(d, 0.025), "hi": np.quantile(d, 0.975)})
    pd.DataFrame(comp).to_csv(SAIDA / "comparacoes.csv", index=False)
    print(f"ótimo por unidade {v_unid:.3f} (episódio {otimo:.0f}); fração inspecionada no ótimo {frac_insp:.2f}")
    with pd.option_context("display.width", 200):
        print(resumo.round(3).to_string(index=False))
        print(pd.DataFrame(comp).round(1).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--passos", type=int, default=150_000)
    ap.add_argument("--analisa", action="store_true")
    a = ap.parse_args()
    analisa() if a.analisa else roda(a.workers, a.passos)
