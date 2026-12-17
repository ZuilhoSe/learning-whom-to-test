"""Avaliação retrospectiva com notificações reais do Recife (pedido da revisão para a NMI).

As políticas (treinadas só em surtos simulados) decidem sobre suspeitos REAIS, na ordem
em que adoeceram, e são comparadas com o que o laboratório confirmou.

O que é real em cada episódio:
- quem são os suspeitos: notificações de residentes do Recife encerradas por critério
  LABORATORIAL (`tp_criterio_confirmacao == 1`), as únicas com verdade de laboratório;
- onde moram (geocodificação por rua/bairro, `dengue_envs.data.recife`) e quando
  adoeceram (dia do ano da data de início dos sintomas);
- o rótulo clínico: a doença notificada (ficha de dengue ou de chikungunya);
- a doença verdadeira: confirmada dengue, confirmada chikungunya ou descartada ("outro");
- o laudo: o resultado do laboratório. O exame do vírus confirmado dá positivo e o do
  outro vírus dá negativo, sem erro nem inconclusivo (sensibilidade e especificidade 1).

O que continua simulado: o relógio de decisão (atraso de laudo de 5 dias, retorno do
caso), a recompensa e a observação que a política recebe, montada pelo ambiente a
partir desses casos.

Para a densidade de casos ficar na faixa em que as políticas foram treinadas (cerca de
470 suspeitos por surto de 300 dias), cada episódio é uma subamostra aleatória de
`N_CASOS` notificações do ano, sem reposição, mantendo dia e local. São 30 subamostras
por ano (sementes 6001-6030), iguais para todas as políticas (pareamento).

Limites que a leitura precisa ter em mente:
- uma ficha de dengue só confirma dengue ou descarta, e o mesmo vale para a de
  chikungunya: nos dados, o médico nunca erra o vírus, só "arbovirose x outro";
- não existe rótulo clínico "outro" (quem o médico acha que não é arbovirose não é
  notificado), e é nesse rótulo que a política aprendida economiza exames;
- só ~10% das notificações foram encerradas por laboratório, e essa amostra não é
  aleatória.

Uso:
    python -m experiments.retrospectivo_recife --workers 6
    python -m experiments.retrospectivo_recife --analisa
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

SAIDA = _RAIZ / "results" / "retrospectivo_recife"
TREINOS = _RAIZ / "results" / "ppo_v6"
NOTIFICACOES = _RAIZ / "results" / "recife" / "notificacoes_geocodificadas.csv.gz"
ANOS = {2016: "teste_recife_2016_sup", 2021: "teste_recife_2021_sup"}
SEEDS = tuple(range(6001, 6031))
N_CASOS = 470
FIXAS = ("sequencial_clinico", "sequencial_confia_outro", "sequencial", "testtwice", "testonce", "clinical")
AGENTES = FIXAS + tuple(f"{g}_{b}_s{s}" for g in ("recifesup", "rio") for b in "CA" for s in range(45, 50))
CODIGO = {"dengue": 0, "chik": 1, "descartado": 2}


def casos_reais(ano: int) -> pd.DataFrame:
    """Notificações do ano com verdade de laboratório, já no grid do ambiente."""
    from dengue_envs.data.kriging_generator import load_kriging_surfaces

    d = pd.read_csv(NOTIFICACOES, low_memory=False)
    inicio = pd.to_datetime(d.dt_diagnostico_sintoma, errors="coerce")
    d = d.assign(ano=inicio.dt.year, t=inicio.dt.dayofyear - 1)
    d = d[(d.ano == ano) & (d.tp_criterio_confirmacao == 1) & d.status.isin(list(CODIGO))
          & d.x.notna() & d.t.between(1, 299)]
    sup = load_kriging_surfaces(_RAIZ / f"results/kriging/recife_{ano}_kriging_surfaces.npz")
    tamanho = 400
    gx = np.floor((d.x - sup.xmin) / (sup.xmax - sup.xmin) * tamanho).clip(0, tamanho - 1).astype(int)
    gy = np.floor((d.y - sup.ymin) / (sup.ymax - sup.ymin) * tamanho).clip(0, tamanho - 1).astype(int)
    return pd.DataFrame({
        "t": d.t.astype(int).to_numpy(), "x": gx.to_numpy(), "y": gy.to_numpy(),
        "disease": d.status.map(CODIGO).astype(int).to_numpy(),
        "rotulo": d.doenca_notificada.map(CODIGO).astype(int).to_numpy(),
    })


class MundoReal:
    """Mesmo contrato do `KrigingWorld`, com os casos vindos dos dados."""

    def __init__(self, casos: pd.DataFrame, size: int = 400):
        from dengue_envs.data.kriging_generator import _focus_from_prob

        self.size = size
        c = casos.sort_values("t", kind="stable").reset_index(drop=True)
        for col in ("testd", "testc", "epiconf"):
            c[col] = 0
        self.casedf = c[["t", "x", "y", "disease", "testd", "testc", "epiconf", "rotulo"]]
        self.case_dict = self.casedf.to_dict(orient="index")
        self._cache_mapas = {}
        self.dengue_total = int((c.disease == 0).sum())
        self.chik_total = int((c.disease == 1).sum())
        self.other_total = int((c.disease == 2).sum())
        densidade = np.histogram2d(c.x, c.y, bins=size, range=[[0, size], [0, size]])[0] + 1e-9
        self.dengue_center, self.dengue_radius = _focus_from_prob(densidade / densidade.sum())
        self.chik_center, self.chik_radius = self.dengue_center, self.dengue_radius

    def get_series_up_to_t(self, t):
        return self.casedf[self.casedf.t <= t]

    def get_maps_up_to_t(self, t):
        from dengue_envs.data.generator import contagens_ate

        return contagens_ate(self.casedf, t, self.size, self._cache_mapas)


def _rotulo_real(cases_df: pd.DataFrame, rng) -> pd.DataFrame:
    """O rótulo clínico é a doença notificada (substitui o modelo clínico simulado)."""
    obs = cases_df.copy()
    obs["disease"] = obs["rotulo"].astype(int)
    obs["agent_diagnosis"] = obs["disease"]
    return obs


def ambiente(ano: int):
    from experiments import robustez as R
    from dengue_envs.wrappers import make_env

    cfg = R.config_ambiente(ANOS[ano], lab_sensitivity=1.0, lab_specificity=1.0, lab_inconclusive_prob=0.0)
    env = make_env(cfg)
    u = env.unwrapped
    todos = casos_reais(ano)
    estado = {"mundo": None}

    def construtor(_env):
        return estado["mundo"]

    original = u._build_clinical_model

    def modelo_clinico():
        m = original()
        m.apply_uncertainty = _rotulo_real
        return m

    u._world_builder = construtor
    u._build_clinical_model = modelo_clinico
    u.randomize_outbreak = False

    def prepara(seed: int):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(todos), size=min(N_CASOS, len(todos)), replace=False)
        estado["mundo"] = MundoReal(todos.iloc[np.sort(idx)])

    return env, prepara


def roda_unidade(agente: str, ano: int) -> str:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from experiments import robustez as R
    from experiments.evaluate import _make_runner

    if agente in FIXAS:
        runner = _make_runner(agente, {})
    else:
        from agents.ppo.agent import PPOAgentRunner
        runner = PPOAgentRunner(policy_path=str(TREINOS / agente / "policy_final.pth"), device="cpu")
    env, prepara = ambiente(ano)
    linhas = []
    for s in SEEDS:
        prepara(s)
        linha = {"agente": agente, "ano": ano, "seed": s}
        linha.update(R.roda_episodio(runner, env, s))
        u = env.unwrapped
        oc = u.obs_cases
        real = u.real_cases.loc[oc.index, "disease"].to_numpy()
        rot = u.real_cases.loc[oc.index, "rotulo"].to_numpy()
        testado = (oc.testd.to_numpy() != 0) | (oc.testc.to_numpy() != 0)
        acerto = oc.agent_diagnosis.to_numpy() == real
        for r, nome in ((0, "dengue"), (1, "chik")):
            m = rot == r
            linha[f"testados_rotulo_{nome}"] = float(testado[m].mean()) if m.any() else np.nan
        for dd, nome in ((0, "dengue"), (1, "chik"), (2, "outro")):
            m = real == dd
            linha[f"acerto_{nome}"] = float(acerto[m].mean()) if m.any() else np.nan
            linha[f"n_{nome}"] = int(m.sum())
        linhas.append(linha)
    env.close()
    destino = SAIDA / str(ano) / f"{agente}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_suffix(".tmp")
    pd.DataFrame(linhas).to_csv(tmp, index=False)
    tmp.replace(destino)
    return f"{agente} @ {ano}"


def roda(workers: int) -> None:
    tarefas = [(a, ano) for ano in ANOS for a in AGENTES
               if not (SAIDA / str(ano) / f"{a}.csv").exists()
               and (a in FIXAS or (TREINOS / a / "policy_final.pth").exists())]
    print(time.strftime("%d/%m %H:%M"), f"{len(tarefas)} unidades", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        fut = {ex.submit(roda_unidade, a, ano): (a, ano) for a, ano in tarefas}
        for f in as_completed(fut):
            try:
                print(time.strftime("%d/%m %H:%M"), "OK", f.result(), flush=True)
            except Exception as e:  # noqa: BLE001
                print(time.strftime("%d/%m %H:%M"), "FALHOU", fut[f], repr(e), flush=True)


def analisa() -> None:
    from experiments import bootstrap as B

    for ano in ANOS:
        partes = []
        for f in (SAIDA / str(ano)).glob("*.csv"):
            d = pd.read_csv(f)
            if f.stem in FIXAS:
                d["braco"], d["seed_treino"] = f.stem, 0
            else:
                g, b, s = f.stem.rsplit("_", 2)
                d["braco"], d["seed_treino"] = f"{b}|{g}", int(s[1:])
            partes.append(d)
        df = pd.concat(partes, ignore_index=True)
        tab = df.rename(columns={"seed": "seed_aval"})[["braco", "seed_treino", "seed_aval", "recompensa",
                                                         "acuracia", "exames"]]
        presentes = set(tab.braco)
        comps = [(x, y) for x, y in (("C|recifesup", "sequencial_clinico"), ("C|rio", "sequencial_clinico"),
                                     ("C|recifesup", "A|recifesup"), ("C|rio", "A|rio"),
                                     ("sequencial_confia_outro", "sequencial_clinico"),
                                     ("C|recifesup", "testonce"), ("testonce", "sequencial_clinico"))
                 if x in presentes and y in presentes]
        bracos, cmp_ = B.analisa(tab, comparacoes=comps, n_replicas=10_000)
        bracos.to_csv(SAIDA / f"bracos_{ano}.csv", index=False)
        cmp_.to_csv(SAIDA / f"comparacoes_{ano}.csv", index=False)
        extra = df.groupby("braco")[[c for c in df.columns if c.startswith(("testados_", "acerto_", "n_"))]].mean()
        extra.to_csv(SAIDA / f"detalhe_{ano}.csv")
        with pd.option_context("display.width", 250, "display.max_columns", 30):
            print(f"\n=== Recife {ano} ===")
            print(bracos.round(3).to_string(index=False))
            print(cmp_.round(3).to_string(index=False))
            print(extra.round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--analisa", action="store_true")
    a = ap.parse_args()
    analisa() if a.analisa else roda(a.workers)
