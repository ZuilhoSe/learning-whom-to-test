"""Política ótima exata entre as que olham só para o próprio caso.

A política aprendida pelo braço C ignora o mapa: decide com o rótulo do médico
e os laudos do caso. Nesse espaço cada caso é um problema pequeno e separado
(a recompensa é somada por caso e um caso não afeta o outro), então a melhor
política pode ser calculada exatamente, por programação dinâmica sobre a
crença na doença do caso, com as probabilidades do próprio simulador:

- rótulo do médico L e doença verdadeira D: contados nos surtos simulados;
- RT-PCR: inconclusivo com prob. 0,02; senão sensibilidade 0,95 e
  especificidade 0,98 (`dengue_envs/core/clinical.py`);
- recompensas de `dengue_envs/core/reward.py` com os parâmetros do YAML de
  teste: exame -4; concluir certo +10, errado -20, "outro" num doente -30;
  +2 ao concluir um caso testado; placar final +1 (certo) ou -3 (errado);
  -10 se o caso foi testado e nunca concluído;
- no máximo dois exames (`max_case_revisits = 2`); depois deles a conclusão é
  obrigatória (`force_decision_after_tests`).

Duas versões do ótimo:
- **ótimo por caso**: uma árvore de decisão por cenário, com P(D|L) estimado
  nos outros 29 surtos de teste (deixa-um-fora), aplicada ao surto que ficou de
  fora. É a melhor política possível que vê só o caso, sem usar o próprio surto
  para se ajustar.
- **oráculo do médico**: uma árvore por surto, com P(D|L) daquele surto. É o
  teto de uma política que, além do caso, conhecesse a competência do médico e
  a mistura de doenças do surto. Mede quanto o mapa e a concordância
  laboratório-médico poderiam render, no máximo, por esse canal.

O valor esperado de uma árvore num surto é exato dado os casos do surto:
sum_{L,D} n_{L,D} * v(L, D), integrando só o acaso dos laudos. Para validar o
modelo, o mesmo cálculo é feito para as regras fixas e comparado com a
recompensa que elas obtiveram rodando no simulador.

Uso:
    python -m experiments.otimo_por_caso             # coleta (se preciso) + análise
    python -m experiments.otimo_por_caso --workers 8
"""
from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

_RAIZ = Path(__file__).resolve().parents[1]
if str(_RAIZ) not in sys.path:
    sys.path.insert(0, str(_RAIZ))

SAIDA = _RAIZ / "results" / "v6_avaliacao" / "otimo_por_caso"
AVALIACAO = _RAIZ / "results" / "v6_avaliacao"
TESTES = ("teste_rio", "teste_recife_2016_sup", "teste_recife_2021_sup", "teste_sintetico")
GRUPO_DO_TESTE = {"teste_rio": "rio", "teste_recife_2016_sup": "recifesup",
                  "teste_recife_2021_sup": "recifesup", "teste_sintetico": "sintetico"}
SEEDS_TESTE = tuple(range(3001, 3031))

DENGUE, CHIK, OUTRO = 0, 1, 2
NEG, POS, INC = 1, 2, 3


# ---------------------------------------------------------------- coleta

def _conta_episodio(args):
    teste, seed = args
    import os
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from experiments import robustez as R
    from experiments.evaluate import _make_runner
    from dengue_envs.wrappers import make_env

    env = make_env(R.config_ambiente(teste))
    runner = _make_runner("clinical", {})  # não age: agent_diagnosis fica = rótulo do médico
    R.roda_episodio(runner, env, seed)
    u = env.unwrapped
    rot = u.obs_cases["agent_diagnosis"].to_numpy().astype(int)
    doe = u.real_cases.loc[u.obs_cases.index, "disease"].to_numpy().astype(int)
    linha = {"teste": teste, "seed": seed, "a_medico": float(u.clinical_specificity)}
    for L, D in itertools.product(range(3), range(3)):
        linha[f"n{L}{D}"] = int(((rot == L) & (doe == D)).sum())
    env.close()
    return linha


def coleta(workers: int) -> pd.DataFrame:
    destino = SAIDA / "contagens.csv"
    if destino.exists():
        return pd.read_csv(destino)
    SAIDA.mkdir(parents=True, exist_ok=True)
    tarefas = [(t, s) for t in TESTES for s in SEEDS_TESTE]
    with ProcessPoolExecutor(workers) as ex:
        linhas = list(ex.map(_conta_episodio, tarefas, chunksize=4))
    df = pd.DataFrame(linhas)
    df.to_csv(destino, index=False)
    return df


# ---------------------------------------------------------------- modelo do caso

class Modelo:
    def __init__(self, cfg: dict):
        e = cfg["env"]
        self.custo = float(e.get("test_cost", 1.0))
        self.se = float(e.get("lab_sensitivity", 0.95))
        self.sp = float(e.get("lab_specificity", 0.98))
        self.inc = float(e.get("lab_inconclusive_prob", 0.02))
        self.bonus = float(e.get("shaping_conclude_bonus", 0.0))
        self.aberto = float(e.get("penalty_unresolved", -10.0))
        self.certo, self.errado, self.perdido = 10.0, -20.0, -30.0
        self.final_certo, self.final_errado = 1.0, -3.0

    def p_laudo(self, exame: int, D: int) -> dict:
        """P(resultado | doença) do exame de dengue (0) ou chik (1)."""
        alvo = DENGUE if exame == 0 else CHIK
        ppos = self.se if D == alvo else 1 - self.sp
        return {INC: self.inc, POS: (1 - self.inc) * ppos, NEG: (1 - self.inc) * (1 - ppos)}

    def concluir(self, X: int, D: int, testado: bool) -> float:
        if X == D:
            r = self.certo + self.final_certo
        else:
            r = (self.perdido if X == OUTRO else self.errado) + self.final_errado
        return r + (self.bonus if testado else 0.0)

    def final(self, diag: int, D: int) -> float:
        return self.final_certo if diag == D else self.final_errado


def diag_apos(diag: int, exame: int, res: int, outro_neg: bool) -> int:
    """`agent_diagnosis` depois de um laudo (`core.clinical.update_case_status`)."""
    if res == POS:
        return DENGUE if exame == 0 else CHIK
    if res == NEG:
        if outro_neg:
            return OUTRO
        if exame == 0 and diag == DENGUE:
            return CHIK
        if exame == 1 and diag == CHIK:
            return DENGUE
    return diag


def resolve(m: Modelo, w: np.ndarray, diag: int, laudos: tuple):
    """Melhor ação e valor esperado (não normalizado) dado o peso conjunto w[D].

    `w[D]` = P(D, laudos observados | L); `laudos` = ((exame, resultado), ...).
    Devolve (valor, plano) em que plano é a ação ou um dicionário de ramos.
    """
    testado = len(laudos) > 0
    opcoes = {}
    for X, nome in ((DENGUE, "conclui_dengue"), (CHIK, "conclui_chik"), (OUTRO, "conclui_outro")):
        opcoes[nome] = (sum(w[D] * m.concluir(X, D, testado) for D in range(3)), nome)
    # Não agir: sem exame vale o rótulo do médico; com exame, o caso fica em aberto.
    opcoes["nada"] = (sum(w[D] * (m.final(diag, D) + (m.aberto if testado else 0.0)) for D in range(3)), "nada")
    feitos = {e for e, _ in laudos}
    if len(laudos) < 2:  # a segunda revisita é a última: depois dela, só concluir
        for exame in (0, 1):
            if exame in feitos:
                continue
            total = -m.custo * w.sum()
            ramos = {}
            for res in (NEG, POS, INC):
                w2 = np.array([w[D] * m.p_laudo(exame, D)[res] for D in range(3)])
                outro_neg = any(e != exame and r == NEG for e, r in laudos)
                d2 = diag_apos(diag, exame, res, outro_neg)
                v, plano = resolve(m, w2, d2, laudos + ((exame, res),))
                total += v
                ramos[res] = plano
            opcoes[f"exame_{'dengue' if exame == 0 else 'chik'}"] = (total, {"exame": exame, "ramos": ramos})
    melhor = max(opcoes, key=lambda k: opcoes[k][0])
    return opcoes[melhor]


def valor_plano(m: Modelo, plano, L: int, D: int) -> float:
    """Valor esperado de uma árvore fixa para um caso de rótulo L e doença D."""
    def rec(p, diag, laudos):
        testado = len(laudos) > 0
        if isinstance(p, str):
            if p == "nada":
                return m.final(diag, D) + (m.aberto if testado else 0.0)
            X = {"conclui_dengue": DENGUE, "conclui_chik": CHIK, "conclui_outro": OUTRO}[p]
            return m.concluir(X, D, testado)
        exame = p["exame"]
        v = -m.custo
        for res, pr in m.p_laudo(exame, D).items():
            outro_neg = any(e != exame and r == NEG for e, r in laudos)
            v += pr * rec(p["ramos"][res], diag_apos(diag, exame, res, outro_neg), laudos + ((exame, res),))
        return v
    return rec(plano, L, ())


def plano_regra(nome: str, L: int):
    """Árvores das regras fixas (`agents/sequential`, `agents/clinical`)."""
    if nome == "clinical":
        return "nada"
    if nome == "sequencial_confia_outro" and L == OUTRO:
        return "conclui_outro"
    primeiro = 1 if L == CHIK else 0
    segundo = 1 - primeiro
    concl = {DENGUE: "conclui_dengue", CHIK: "conclui_chik", OUTRO: "conclui_outro"}

    def apos_primeiro(res):
        d1 = diag_apos(L, primeiro, res, False)
        if res == POS:
            return concl[d1]
        return {"exame": segundo, "ramos": {
            r: concl[diag_apos(d1, segundo, r, res == NEG)] for r in (NEG, POS, INC)}}
    return {"exame": primeiro, "ramos": {r: apos_primeiro(r) for r in (NEG, POS, INC)}}


def descreve(plano, prof=0) -> str:
    if isinstance(plano, str):
        return plano
    nome = "dengue" if plano["exame"] == 0 else "chik"
    rot = {NEG: "neg", POS: "pos", INC: "inc"}
    partes = [f"{rot[r]}->{descreve(p, prof + 1)}" for r, p in plano["ramos"].items()]
    return f"exame_{nome}[{'; '.join(partes)}]"


def n_matriz(linha) -> np.ndarray:
    return np.array([[linha[f"n{L}{D}"] for D in range(3)] for L in range(3)], dtype=float)


def valor_surto(m, planos, n) -> float:
    return sum(n[L, D] * valor_plano(m, planos[L], L, D) for L in range(3) for D in range(3))


# ---------------------------------------------------------------- análise

def boot_ic(x, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    medias = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
    return x.mean(), np.quantile(medias, 0.025), np.quantile(medias, 0.975)


def analisa(cont: pd.DataFrame) -> None:
    from experiments import robustez as R

    linhas, arvores, compara = [], [], []
    for teste in TESTES:
        m = Modelo(R.config_ambiente(teste))
        c = cont[cont.teste == teste]
        tst = c[c.seed.isin(SEEDS_TESTE)].sort_values("seed")
        ntodos = sum(n_matriz(r) for _, r in tst.iterrows())
        for L in range(3):  # árvore com todos os surtos, só para descrever
            v, p = resolve(m, ntodos[L] / ntodos[L].sum(), L, ())
            ntr = ntodos
            arvores.append({"teste": teste, "rotulo": ["dengue", "chik", "outro"][L],
                            "P(D|L)": np.round(ntr[L] / ntr[L].sum(), 3).tolist(),
                            "valor_por_caso": round(v, 2), "arvore": descreve(p)})

        regras = {nome: {L: plano_regra(nome, L) for L in range(3)}
                  for nome in ("clinical", "sequencial_clinico", "sequencial_confia_outro")}
        por_surto = []
        for _, r in tst.iterrows():
            n = n_matriz(r)
            fora = ntodos - n  # deixa-um-fora
            otimo = {L: resolve(m, fora[L] / fora[L].sum(), L, ())[1] for L in range(3)}
            linha = {"seed": int(r.seed), "otimo_caso": valor_surto(m, otimo, n)}
            oraculo = {L: resolve(m, n[L] / max(n[L].sum(), 1), L, ())[1] for L in range(3)}
            linha["oraculo_medico"] = valor_surto(m, oraculo, n)
            for nome, pl in regras.items():
                linha[f"modelo_{nome}"] = valor_surto(m, pl, n)
            por_surto.append(linha)
        ps = pd.DataFrame(por_surto)

        # recompensas obtidas no simulador, mesmos surtos
        d = AVALIACAO / teste
        g = GRUPO_DO_TESTE[teste]
        for nome in ("clinical", "sequencial_clinico", "sequencial_confia_outro"):
            ps[f"sim_{nome}"] = pd.read_csv(d / f"{nome}.csv").sort_values("seed")["recompensa"].to_numpy()
        cs = [pd.read_csv(d / f"{g}_C_s{s}.csv").sort_values("seed")["recompensa"].to_numpy() for s in range(45, 50)]
        ps["sim_C"] = np.mean(cs, axis=0)
        ps.to_csv(SAIDA / f"por_surto_{teste}.csv", index=False)

        for col in ps.columns[1:]:
            mu, lo, hi = boot_ic(ps[col])
            linhas.append({"teste": teste, "politica": col, "media": mu, "lo": lo, "hi": hi})
        for x, y in (("sim_C", "otimo_caso"), ("sim_sequencial_confia_outro", "otimo_caso"),
                     ("sim_sequencial_clinico", "otimo_caso"), ("otimo_caso", "oraculo_medico"),
                     ("sim_C", "oraculo_medico")):
            mu, lo, hi = boot_ic(ps[x] - ps[y])
            compara.append({"teste": teste, "x": x, "y": y, "diferenca": mu, "lo": lo, "hi": hi,
                            "fracao_do_otimo": ps[x].mean() / ps[y].mean()})

    pd.DataFrame(arvores).to_csv(SAIDA / "arvores.csv", index=False)
    pd.DataFrame(linhas).to_csv(SAIDA / "politicas.csv", index=False)
    pd.DataFrame(compara).to_csv(SAIDA / "comparacoes.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 200, "display.max_rows", 200):
        print(pd.DataFrame(arvores).to_string(index=False))
        print(pd.DataFrame(linhas).round(1).to_string(index=False))
        print(pd.DataFrame(compara).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    analisa(coleta(a.workers))
