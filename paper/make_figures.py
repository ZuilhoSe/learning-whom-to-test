"""Figures of the NMI manuscript: 180 mm wide, 7 pt sans serif, editable vector PDF."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SAIDA = RAIZ / "paper" / "img"
CASOS = RAIZ / "results" / "analise_casos" / "casos.csv.gz"

AZUL, LARANJA, VERDE = "#1f4e79", "#c45911", "#2e7d4f"
CINZA, TEXTO = "#5c5c5c", "#1a1a1a"

plt.rcParams.update({
    "font.size": 7,
    "axes.titlesize": 7,
    "legend.fontsize": 6,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "pdf.fonttype": 42,
    "axes.titlelocation": "left",
    "axes.edgecolor": "#bbbbbb",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#eeeeee",
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "font.family": ["Arial", "DejaVu Sans"],
})


MM = 1 / 25.4


def _painel(ax, letra: str, titulo: str) -> None:
    ax.set_title(r"$\bf{" + letra + "}$   " + titulo)


def _salva(fig, nome: str) -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA / nome)
    plt.close(fig)
    print("->", SAIDA / nome)


def baseline_normalized() -> None:
    """Normalized reward and tests. 0 = no laboratory. 1 = clinician-guided baseline."""
    # Rio, 30 paired outbreaks; learned arms over five seeds. Dengue-first comes from the v7 evaluation.
    df = pd.read_csv(RAIZ / "results" / "v6_avaliacao" / "v7_comp" / "bracos_teste_rio.csv")
    v7 = pd.read_csv(RAIZ / "results" / "v6_avaliacao" / "v7" / "bracos_teste_rio.csv")
    df = pd.concat([df, v7]).drop_duplicates(["braco", "metrica"]).set_index(["metrica", "braco"])

    def val(metrica, braco):
        r = df.loc[(metrica, braco)]
        return float(r.media), float(r.media_lo), float(r.media_hi)

    clinical, baseline = val("recompensa", "clinical")[0], val("recompensa", "sequencial_clinico")[0]
    base_t = val("exames", "sequencial_clinico")[0]
    span = baseline - clinical
    rows = [
        ("No laboratory\n(clinical label only)", "clinical", CINZA),
        ("Per-patient reward PPO (arm D)", "D|rio", "#c9cdd2"),
        ("Standard PPO (arm A)", "A|rio", "#9aa0a6"),
        ("Learned redistribution PPO (arm R)", "R|rio", "#7d8590"),
        ("Test once\n(dengue test for every suspect)", "testonce", "#8d6e63"),
        ("Test twice\n(both viruses, every suspect)", "testtwice", "#6d4c41"),
        ("Dengue-first sequential", "sequencial", LARANJA),
        ("Baseline\n(clinician-guided sequential)", "sequencial_clinico", "#111111"),
        ("Per-case PPO (arm C)", "C|rio", AZUL),
        ("Derived rule\n(baseline, trusting a non-arboviral label)", "sequencial_confia_outro", VERDE),
    ]
    nomes = [r[0] for r in rows]
    rec = np.array([val("recompensa", r[1]) for r in rows])
    exa = np.array([val("exames", r[1]) for r in rows])
    norm, testes = (rec - clinical) / span, 100 * exa / base_t
    ppo = np.array(["|" in r[1] for r in rows])
    cores = [r[2] for r in rows]
    y = np.arange(len(rows))

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 95 * MM), constrained_layout=True)
    axes[0].barh(y, norm[:, 0], color=cores, height=0.72)
    axes[0].errorbar(norm[ppo, 0], y[ppo], xerr=np.abs(norm[ppo][:, 1:] - norm[ppo][:, :1]).T,
                     fmt="none", ecolor="#444444", elinewidth=0.8, capsize=2)
    axes[0].axvline(0, color=CINZA, lw=1)
    axes[0].axvline(1, color="#111111", lw=1.4, ls="--")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(nomes)
    axes[0].set_xlabel("Normalized reward\n0 = no laboratory    1 = baseline")
    _painel(axes[0], "a", "Normalized reward")
    axes[0].set_xlim(-0.95, 1.25)
    axes[0].invert_yaxis()

    axes[1].barh(y, testes[:, 0], color=cores, height=0.72)
    axes[1].errorbar(testes[ppo, 0], y[ppo], xerr=np.abs(testes[ppo][:, 1:] - testes[ppo][:, :1]).T,
                     fmt="none", ecolor="#444444", elinewidth=0.8, capsize=2)
    axes[1].axvline(100, color="#111111", lw=1.4, ls="--")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([])
    axes[1].set_xlabel("Laboratory tests (% of the baseline)")
    _painel(axes[1], "b", "Tests ordered")
    axes[1].invert_yaxis()
    _salva(fig, "fig_baseline_normalized.pdf")


def case_identification() -> None:
    tab = pd.read_csv(RAIZ / "results" / "analise_casos" / "tab_por_suspeita.csv")
    sub = tab[tab.teste == "teste_rio"].copy()
    ordem = ["dengue", "chik", "outro"]
    rotulos = ["Clinician says\ndengue", "Clinician says\nchikungunya", "Clinician says\nnot an arbovirus"]
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), constrained_layout=True)
    x = np.arange(len(ordem))
    w = 0.36
    for ax, col, titulo, ylab in (
        (axes[0], "exames", "a|Tests per suspect", "Mean laboratory tests per suspect"),
        (axes[1], "acerto", "b|Suspects correctly identified", "Proportion with the correct final class"),
    ):
        base = [float(sub[(sub.politica == "regra") & (sub.suspeita_n == k)][col].iloc[0]) for k in ordem]
        ppo = [float(sub[(sub.politica == "rio_C") & (sub.suspeita_n == k)][col].iloc[0]) for k in ordem]
        ax.bar(x - w / 2, base, w, color="#111111", label="Baseline: clinician-guided sequential testing")
        ax.bar(x + w / 2, ppo, w, color=AZUL, label="Learned policy (per-case PPO, Rio)")
        ax.set_xticks(x)
        ax.set_xticklabels(rotulos)
        ax.set_ylabel(ylab)
        _painel(ax, *titulo.split("|"))
    axes[0].set_ylim(0, 2.4)
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(loc="upper left")
    _salva(fig, "fig_case_identification.pdf")


def _pred(df: pd.DataFrame) -> np.ndarray:
    """Final class: a concluding action if one was taken, otherwise the clinical label stands."""
    conc = df["conclusao"].to_numpy(dtype=float)
    sus = df["suspeita"].to_numpy(dtype=float)
    return np.where(np.isnan(conc), sus, conc)


def roc_points() -> pd.DataFrame:
    casos = pd.read_csv(CASOS)
    rio = casos[casos.teste == "teste_rio"].copy()
    linhas = []
    for politica, nome in (("regra", "Baseline"), ("rio_C", "Learned policy")):
        d = rio[rio.politica == politica]
        y = d["real"].to_numpy()
        p = _pred(d)
        for classe, rotulo in ((0, "dengue"), (1, "chikungunya")):
            pos = y == classe
            pred = p == classe
            tp = np.sum(pos & pred)
            fn = np.sum(pos & ~pred)
            tn = np.sum(~pos & ~pred)
            fp = np.sum(~pos & pred)
            sens = tp / (tp + fn)
            spec = tn / (tn + fp)
            linhas.append({
                "policy": nome,
                "class": rotulo,
                "sensitivity": sens,
                "specificity": spec,
                "fpr": 1 - spec,
                "n": int(len(d)),
                "multiclass_accuracy": float(np.mean(p == y)),
            })
    out = pd.DataFrame(linhas)
    out.to_csv(SAIDA / "roc_operating_points.csv", index=False)
    print(out.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 80 * MM), constrained_layout=True)
    estilo = {
        ("Baseline", "dengue"): ("o", "#111111", "Baseline, dengue"),
        ("Learned policy", "dengue"): ("o", AZUL, "Learned policy, dengue"),
        ("Baseline", "chikungunya"): ("s", "#555555", "Baseline, chikungunya"),
        ("Learned policy", "chikungunya"): ("s", "#7aa6d6", "Learned policy, chikungunya"),
    }
    for ax, xlim, ylim, titulo in (
        (axes[0], (-0.02, 1.02), (-0.02, 1.02), "a|Full ROC plane"),
        (axes[1], (-0.002, 0.045), (0.90, 0.97), "b|Zoom on the operating points"),
    ):
        ax.plot([0, 1], [0, 1], color="#cccccc", lw=1, label="Chance")
        for _, r in out.iterrows():
            marcador, cor, nome = estilo[(r.policy, r["class"])]
            ax.scatter(
                r.fpr, r.sensitivity, s=24, marker=marcador, color=cor, zorder=3,
                label=f"{nome}: Se {r.sensitivity:.3f}, Sp {r.specificity:.3f}",
            )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xlabel("False positive rate")
        ax.set_ylabel("Sensitivity")
        _painel(ax, *titulo.split("|"))
    axes[1].legend(loc="lower right")
    _salva(fig, "fig_roc_operating_points.pdf")
    return out


def transfer_normalized() -> None:
    """Paired reward minus baseline, divided by the baseline-minus-clinical span on Rio (~2517)."""
    span = 2148.6666666666665 - (-368.26666666666665)
    # Entries: reward of per-case PPO minus clinician-guided baseline. Corrected environment, five seeds.
    # Source: results reported in the study (hierarchical paired bootstrap).
    cells = [
        ("Trained in Rio", "Rio", 19, -89, 121),
        ("Trained in Rio", "Recife 2016", -91, -250, 44),
        ("Trained in Rio", "Recife 2021", -48, -209, 83),
        ("Trained in Recife", "Rio", -28, -115, 54),
        ("Trained in Recife", "Recife 2016", 23, -77, 116),
        ("Trained in Recife", "Recife 2021", 20, -81, 117),
    ]
    fig, ax = plt.subplots(figsize=(120 * MM, 70 * MM), constrained_layout=True)
    testes = ["Rio", "Recife 2016", "Recife 2021"]
    x = np.arange(len(testes))
    w = 0.36
    for i, (treino, cor) in enumerate((("Trained in Rio", AZUL), ("Trained in Recife", LARANJA))):
        ys, lo, hi = [], [], []
        for t in testes:
            rec = [c for c in cells if c[0] == treino and c[1] == t][0]
            ys.append(rec[2] / span)
            lo.append(rec[2] / span - rec[3] / span)
            hi.append(rec[4] / span - rec[2] / span)
        ax.bar(x + (i - 0.5) * w, ys, w, color=cor, label=treino,
               yerr=np.vstack([lo, hi]), capsize=3, ecolor="#444444")
    ax.axhline(0, color="#111111", lw=1.2, ls="--", label="Baseline (difference = 0)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Tested in\nRio de Janeiro", "Tested in\nRecife 2016", "Tested in\nRecife 2021"])
    ax.set_ylabel("Normalized reward minus the baseline\n(1.0 is the whole gap from no laboratory to the baseline)")
    ax.legend()
    _salva(fig, "fig_transfer_cities.pdf")


def delay_if_ready() -> None:
    path = SAIDA / "delay_windows.csv"
    if not path.exists():
        print("delay csv not ready")
        return
    df = pd.read_csv(path)
    n_seeds = int(df[df.agente.str.startswith("ppo_")].agente.nunique()) if len(df) else 0
    n_delays = int(df.atraso_dias.nunique()) if len(df) else 0
    if df.empty or n_seeds < 5 or n_delays < 6:
        print(f"delay csv incomplete: seeds={n_seeds} delays={n_delays} rows={len(df)}")
        return
    fig, axes = plt.subplots(1, 2, figsize=(180 * MM, 72 * MM), constrained_layout=True)
    base_acc = df[df.agente == "baseline"].groupby("atraso_dias").acuracia.mean()
    ppo_acc = df[df.agente.str.startswith("ppo_")].groupby("atraso_dias").acuracia.mean()
    base_t = df[df.agente == "baseline"].groupby("atraso_dias").exames.mean()
    ppo_t = df[df.agente.str.startswith("ppo_")].groupby("atraso_dias").exames.mean()
    axes[0].plot(base_acc.index, base_acc, color="#111111", marker="o", lw=1.2, ms=3,
                 label="Baseline: clinician-guided sequential testing")
    axes[0].plot(ppo_acc.index, ppo_acc, color=AZUL, marker="o", lw=1.2, ms=3,
                 label="Learned policy (five Rio checkpoints)")
    axes[0].axvline(5, color="#bbbbbb", lw=1, ls=":")
    axes[0].set_ylim(0.90, 0.97)
    axes[0].set_ylabel("Three-class accuracy")
    _painel(axes[0], "a", "Cases correctly identified")
    axes[0].set_xlabel("Days until the laboratory result returns")
    axes[0].set_xticks(sorted(df.atraso_dias.unique()))
    axes[0].legend(loc="lower left")
    axes[1].plot(base_t.index, 100 * base_t / base_t, color="#111111", marker="o", lw=1.2, ms=3, label="Baseline = 100%")
    axes[1].plot(ppo_t.index, 100 * ppo_t / base_t, color=AZUL, marker="o", lw=1.2, ms=3, label="Learned policy")
    axes[1].axhline(100, color="#111111", lw=1, ls="--")
    axes[1].axvline(5, color="#bbbbbb", lw=1, ls=":")
    axes[1].set_ylim(80, 110)
    axes[1].set_ylabel("Laboratory tests (% of the baseline)")
    _painel(axes[1], "b", "Tests ordered")
    axes[1].set_xlabel("Days until the laboratory result returns")
    axes[1].set_xticks(sorted(df.atraso_dias.unique()))
    axes[1].legend()
    n_out = df.seed.nunique()
    _salva(fig, "fig_delay_windows.pdf")


if __name__ == "__main__":
    baseline_normalized()
    case_identification()
    roc_points()
    transfer_normalized()
    delay_if_ready()
