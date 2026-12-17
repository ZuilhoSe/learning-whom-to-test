"""Baselines sequenciais: o segundo exame só quando o primeiro não resolve.

Ficam entre o `testonce` (um exame, não resolve os negativos) e o `testtwice`
(dois exames sempre, inclusive quando o primeiro já deu positivo). São a
referência natural para a pergunta "o agente pede exame demais?": um laudo
positivo encerra o caso; negativo ou inconclusivo pede o outro exame; com os
dois em mãos, conclui com o diagnóstico corrente (dengue, chik, ou outro se os
dois deram negativo).

- `sequencial`: sempre começa pela dengue.
- `sequencial_clinico`: começa pela doença que o médico suspeita (dengue se ele
  suspeitar de outra etiologia). Com um médico bom, o primeiro exame acerta mais
  vezes e o segundo é pedido menos.

Ambas são sem estado: a ordem dos exames é recuperada de quais laudos já
existem no caso.
"""
from __future__ import annotations

from agents.base import EpisodeRunner

TEST_DENGUE = 0
TEST_CHIK = 1
CONCLUDE_DENGUE = 4
NOT_TESTED = 0
POSITIVE = 2
CHIK = 1


class SequentialAgentRunner(EpisodeRunner):
    """Dengue primeiro; chik só se a dengue não der positivo."""

    name = "sequencial"

    def _primeiro_exame(self, row) -> int:
        return TEST_DENGUE

    def choose_action(self, env) -> int:
        base = env.unwrapped
        case_id = env.current_case[0]
        if case_id not in base.obs_cases.index:
            return CONCLUDE_DENGUE
        row = base.obs_cases.loc[case_id]
        testd, testc = int(row["testd"]), int(row["testc"])
        concluir = CONCLUDE_DENGUE + int(row["agent_diagnosis"])

        if testd == NOT_TESTED and testc == NOT_TESTED:
            return self._primeiro_exame(row)
        if POSITIVE in (testd, testc):
            return concluir
        if testd == NOT_TESTED:
            return TEST_DENGUE
        if testc == NOT_TESTED:
            return TEST_CHIK
        return concluir


class ClinicalSequentialAgentRunner(SequentialAgentRunner):
    """Começa pela doença que o médico suspeita."""

    name = "sequencial_clinico"

    def _primeiro_exame(self, row) -> int:
        # Sem laudos, `agent_diagnosis` ainda é o palpite do médico.
        return TEST_CHIK if int(row["agent_diagnosis"]) == CHIK else TEST_DENGUE


CONCLUDE_OTHER = 6
OTHER = 2


class TrustOtherSequentialAgentRunner(ClinicalSequentialAgentRunner):
    """`sequencial_clinico`, mas sem exame quando o médico suspeita de outra etiologia.

    É a regra que a análise por caso extraiu do agente C treinado no Rio
    (`experiments/analise_casos.py`): ele segue o médico no 1º exame, pede o
    2º sempre que o 1º é negativo — como o `sequencial_clinico` — e a única
    diferença sistemática é concluir "outro" sem exame em ~94% dos casos que o
    médico já rotulou como não-arbovirose. Se esta regra empatar com o agente,
    é isso que ele aprendeu.
    """

    name = "sequencial_confia_outro"

    def choose_action(self, env) -> int:
        base = env.unwrapped
        case_id = env.current_case[0]
        if case_id in base.obs_cases.index:
            row = base.obs_cases.loc[case_id]
            sem_laudo = int(row["testd"]) == NOT_TESTED and int(row["testc"]) == NOT_TESTED
            # Sem laudos, `agent_diagnosis` ainda é o palpite do médico.
            if sem_laudo and int(row["agent_diagnosis"]) == OTHER:
                return CONCLUDE_OTHER
        return super().choose_action(env)


DO_NOTHING = 3


class HealthDepartmentAgentRunner(ClinicalSequentialAgentRunner):
    """Aproximação da prática da vigilância: testar todos no início, depois uma amostra.

    Nas epidemias, as secretarias de saúde passam do critério laboratorial ao
    clínico-epidemiológico: no começo todo suspeito é testado; declarada a
    epidemia, testa-se uma amostra (a nota técnica de Pernambuco fala em 10%)
    além dos graves. O simulador não tem gravidade, então os graves entram como
    parte da amostra.

    - Nos primeiros `dias_iniciais` dias do episódio, todo caso segue o
      `sequencial_clinico`.
    - Depois, só uma fração `fracao_amostra` dos casos (sorteio determinístico
      pelo id do caso, o mesmo para qualquer agente) segue o
      `sequencial_clinico`; os demais ficam com o diagnóstico do médico, sem
      exame (como o `clinical`).
    """

    name = "secretaria"
    dias_iniciais = 28
    fracao_amostra = 0.10

    def _amostrado(self, case_id) -> bool:
        h = (int(case_id) * 2654435761) % (2 ** 32)
        return h / 2 ** 32 < self.fracao_amostra

    def choose_action(self, env) -> int:
        base = env.unwrapped
        case_id = env.current_case[0]
        if case_id in base.obs_cases.index:
            row = base.obs_cases.loc[case_id]
            sem_laudo = int(row["testd"]) == NOT_TESTED and int(row["testc"]) == NOT_TESTED
            if sem_laudo and base.t >= self.dias_iniciais and not self._amostrado(case_id):
                return DO_NOTHING
        return super().choose_action(env)
