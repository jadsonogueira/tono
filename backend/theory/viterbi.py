"""Suavização por Viterbi: corrige retroativamente a escolha de acorde de um
compasso usando o contexto de compassos vizinhos, em vez de decidir cada
compasso de forma gulosa e isolada (o que `chord_heuristic.best_chord` faz
hoje, compasso a compasso, olhando só para trás via `prev_chord`).

É o desenho clássico de harmonização automática via HMM: estado = grau do
campo diatônico, emissão = encaixe melódico do compasso (`score_chord`),
transição = função harmônica (prior + Markov aprendido, já calculados em
`ChordPredictor`). Ver Sheng Xu et al., "Melody Informed Musical Chord
Generation Using HMM" (decodificação por Viterbi sobre estados = graus); e a
prática usual de reconhecimento de acordes em áudio, que usa suavização
temporal + Viterbi para reduzir ruído de decisões quadro a quadro.

Roda sobre uma janela curta (poucos compassos) para não adicionar latência
grande: o objetivo é corrigir o compasso mais antigo da janela assim que os
compassos seguintes derem contexto suficiente — não re-harmonizar a música
inteira a cada chamada.
"""

from typing import List, Sequence

import numpy as np


def decode(emissions: Sequence[Sequence[float]], transition: Sequence[Sequence[float]]) -> List[int]:
    """Sequência de estados (graus) mais provável dado `emissions[t][estado]`
    e `transition[i][j]` (peso de ir do estado i para o estado j).

    `transition` não precisa somar 1 por linha (é normalizado aqui). Roda em
    log-domain com piso pequeno para tolerar emissões <= 0 (scores de
    `score_chord` podem ser negativos ou zero).
    """
    n_steps = len(emissions)
    if n_steps == 0:
        return []
    n_states = len(emissions[0])

    trans = np.clip(np.array(transition, dtype=float), 1e-6, None)
    trans = trans / trans.sum(axis=1, keepdims=True)
    log_trans = np.log(trans)

    def emission_log(vec: Sequence[float]) -> np.ndarray:
        arr = np.clip(np.array(vec, dtype=float), 0.0, None) + 1e-3
        return np.log(arr / arr.sum())

    log_delta = emission_log(emissions[0])
    backptr = np.zeros((n_steps, n_states), dtype=int)

    for t in range(1, n_steps):
        # trans_scores[i, j] = prob. acumulada até t-1 no estado i + log P(i->j)
        trans_scores = log_delta[:, None] + log_trans
        best_from = np.argmax(trans_scores, axis=0)
        best_score = trans_scores[best_from, np.arange(n_states)]
        backptr[t] = best_from
        log_delta = best_score + emission_log(emissions[t])

    path = [int(np.argmax(log_delta))]
    for t in range(n_steps - 1, 0, -1):
        path.append(int(backptr[t, path[-1]]))
    path.reverse()
    return path
