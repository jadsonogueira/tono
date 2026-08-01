"""Testes da histerese de troca de tom (Session._maybe_update_key).

Simula uma sequência de estimativas de tom (sem áudio real) para verificar
que: (1) a 1ª detecção troca na hora; (2) uma ocorrência isolada de um tom
diferente não troca o campo harmônico; (3) duas ocorrências seguidas do
mesmo tom candidato confirmam a troca.
"""

import asyncio
import json

from backend.main import Session
from backend.theory.key import KeyEstimate


class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_text(self, text):
        self.sent.append(json.loads(text))


async def run():
    ws = FakeWS()
    s = Session(ws)

    sequence = [
        KeyEstimate(tonic_pc=0, tonic="C", mode="maior", confidence=0.9),
        KeyEstimate(tonic_pc=7, tonic="G", mode="maior", confidence=0.55),  # ruído isolado
        KeyEstimate(tonic_pc=0, tonic="C", mode="maior", confidence=0.9),   # volta ao C
        KeyEstimate(tonic_pc=7, tonic="G", mode="maior", confidence=0.6),   # candidato G (1/2)
        KeyEstimate(tonic_pc=7, tonic="G", mode="maior", confidence=0.6),   # candidato G (2/2) -> confirma
    ]
    idx = 0

    def fake_estimate(min_weight=5.0):
        nonlocal idx
        est = sequence[idx]
        idx += 1
        return est

    s.key.estimate = fake_estimate

    seen = []
    t = 0.0
    for _ in sequence:
        s.last_key_eval = t - 10.0  # força reavaliação (ignora o gate de tempo)
        await s._maybe_update_key(t)
        seen.append(s.field_key)
        t += 1.0

    assert seen[0] == "C-maior", f"1ª detecção deveria trocar na hora: {seen}"
    assert seen[1] == "C-maior", f"ruído isolado não deveria trocar o tom: {seen}"
    assert seen[2] == "C-maior", seen
    assert seen[3] == "C-maior", f"1ª ocorrência de G não deveria confirmar ainda: {seen}"
    assert seen[4] == "G-maior", f"2ª ocorrência seguida de G deveria confirmar a troca: {seen}"

    field_messages = [m for m in ws.sent if m["type"] == "field"]
    assert len(field_messages) == 2, (
        f"campo harmônico só deveria ser reconstruído nas trocas confirmadas "
        f"(C na 1ª detecção, G na confirmação): {len(field_messages)}"
    )
    print("PASS key hysteresis")


if __name__ == "__main__":
    asyncio.run(run())
