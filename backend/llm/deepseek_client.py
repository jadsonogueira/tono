"""Camada de raciocínio harmônico via DeepSeek (SDK OpenAI-compatível).

Refina a cifra de um lote de compassos. Nunca trava a UI: em erro/timeout,
o chamador simplesmente mantém o acorde da heurística.

NOTA: nenhum modelo DeepSeek recebe áudio. Só símbolos (JSON de notas/tom).
"""

import json
import os
from typing import List, Optional

from .prompts import PREDICT_SYSTEM_PROMPT, SYSTEM_PROMPT

# Modelos atuais da família DeepSeek (v4). NÃO usar deepseek-chat/reasoner.
MODEL_FLASH = os.environ.get("DEEPSEEK_MODEL_FLASH", "deepseek-v4-flash")
MODEL_PRO = os.environ.get("DEEPSEEK_MODEL_PRO", "deepseek-v4-pro")
BASE_URL = os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
# Os modelos v4 raciocinam antes de responder: a chamada real leva ~5-10 s.
# Um timeout curto (o antigo 2 s) fazia TODO refino falhar em silêncio.
TIMEOUT_S = float(os.environ.get("DEEPSEEK_TIMEOUT", "15.0"))

# Os tokens de raciocínio saem do mesmo orçamento de max_tokens. Se o budget
# for apertado, o raciocínio consome tudo e o content volta VAZIO. Por isso
# estes valores são folgados — não são o tamanho da resposta, e sim o teto
# raciocínio + resposta.
MAX_TOKENS_REFINE = int(os.environ.get("DEEPSEEK_MAX_TOKENS_REFINE", "2000"))
MAX_TOKENS_PREDICT = int(os.environ.get("DEEPSEEK_MAX_TOKENS_PREDICT", "3000"))


def _content_or_none(resp, label: str) -> Optional[str]:
    """Extrai o texto da resposta, avisando claramente quando vier vazio.

    Vazio normalmente significa que os tokens de raciocínio consumiram todo o
    max_tokens — o sintoma é silencioso, então vale um log específico.
    """
    choice = resp.choices[0]
    content = (choice.message.content or "").strip()
    if content:
        return content
    reasoning = getattr(choice.message, "reasoning_content", None)
    used = getattr(resp.usage, "completion_tokens", "?")
    print(
        f"[deepseek] {label}: resposta vazia "
        f"(finish_reason={choice.finish_reason}, completion_tokens={used}, "
        f"raciocinou={'sim' if reasoning else 'não'}) — aumente DEEPSEEK_MAX_TOKENS_*"
    )
    return None


class DeepSeekClient:
    def __init__(self):
        self._client = None
        self.enabled = bool(os.environ.get("DEEPSEEK_API_KEY"))

    def _ensure(self):
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=BASE_URL,
                api_key=os.environ["DEEPSEEK_API_KEY"],
                timeout=TIMEOUT_S,
            )

    def refine(self, payload: dict, heavy: bool = False) -> Optional[List[dict]]:
        """Refina os compassos. Retorna lista de dicts do schema, ou None.

        payload: {tom, campo, compassos:[{indice, notas:[{pc,dur,forte}], provisorio}]}
        heavy=True usa o modelo pro (reharmonização sob demanda).
        """
        if not self.enabled:
            return None
        try:
            self._ensure()
            model = MODEL_PRO if heavy else MODEL_FLASH
            resp = self._client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                temperature=0.2,
                max_tokens=MAX_TOKENS_REFINE,
            )
            content = _content_or_none(resp, "refino")
            if content is None:
                return None
            data = json.loads(content)
            return data.get("compassos", [])
        except Exception as exc:  # noqa: BLE001 — nunca propaga p/ a UI
            # Importante: nunca logar a chave. Só a classe do erro.
            print(f"[deepseek] refino falhou: {type(exc).__name__}: {exc}")
            return None

    def predict_next(self, payload: dict, heavy: bool = False) -> Optional[dict]:
        """Prevê o próximo acorde. Retorna {proximos:[...], justificativa} ou None.

        payload: {tom, campo, progressao:[<romanos>], palpite_local:[<cifras>]}
        heavy=True usa o modelo pro (raciocínio mais forte, porém mais lento).
        """
        if not self.enabled:
            return None
        try:
            self._ensure()
            resp = self._client.chat.completions.create(
                model=MODEL_PRO if heavy else MODEL_FLASH,
                messages=[
                    {"role": "system", "content": PREDICT_SYSTEM_PROMPT},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                response_format={"type": "json_object"},
                temperature=0.3,
                max_tokens=MAX_TOKENS_PREDICT,
            )
            content = _content_or_none(resp, "previsão")
            if content is None:
                return None
            return json.loads(content)
        except Exception as exc:  # noqa: BLE001 — nunca propaga p/ a UI
            print(f"[deepseek] previsão falhou: {type(exc).__name__}: {exc}")
            return None
