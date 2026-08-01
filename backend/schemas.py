"""Modelos das mensagens do protocolo WebSocket (servidor -> cliente).

Cliente -> servidor é sempre binário (frames Float32 PCM 16 kHz mono),
então não precisa de schema pydantic.
"""

from typing import List, Optional

from pydantic import BaseModel


class NoteMsg(BaseModel):
    type: str = "note"
    pitch_class: int
    name: str          # nome em português (ex.: "Ré")
    midi: int
    confidence: float


class KeyMsg(BaseModel):
    type: str = "key"
    tonic: str
    tonic_pc: int
    mode: str
    confidence: float


class FieldMsg(BaseModel):
    type: str = "field"
    tonic: str
    mode: str
    chords: List[dict]   # Chord.to_dict()


class ChordMsg(BaseModel):
    type: str = "chord"
    bar: int
    cifra: str
    cifra7: Optional[str] = None
    roman: Optional[str] = None
    score: Optional[float] = None
    provisional: bool = True
    justificativa: Optional[str] = None


class PredictMsg(BaseModel):
    type: str = "predict"
    bar: int                       # compasso-alvo (o próximo)
    top: List[dict]                # [{cifra, cifra7?, roman, prob, source}]
    source: Optional[str] = None   # "deepseek" quando refinado pelo LLM
    justificativa: Optional[str] = None


class StatusMsg(BaseModel):
    type: str = "status"
    message: str
    deepseek: bool = False
