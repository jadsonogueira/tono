# tono — canto → cifra em tempo real

Web-app que ouve **uma voz solo cantando**, detecta a nota em tempo real,
estima o **tom**, gera o **campo harmônico** e sugere a **cifra** compasso a
compasso. A camada de raciocínio harmônico usa a família **DeepSeek** (opcional).

> ⚠️ Voz solo dá melodia, não harmonia real. A cifra é uma **sugestão inferida**
> — a mesma melodia aceita vários acordes do campo. Isso está explícito na UI.

## Arquitetura

```
Navegador (WebAudio 16 kHz) ──WS binário──► FastAPI
  captura mic, frames 2048                    pitch (pYIN) → estabiliza → nota
  renderiza nota/tom/campo/cifra ◄──WS JSON── tom (Krumhansl-Schmuckler)
                                              campo harmônico (determinístico)
                                              acorde heurístico (rápido, ~200ms)
                                              DeepSeek refina (assíncrono)
```

Dois níveis para dar sensação de tempo real:
- **Rápido (local):** heurística → acorde provisório imediato.
- **Lento (DeepSeek):** refina 1–2 compassos depois e corrige a tela.

Se a chave do DeepSeek faltar/expirar, o app **continua funcionando** só com a
heurística — nunca trava esperando o LLM.

## Estrutura

```
tono/
├── backend/
│   ├── main.py              # FastAPI + WebSocket + orquestração por sessão
│   ├── schemas.py           # mensagens WS (pydantic)
│   ├── audio/               # buffer, pitch (pYIN), estabilização
│   ├── theory/              # tom, campo harmônico, heurística de acorde
│   └── llm/                 # cliente DeepSeek + prompt harmônico
├── frontend/                # index.html, app.js, worklet.js (WebAudio)
├── Dockerfile               # serve backend + frontend na porta 3055
└── .env                     # DEEPSEEK_API_KEY
```

## Rodar em dev (sem Docker)

```bash
cd /home/synkra/tono
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
cp .env.example .env   # opcional: colocar DEEPSEEK_API_KEY
uvicorn backend.main:app --host 0.0.0.0 --port 3055
# abrir http://localhost:3055
```

> O microfone do navegador só funciona em `https://` ou `localhost`. Em produção,
> o acesso é via `https://tono.synkra.ca` (nginx + Let's Encrypt), que também
> resolve o `wss://` do WebSocket.

## Rodar em produção (stack synkra)

Já integrado ao `docker-compose.yml` central e ao nginx (`conf.d/tono.conf`,
com upgrade de WebSocket). Porta interna: **3055**.

```bash
cd /home/synkra
docker compose build tono
docker compose up -d tono
# emitir o certificado (uma vez) e recarregar o nginx:
#   certbot ... -d tono.synkra.ca
#   docker compose exec nginx nginx -s reload
```

## Modelos DeepSeek

- `deepseek-v4-flash` — loop de refino (rápido/barato).
- `deepseek-v4-pro` — reharmonização pesada sob demanda.
- **Não** usar `deepseek-chat` / `deepseek-reasoner` (desativados em 24/07/2026).
- Chave só via `DEEPSEEK_API_KEY`. Nunca é logada.

## Fases de construção (referência)

- **0** Esqueleto: tubo de áudio ponta a ponta ✅
- **1** Nota na tela (pYIN + estabilização) ✅
- **2** Tom + campo harmônico ✅
- **3** Acorde heurístico por compasso ✅
- **4** DeepSeek refina a cifra ✅ (ativa com a chave)
- **5** Qualidade de previsão e detecção de tom ✅ — ver abaixo
- **6** Polimento: CREPE, beat tracking real, exportação — futuro

### Fase 5 — melhorias de previsão/tom (fundamentadas em teoria musical/MIR)

- **Perfis de tom empíricos**: perfis de Temperley/"Kostka-Payne" (1999) como
  padrão em vez de Krumhansl-Kessler puro, selecionável por `keyProfile`
  ("krumhansl" | "temperley"); confiança agora é um posterior softmax sobre
  as 24 correlações, não mais uma fórmula ad hoc.
- **Histerese na troca de tom**: exige `KEY_SWITCH_CONFIRMATIONS` reavaliações
  seguidas concordando antes de trocar campo/memória (evita flicker); a 1ª
  detecção continua instantânea.
- **Notas de passagem/bordadura**: notas fora do acorde que se encaixam no
  padrão clássico de passagem/bordadura (aproximadas e abandonadas por grau
  conjunto) quase não penalizam mais o acorde — antes toda nota "estranha"
  levava a mesma penalidade fixa.
- **Acordes emprestados** (bIII, bVI, bVII): adicionados ao campo expandido,
  com base em estatísticas de corpus de rock/pop (de Clercq & Temperley,
  2011) que mostram bVII como um dos acordes pós-tônica mais comuns.
- **Suavização por Viterbi**: janela deslizante (`viterbiWindow`, padrão 4
  compassos) corrige retroativamente o compasso mais antigo da janela usando
  contexto futuro, em vez de decisão gulosa compasso a compasso.
- **Cadência de frase**: reforça V/vii°→I quando o compasso-alvo inicia uma
  frase nova (`phraseLen`, padrão 4 compassos).
- **Correção de erro de oitava no YIN**: prefere o candidato de frequência
  mais aguda quando dois mínimos do CMND são comparáveis (mesma lógica do
  pYIN de Mauch & Dixon, 2014).
- **Viés de resolução melódica**: usa a última nota cantada para reforçar
  acordes que contêm o alvo de resolução esperado (sensível→tônica, 4ª→3ª).

## Critérios de aceitação

- Escala de Dó maior → identifica cada nota e estabiliza (não pisca).
- Melodia em tom claro → tom certo em < 8 s.
- Campo harmônico bate com a teoria.
- Acorde provisório < 1 s/compasso; DeepSeek corrige depois sem travar.
- Chave inválida → segue na heurística, sem crashar.
