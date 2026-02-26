# roma-examples

![agentic-ai](https://img.shields.io/badge/agentic--ai-blue) ![multi-agent](https://img.shields.io/badge/multi--agent-blue) ![llm](https://img.shields.io/badge/llm-blue) ![dspy](https://img.shields.io/badge/dspy-blue) ![python](https://img.shields.io/badge/python-3.12%2B-blue) ![roma](https://img.shields.io/badge/roma-0.1.0-blue) ![openrouter](https://img.shields.io/badge/openrouter-supported-green) ![grok](https://img.shields.io/badge/grok-supported-green) ![huggingface](https://img.shields.io/badge/huggingface-supported-orange)

Runnable examples for [ROMA](https://github.com/sentient-agi/ROMA) — the Recursive Open Meta-Agent framework by [Sentient AGI](https://github.com/sentient-agi).

![ROMA demo](demo.gif)

ROMA decomposes any goal into a DAG of subtasks and solves them through a five-stage pipeline: **Atomizer → Planner → Executor → Aggregator → Verifier**. This repo shows you exactly how to use it, from a single function call to a fully wired manual pipeline — including running ROMA entirely on open-source HuggingFace models.

---

## What's inside

| Demo | Description |
|------|-------------|
| `one_shot` | `solve()` — one call, full pipeline, done |
| `pipeline` | Step through each module manually (inspect every stage) |
| `async_demo` | `async_event_solve()` — parallel subtask execution |
| `custom` | Pass any task from the CLI, get a result + DAG trace |
| `huggingface` | HuggingFace + ROMA — open-source models as the LLM backend, plus HF Inference → ROMA context enrichment |

---

## Quickstart

**Prerequisites:** Python 3.12+, at least one LLM API key

```bash
git clone https://github.com/Julian-dev28/roma-examples.git
cd roma-examples

pip install roma-dspy python-dotenv huggingface_hub

cp .env.example .env
# open .env and add your key — XAI_API_KEY, OPENROUTER_API_KEY, OPENAI_API_KEY,
# HUGGINGFACE_API_KEY, etc.

python app.py
```

That opens an interactive menu. To run a specific demo directly:

```bash
python app.py --demo one_shot
python app.py --demo pipeline
python app.py --demo async_demo
python app.py --demo custom --task "Draft a go-to-market strategy for a developer tools startup"
python app.py --demo huggingface
```

---

## Supported LLM providers

ROMA uses [DSPy](https://github.com/stanfordnlp/dspy) + [LiteLLM](https://github.com/BerriAI/litellm) under the hood, so any LiteLLM-compatible model string works. The app auto-detects which key you have and selects models accordingly.

| Provider | Key | Example models |
|----------|-----|----------------|
| [OpenRouter](https://openrouter.ai) | `OPENROUTER_API_KEY` | `openrouter/google/gemini-2.5-flash` |
| [xAI](https://x.ai) | `XAI_API_KEY` | `xai/grok-3-latest`, `xai/grok-3-mini-latest` |
| [OpenAI](https://platform.openai.com) | `OPENAI_API_KEY` | `openai/gpt-4o-mini` |
| [Anthropic](https://console.anthropic.com) | `ANTHROPIC_API_KEY` | `anthropic/claude-sonnet-4-5` |
| [Google](https://aistudio.google.com) | `GOOGLE_API_KEY` | `google/gemini-2.0-flash` |
| [Fireworks](https://fireworks.ai) | `FIREWORKS_API_KEY` | `fireworks_ai/.../kimi-k2` |
| [HuggingFace](https://huggingface.co/settings/tokens) | `HUGGINGFACE_API_KEY` | `Qwen/Qwen2.5-7B-Instruct` (Demo 5) |

> Only one key is required. OpenRouter is the easiest option since a single key covers every provider.
> **HuggingFace-only?** Set `HUGGINGFACE_API_KEY` and run Demo 5 — no commercial key needed.

---

## How ROMA works

```
                        ┌─────────────────────────────────────────────┐
                        │                  RecursiveSolver              │
                        │                                               │
  goal ──► Atomizer ────┤  is_atomic = True  ──────────► Executor      │
           (plan/exec?) │                                    │          │
                        │  is_atomic = False                 │          │
                        │       │                            ▼          │
                        │       ▼                         result        │
                        │    Planner                                    │
                        │  [sub₁, sub₂, sub₃]                          │
                        │       │                                       │
                        │       ▼ (parallel when no dependencies)       │
                        │  Executor × N ──► subtask results             │
                        │       │                                       │
                        │       ▼                                       │
                        │   Aggregator ──► synthesized_result           │
                        │       │                                       │
                        │       ▼                                       │
                        │   Verifier ──► verdict (bool) + feedback      │
                        └─────────────────────────────────────────────┘
```

Each stage is independently configurable — swap models, attach tools, or skip stages entirely depending on your use case.

---

## Code examples

### Simplest possible usage

```python
from roma_dspy import solve

result = solve("Explain the CAP theorem in plain English", max_depth=2)
print(result.result)
```

### Manual pipeline with per-stage model control

```python
from roma_dspy import Atomizer, Planner, Executor, Aggregator, Verifier

atomizer  = Atomizer(model="xai/grok-3-mini-latest")
planner   = Planner(model="xai/grok-3-latest")
executor  = Executor(model="xai/grok-3-latest")
aggregator = Aggregator(model="xai/grok-3-latest")
verifier  = Verifier(model="xai/grok-3-mini-latest")

atomized = atomizer.forward("Compare REST and GraphQL for a mobile API")

if not atomized.is_atomic:
    plan = planner.forward("Compare REST and GraphQL for a mobile API")
    results = [executor.forward(s.goal) for s in plan.subtasks]
    filled  = [s.model_copy(update={"result": r.output})
               for s, r in zip(plan.subtasks, results)]
    agg     = aggregator.forward("Compare REST and GraphQL for a mobile API", filled)
    verdict = verifier.forward("Compare REST and GraphQL for a mobile API",
                               agg.synthesized_result)
    print(agg.synthesized_result)
    print("Passes verification:", verdict.verdict)
```

### Async parallel execution

```python
import asyncio
from roma_dspy import async_event_solve

async def main():
    node = await async_event_solve(
        "Build a week-long learning plan for Kubernetes",
        max_depth=2,
        concurrency=4,
    )
    print(node.result)

asyncio.run(main())
```

### HuggingFace models as ROMA's LLM backend

Run the entire ROMA pipeline on an open-source HuggingFace model — no commercial API key required.

```python
import os
from roma_dspy import solve
from roma_dspy.config.schemas.agents import AgentConfig, LLMConfig
from roma_dspy.config.schemas.root import AgentsConfig, ROMAConfig, RuntimeConfig

HF_TOKEN  = os.environ["HUGGINGFACE_API_KEY"]
HF_MODEL  = "Qwen/Qwen2.5-7B-Instruct"
HF_ENDPOINT = "https://router.huggingface.co/v1"

# Route LiteLLM's openai/ provider to HuggingFace's OpenAI-compatible endpoint
os.environ["OPENAI_API_BASE"] = HF_ENDPOINT
os.environ["OPENAI_API_KEY"]  = HF_TOKEN

litellm_model = f"openai/{HF_MODEL}"
agents = AgentsConfig(
    atomizer=AgentConfig(llm=LLMConfig(model=litellm_model, temperature=0.1, max_tokens=1_000)),
    planner=AgentConfig(llm=LLMConfig(model=litellm_model, temperature=0.3, max_tokens=3_000)),
    executor=AgentConfig(llm=LLMConfig(model=litellm_model, temperature=0.5, max_tokens=4_000)),
    aggregator=AgentConfig(llm=LLMConfig(model=litellm_model, temperature=0.2, max_tokens=4_000)),
    verifier=AgentConfig(llm=LLMConfig(model=litellm_model, temperature=0.0, max_tokens=500)),
)
config = ROMAConfig(agents=agents, runtime=RuntimeConfig(max_depth=2, timeout=600))

node = solve("Summarise transformers in 3 key points with one application each", config=config)
print(node.result)
```

### Direct HuggingFace Inference → ROMA enrichment

Call a specialised HF model first, then pass its output into ROMA for deeper reasoning.

```python
import os
from huggingface_hub import InferenceClient
from roma_dspy import solve

client = InferenceClient(token=os.environ["HUGGINGFACE_API_KEY"])

# Step 1: extract facts with a HuggingFace model
completion = client.chat.completions.create(
    model="Qwen/Qwen2.5-7B-Instruct",
    messages=[{"role": "user", "content": "List 3 LLM breakthroughs since 2020, one per line."}],
    max_tokens=200,
)
facts = completion.choices[0].message.content.strip()

# Step 2: let ROMA reason over those facts
node = solve(f"Given these breakthroughs:\n{facts}\n\nExplain the practical impact of each.")
print(node.result)
```

---

## Project structure

```
roma-examples/
├── app.py          # interactive demo app (5 demos, CLI flags)
├── .env.example    # copy → .env, add your key(s)
├── requirements.txt
└── README.md
```

---

## Resources

- [ROMA repo](https://github.com/sentient-agi/ROMA) — framework source, benchmarks, Docker setup
- [roma-dspy on PyPI](https://pypi.org/project/roma-dspy/)
- [DSPy docs](https://dspy.ai) — the underlying LLM programming framework
- [LiteLLM docs](https://docs.litellm.ai) — provider/model reference
- [HuggingFace Inference API](https://huggingface.co/docs/api-inference) — serverless model hosting
