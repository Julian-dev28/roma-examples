#!/usr/bin/env python3
"""
ROMA Example App
================
Demonstrates the Recursive Open Meta-Agent framework via four progressively
richer patterns:

  1. one_shot    — high-level solve() shortcut
  2. pipeline    — manual Atomizer → Planner → Executor → Aggregator → Verifier
  3. async_demo  — async event-driven solving with live status output
  4. custom      — bring your own task from the command line

Usage:
    python app.py                        # interactive menu
    python app.py --demo one_shot
    python app.py --demo pipeline
    python app.py --demo async_demo
    python app.py --demo custom --task "Summarise the history of Rome in 3 bullets"
"""

import argparse
import asyncio
import os
import sys
import textwrap
from pathlib import Path

# ---------------------------------------------------------------------------
# Env loading (optional: python-dotenv)
# ---------------------------------------------------------------------------
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ---------------------------------------------------------------------------
# Validate that at least one LLM key is present before importing ROMA
# ---------------------------------------------------------------------------
LLM_KEYS = [
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GOOGLE_API_KEY",
    "FIREWORKS_API_KEY",
    "XAI_API_KEY",
    "HUGGINGFACE_API_KEY",  # enables Demo 5 (HuggingFace + ROMA)
    "HF_TOKEN",             # alternative HuggingFace env var
]

if not any(len(os.getenv(k, "")) >= 10 for k in LLM_KEYS):
    sys.exit(
        "\n[ERROR] No LLM API key found.\n"
        "Set at least one of: " + ", ".join(LLM_KEYS) + "\n"
        "Copy .env.example → .env and fill in your key.\n"
        "HuggingFace-only users: set HUGGINGFACE_API_KEY and run Demo 5.\n"
    )

# ---------------------------------------------------------------------------
# ROMA imports
# ---------------------------------------------------------------------------
import dspy
from roma_dspy import (
    Atomizer,
    Planner,
    Executor,
    Aggregator,
    Verifier,
    RecursiveSolver,
    SubTask,
    solve,
    async_event_solve,
)
from roma_dspy.config.schemas.agents import AgentConfig, LLMConfig
from roma_dspy.config.schemas.root import AgentsConfig, ROMAConfig, RuntimeConfig

# ---------------------------------------------------------------------------
# Pretty-print helpers
# ---------------------------------------------------------------------------
WIDTH = 72

def banner(title: str) -> None:
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)

def section(title: str) -> None:
    print(f"\n{'─' * WIDTH}")
    print(f"  {title}")
    print(f"{'─' * WIDTH}")

def wrap(text: str, indent: int = 2) -> str:
    prefix = " " * indent
    return textwrap.fill(
        str(text), width=WIDTH - indent,
        initial_indent=prefix, subsequent_indent=prefix,
    )

def show_result(label: str, value) -> None:
    section(label)
    print(wrap(str(value)))

# ---------------------------------------------------------------------------
# Model / config helpers
# ---------------------------------------------------------------------------

# Provider preference order: OpenRouter → OpenAI → Anthropic → xAI → Google → Fireworks
def _key_is_real(env_var: str, min_len: int = 20) -> bool:
    """Return True only if the key looks like a real credential (not a placeholder)."""
    val = os.getenv(env_var, "")
    return len(val) >= min_len


def _pick_real_model(candidates: dict[str, str]) -> str:
    """Return first model whose provider key passes the reality check."""
    for model, env_key in candidates.items():
        if _key_is_real(env_key):
            return model
    raise RuntimeError(
        "No valid LLM key found. Make sure your .env key is the full secret, "
        "not a placeholder like 'sk-...'."
    )


try:
    FAST_MODEL = _pick_real_model({
        "openrouter/google/gemini-2.5-flash":             "OPENROUTER_API_KEY",
        "openai/gpt-4o-mini":                             "OPENAI_API_KEY",
        "anthropic/claude-haiku-4-5-20251001":            "ANTHROPIC_API_KEY",
        "xai/grok-3-mini-latest":                         "XAI_API_KEY",
        "google/gemini-2.0-flash":                        "GOOGLE_API_KEY",
        "fireworks_ai/accounts/fireworks/models/kimi-k2": "FIREWORKS_API_KEY",
    })
    REASON_MODEL = _pick_real_model({
        "openrouter/openai/gpt-4o-mini":                  "OPENROUTER_API_KEY",
        "openai/gpt-4o-mini":                             "OPENAI_API_KEY",
        "anthropic/claude-sonnet-4-5":                    "ANTHROPIC_API_KEY",
        "xai/grok-3-latest":                              "XAI_API_KEY",
        "google/gemini-2.0-flash":                        "GOOGLE_API_KEY",
        "fireworks_ai/accounts/fireworks/models/kimi-k2": "FIREWORKS_API_KEY",
    })
    EXEC_MODEL = _pick_real_model({
        "openrouter/anthropic/claude-sonnet-4-5":         "OPENROUTER_API_KEY",
        "anthropic/claude-sonnet-4-5":                    "ANTHROPIC_API_KEY",
        "openai/gpt-4o-mini":                             "OPENAI_API_KEY",
        "xai/grok-3-latest":                              "XAI_API_KEY",
        "google/gemini-2.0-flash":                        "GOOGLE_API_KEY",
        "fireworks_ai/accounts/fireworks/models/kimi-k2": "FIREWORKS_API_KEY",
    })
    _HAS_MAIN_LLM = True
except RuntimeError:
    # No commercial LLM key found — HuggingFace-only mode.
    # Demos 1-4 will show a skip notice; Demo 5 works with HUGGINGFACE_API_KEY.
    FAST_MODEL = REASON_MODEL = EXEC_MODEL = None
    _HAS_MAIN_LLM = False


def make_config(
    fast: str | None = None,
    reason: str | None = None,
    executor: str | None = None,
    max_depth: int = 3,
) -> ROMAConfig:
    """Build a ROMAConfig that assigns specific models to each pipeline stage.
    Runtime timeout is set to 600 s so it doesn't conflict with the default
    LLM timeout (also 600 s).
    """
    fast = fast or FAST_MODEL
    reason = reason or REASON_MODEL
    executor = executor or EXEC_MODEL
    agents = AgentsConfig(
        atomizer=AgentConfig(
            llm=LLMConfig(model=fast,   temperature=0.1, max_tokens=1_000),
        ),
        planner=AgentConfig(
            llm=LLMConfig(model=reason, temperature=0.3, max_tokens=3_000),
        ),
        executor=AgentConfig(
            llm=LLMConfig(model=executor, temperature=0.5, max_tokens=4_000),
        ),
        aggregator=AgentConfig(
            llm=LLMConfig(model=reason, temperature=0.2, max_tokens=4_000),
        ),
        verifier=AgentConfig(
            llm=LLMConfig(model=fast,   temperature=0.0, max_tokens=500),
        ),
    )
    return ROMAConfig(
        agents=agents,
        runtime=RuntimeConfig(max_depth=max_depth, timeout=600, verbose=False),
    )


# ---------------------------------------------------------------------------
# Guard helper for demos that require a commercial LLM key
# ---------------------------------------------------------------------------

def _require_main_llm(demo_name: str) -> bool:
    """Print a skip notice and return False if no commercial LLM key is set."""
    if not _HAS_MAIN_LLM:
        print(wrap(
            f"[SKIP] Demo '{demo_name}' requires a commercial LLM key "
            "(OpenRouter, OpenAI, Anthropic, Google, Fireworks, or xAI). "
            "Set one in your .env file and restart. "
            "You can still run Demo 5 with only HUGGINGFACE_API_KEY."
        ))
        return False
    return True


# ---------------------------------------------------------------------------
# Demo 1 — High-level one-shot solve
# ---------------------------------------------------------------------------

def demo_one_shot() -> None:
    """
    The simplest possible ROMA usage: pass a task string to solve().
    ROMA internally runs Atomizer → Planner → Executor → Aggregator → Verifier
    and returns a completed TaskNode.
    """
    if not _require_main_llm("one_shot"):
        return
    banner("Demo 1 · One-Shot Solve")
    print(wrap(
        "Uses the top-level solve() helper. ROMA orchestrates everything "
        "internally — it checks whether the task needs decomposition, plans "
        "subtasks if required, executes them, aggregates, and verifies."
    ))

    task = (
        "List 5 key milestones in the history of artificial intelligence, "
        "one sentence each."
    )

    section("Task")
    print(wrap(task))
    print()

    config = make_config(max_depth=2)
    print(f"  fast model    : {FAST_MODEL}")
    print(f"  executor model: {EXEC_MODEL}")

    print("\n  Solving…", flush=True)
    node = solve(task, config=config)

    show_result(f"Status: {node.status}", node.result or "(no result)")


# ---------------------------------------------------------------------------
# Demo 2 — Manual pipeline (Atomizer → Planner → Executor → Aggregator → Verifier)
# ---------------------------------------------------------------------------

def demo_pipeline() -> None:
    """
    Walks through each ROMA module individually so you can inspect and
    customise every step.
    """
    if not _require_main_llm("pipeline"):
        return
    banner("Demo 2 · Manual Pipeline")
    print(wrap(
        "Instantiates each module separately with a specific model. This gives "
        "fine-grained control — different models per stage, custom tools on "
        "the Executor, or your own aggregation logic."
    ))

    task = (
        "Compare Python and Rust for systems programming: "
        "cover performance, safety, ecosystem, and learning curve."
    )

    section("Task")
    print(wrap(task))

    # --- Step 1: Atomizer ---------------------------------------------------
    section("Step 1 · Atomizer")
    print(wrap(
        "Decides whether the task is atomic (directly executable) or needs "
        "planning. Returns is_atomic (bool) and node_type."
    ))

    atomizer = Atomizer(model=FAST_MODEL)
    atomized = atomizer.forward(task)

    print(f"\n  is_atomic : {atomized.is_atomic}")
    print(f"  node_type : {atomized.node_type}")

    if atomized.is_atomic:
        print(wrap("\nTask is atomic — skipping Planner, going straight to Executor."))
        executor = Executor(model=EXEC_MODEL)
        res = executor.forward(task)
        show_result("Executor Result", res.output)
        return

    # --- Step 2: Planner ----------------------------------------------------
    section("Step 2 · Planner")
    print(wrap(
        "Decomposes the task into ordered SubTask objects, each with a typed "
        "goal (RETRIEVE / WRITE / THINK / CODE_INTERPRET / IMAGE_GENERATION)."
    ))

    planner = Planner(model=REASON_MODEL)
    plan = planner.forward(task)

    print(f"\n  Subtasks ({len(plan.subtasks)}):")
    for i, sub in enumerate(plan.subtasks, 1):
        print(f"\n  [{i}] {sub.goal}")
        print(f"       type        : {sub.task_type}")
        if sub.dependencies:
            print(f"       depends_on  : {sub.dependencies}")

    # --- Step 3: Executor ---------------------------------------------------
    section("Step 3 · Executor")
    print(wrap(
        "Resolves each subtask independently. Results are stored back on the "
        "SubTask objects so the Aggregator can reference them."
    ))

    executor = Executor(model=EXEC_MODEL)
    subtasks_with_results: list[SubTask] = []

    for i, sub in enumerate(plan.subtasks, 1):
        print(f"\n  Executing [{i}/{len(plan.subtasks)}]: {sub.goal[:60]}…")
        res = executor.forward(sub.goal)
        # Store result on a new SubTask (result field is Optional[str])
        filled = sub.model_copy(update={"result": res.output})
        subtasks_with_results.append(filled)
        preview = str(res.output)[:120]
        print(wrap(f"→ {preview}{'…' if len(str(res.output)) > 120 else ''}", indent=4))

    # --- Step 4: Aggregator -------------------------------------------------
    section("Step 4 · Aggregator")
    print(wrap(
        "Synthesises all SubTask results into a single, coherent final answer."
    ))

    aggregator = Aggregator(model=REASON_MODEL)
    aggregated = aggregator.forward(task, subtasks_with_results)

    show_result("Aggregated Answer", aggregated.synthesized_result)

    # --- Step 5: Verifier ---------------------------------------------------
    section("Step 5 · Verifier")
    print(wrap(
        "Validates the aggregated answer against the original goal. Returns a "
        "boolean verdict and optional corrective feedback."
    ))

    verifier = Verifier(model=FAST_MODEL)
    verdict = verifier.forward(task, aggregated.synthesized_result)

    print(f"\n  verdict  : {verdict.verdict}")
    if verdict.feedback:
        print(wrap(f"feedback : {verdict.feedback}"))


# ---------------------------------------------------------------------------
# Demo 3 — Async event-driven solving
# ---------------------------------------------------------------------------

async def _async_demo_inner() -> None:
    """
    async_event_solve() uses an event-loop controller that runs independent
    subtasks concurrently.  We poll the DAG while waiting to stream progress.
    """
    if not _require_main_llm("async_demo"):
        return
    banner("Demo 3 · Async Event-Driven Solve")
    print(wrap(
        "async_event_solve() uses an internal event-loop scheduler that runs "
        "independent subtasks concurrently. Here we show the final TaskNode "
        "after completion, with its child nodes listed."
    ))

    task = (
        "Create a concise study plan for learning machine learning from scratch: "
        "include foundational math, programming prerequisites, key algorithms, "
        "and recommended resources."
    )

    section("Task")
    print(wrap(task))
    print()

    config = make_config(max_depth=2)
    print(f"  model : {FAST_MODEL}")
    print("\n  Solving asynchronously…", flush=True)

    node = await async_event_solve(task, config=config, concurrency=3)

    section("Result")
    print(f"  status     : {node.status}")
    print(f"  task_id    : {node.task_id}")
    print(f"  children   : {len(node.children)}")

    if node.children:
        print("\n  Child nodes:")
        for child_id in node.children:
            print(f"    • {child_id}")

    show_result("Final Answer", node.result or "(no result)")


def demo_async() -> None:
    asyncio.run(_async_demo_inner())


# ---------------------------------------------------------------------------
# Demo 4 — Custom task via CLI
# ---------------------------------------------------------------------------

def demo_custom(task: str) -> None:
    """Run any task you provide via --task, using RecursiveSolver directly."""
    if not _require_main_llm("custom"):
        return
    banner("Demo 4 · Custom Task")
    section("Task")
    print(wrap(task))
    print()

    config = make_config(max_depth=3)
    solver = RecursiveSolver(config=config)

    print("  Solving with RecursiveSolver…\n", flush=True)
    node = solver.solve(task=task)

    show_result(f"Status: {node.status}", node.result or "(no result)")

    # Show execution DAG if available
    dag = getattr(solver, "last_dag", None)
    if dag:
        section("Execution DAG")
        try:
            from roma_dspy.core.utils.trace_formatter import format_dag_summary
            print(format_dag_summary(dag))
        except Exception:
            # Graceful fallback
            nodes = [dag.get_node(nid) for nid in (dag.get_all_node_ids() or [])]
            for n in nodes:
                if n:
                    print(f"  [{n.status:10s}] {(n.goal or '')[:65]}")

        try:
            exec_id = dag.get_execution_id()
            print(f"\n  Execution ID: {exec_id}")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Demo 5 — HuggingFace + ROMA
# ---------------------------------------------------------------------------

# HuggingFace model + endpoint constants.
# HF now exposes an OpenAI-compatible endpoint; we route LiteLLM through it
# using the "openai/" prefix while temporarily pointing OPENAI_API_BASE at HF.
# Swap HF_MODEL for any chat model available at huggingface.co/models.
HF_MODEL    = "Qwen/Qwen2.5-7B-Instruct"
HF_ENDPOINT = "https://router.huggingface.co/v1"


def _hf_is_available() -> bool:
    """True if a HuggingFace token is present in the environment."""
    val = os.getenv("HUGGINGFACE_API_KEY", "") or os.getenv("HF_TOKEN", "")
    return len(val) >= 10


def demo_huggingface() -> None:
    """
    Two integration patterns for HuggingFace + ROMA:

      Part A — HF model as ROMA's LLM backend.
        Configures every ROMA stage (Atomizer, Planner, Executor, Aggregator,
        Verifier) to call an open-source HuggingFace model via LiteLLM's
        huggingface/ provider, so no commercial API key is required.

      Part B — Direct HF Inference → ROMA context enrichment.
        Uses huggingface_hub.InferenceClient to call a specialised model for
        an initial extraction step, then wraps its output into a ROMA solve()
        call so the recursive pipeline can reason over the results.
    """
    banner("Demo 5 · HuggingFace + ROMA")
    print(wrap(
        "Combines open-source HuggingFace models with ROMA's recursive "
        "multi-agent orchestration. Part A powers the full ROMA pipeline with "
        "an HF model; Part B calls HF directly for structured extraction, "
        "then hands the output to ROMA for deeper analysis."
    ))

    if not _hf_is_available():
        print(wrap(
            "\n[SKIP] No HuggingFace API key found. "
            "Set HUGGINGFACE_API_KEY (or HF_TOKEN) in your .env file. "
            "Get a free token at https://huggingface.co/settings/tokens"
        ))
        return

    hf_token = os.getenv("HUGGINGFACE_API_KEY") or os.getenv("HF_TOKEN")
    # Ensure both env vars are set so huggingface_hub and LiteLLM find the key.
    os.environ.setdefault("HUGGINGFACE_API_KEY", hf_token)
    os.environ.setdefault("HF_TOKEN", hf_token)

    # LiteLLM model string: "openai/<model>" + OPENAI_API_BASE → HF endpoint.
    litellm_hf_model = f"openai/{HF_MODEL}"

    # ── Part A: HF model as ROMA's LLM backend ─────────────────────────────
    section("Part A · HF Model as ROMA Backend")
    print(wrap(
        f"Configuring all ROMA agents to use {HF_MODEL} via HuggingFace's "
        "OpenAI-compatible Inference API. The full Atomizer → Planner → "
        "Executor → Aggregator → Verifier pipeline runs powered entirely "
        "by an open-source model — no commercial API key required."
    ))

    task_a = (
        "Summarise the transformer architecture in 3 key points, "
        "then suggest one real-world application for each point."
    )
    section("Task A")
    print(wrap(task_a))
    print(f"\n  model    : {HF_MODEL}")
    print(f"  endpoint : {HF_ENDPOINT}")

    # Temporarily route LiteLLM's openai/ provider to HF's endpoint.
    # We save/restore so we don't clobber an existing OPENAI_API_KEY.
    _saved_base = os.environ.pop("OPENAI_API_BASE", None)
    _saved_key  = os.environ.pop("OPENAI_API_KEY",  None)
    os.environ["OPENAI_API_BASE"] = HF_ENDPOINT
    os.environ["OPENAI_API_KEY"]  = hf_token

    try:
        hf_config = make_config(
            fast=litellm_hf_model,
            reason=litellm_hf_model,
            executor=litellm_hf_model,
            max_depth=2,
        )
        print("\n  Solving with HuggingFace model…", flush=True)
        node_a = solve(task_a, config=hf_config)
        show_result(f"Status: {node_a.status}", node_a.result or "(no result)")
    except Exception as exc:
        print(wrap(
            f"\n  [Note] HF Inference API error: {exc}\n"
            f"  Try changing HF_MODEL (line ~457) to another instruction-"
            "tuned model available at huggingface.co/models."
        ))
    finally:
        # Restore original env vars regardless of success/failure.
        if _saved_base is not None:
            os.environ["OPENAI_API_BASE"] = _saved_base
        else:
            os.environ.pop("OPENAI_API_BASE", None)
        if _saved_key is not None:
            os.environ["OPENAI_API_KEY"] = _saved_key
        else:
            os.environ.pop("OPENAI_API_KEY", None)

    # ── Part B: Direct HF Inference → ROMA context enrichment ──────────────
    section("Part B · HF Inference → ROMA Context Enrichment")
    print(wrap(
        "Calls huggingface_hub.InferenceClient directly (provider='hf-inference') "
        "to extract structured facts, then feeds those facts into ROMA's "
        "solve() so the recursive pipeline can produce a deeper analysis."
    ))

    try:
        from huggingface_hub import InferenceClient

        # No provider specified → HF router auto-selects the best available
        # provider (Together, Novita, Nebius, etc.) for the model.
        client = InferenceClient(token=hf_token)

        hf_prompt = (
            "List exactly 3 major breakthroughs in large language model "
            "research since 2020, one per line, each in one sentence."
        )
        print(f"\n  HF prompt : {hf_prompt}")
        print(f"  model     : {HF_MODEL}")
        print("  Querying HF Inference API…", flush=True)

        completion = client.chat.completions.create(
            model=HF_MODEL,
            messages=[{"role": "user", "content": hf_prompt}],
            max_tokens=250,
            temperature=0.4,
        )
        hf_facts = completion.choices[0].message.content.strip()
        show_result("HF Raw Output", hf_facts)

        # Pass the extracted facts to ROMA for deeper reasoning.
        enriched_task = (
            f"Given these recent LLM breakthroughs:\n{hf_facts}\n\n"
            "For each breakthrough, explain its practical impact on real-world "
            "AI applications in one concise paragraph."
        )
        print(wrap("\n  Passing HF output to ROMA for deeper analysis…"))

        # Use commercial model if available, otherwise fall back to HF endpoint.
        if _HAS_MAIN_LLM:
            analysis_config = make_config(max_depth=2)
        else:
            _saved_base = os.environ.pop("OPENAI_API_BASE", None)
            _saved_key  = os.environ.pop("OPENAI_API_KEY",  None)
            os.environ["OPENAI_API_BASE"] = HF_ENDPOINT
            os.environ["OPENAI_API_KEY"]  = hf_token
            analysis_config = make_config(
                fast=litellm_hf_model, reason=litellm_hf_model,
                executor=litellm_hf_model, max_depth=2,
            )

        try:
            node_b = solve(enriched_task, config=analysis_config)
            show_result(
                f"ROMA Analysis  (status: {node_b.status})",
                node_b.result or "(no result)",
            )
        finally:
            if not _HAS_MAIN_LLM:
                if _saved_base is not None:
                    os.environ["OPENAI_API_BASE"] = _saved_base
                else:
                    os.environ.pop("OPENAI_API_BASE", None)
                if _saved_key is not None:
                    os.environ["OPENAI_API_KEY"] = _saved_key
                else:
                    os.environ.pop("OPENAI_API_KEY", None)

    except ImportError:
        print(wrap(
            "  [SKIP] huggingface_hub is not installed. "
            "Run: pip install huggingface_hub"
        ))
    except Exception as exc:
        print(wrap(f"  [Error] {exc}"))


# ---------------------------------------------------------------------------
# Interactive menu
# ---------------------------------------------------------------------------

DEMOS: dict[str, tuple[str, str, object]] = {
    "1": ("one_shot",      "High-level one-shot solve()",              demo_one_shot),
    "2": ("pipeline",      "Manual 5-stage pipeline (step-by-step)",   demo_pipeline),
    "3": ("async_demo",    "Async event-driven solving",               demo_async),
    "5": ("huggingface",   "HuggingFace + ROMA  [requires HF token]",  demo_huggingface),
}

def interactive_menu() -> None:
    banner("ROMA — Recursive Open Meta-Agent · Example App")
    print(wrap(
        "ROMA decomposes complex goals into a DAG of subtasks and solves them "
        "recursively using a configurable pipeline of LLM-powered modules: "
        "Atomizer → Planner → Executor → Aggregator → Verifier."
    ))
    print()
    print("  Available demos:")
    for key, (name, desc, _) in DEMOS.items():
        print(f"    [{key}] {desc}")
    print("    [q] Quit")
    print()
    if _HAS_MAIN_LLM:
        print("  Commercial LLM models:")
        print(f"    fast     : {FAST_MODEL}")
        print(f"    reasoning: {REASON_MODEL}")
        print(f"    executor : {EXEC_MODEL}")
    else:
        print("  [!] No commercial LLM key — demos 1-3 are unavailable.")
        print("      Set an OpenRouter/OpenAI/Anthropic/etc. key to enable them.")
    hf_status = "configured" if _hf_is_available() else "not set  (add to .env)"
    print(f"  HuggingFace  : {hf_status}")
    print()

    while True:
        choice = input("  Choose a demo [1/2/3/5 / q]: ").strip().lower()
        if choice == "q":
            print("  Bye!\n")
            sys.exit(0)
        if choice in DEMOS:
            _, _, fn = DEMOS[choice]
            fn()
            print()
            cont = input("  Run another demo? [y/n]: ").strip().lower()
            if cont != "y":
                print("  Bye!\n")
                sys.exit(0)
        else:
            print("  Invalid choice. Enter 1, 2, 3, 5, or q.")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="ROMA example app — demonstrates recursive multi-agent solving.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--demo",
        choices=["one_shot", "pipeline", "async_demo", "custom", "huggingface"],
        help="Run a specific demo directly.",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Custom task string (used with --demo custom).",
    )
    args = parser.parse_args()

    if args.demo is None:
        interactive_menu()
    elif args.demo == "one_shot":
        demo_one_shot()
    elif args.demo == "pipeline":
        demo_pipeline()
    elif args.demo == "async_demo":
        demo_async()
    elif args.demo == "custom":
        if not args.task:
            parser.error("--demo custom requires --task <your task>")
        demo_custom(args.task)
    elif args.demo == "huggingface":
        demo_huggingface()


if __name__ == "__main__":
    main()
