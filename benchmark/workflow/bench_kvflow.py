"""
KVFlow Benchmark: Multi-Agent Workflow Benchmark for KV Cache Management.

Constructs N agents, each with a fixed prefix (simulating system prompt) + dynamic suffix.
Agents execute in round-robin: Agent1 → Agent2 → ... → AgentN → Agent1 → ...
Measures TTFT, cache hit rate, and end-to-end latency per workflow round.

Supports 4 test configurations via --config:
  baseline   - SGLang baseline: RadixTree + LRU, GPU-only
  hicache    - SGLang + HiCache: RadixTree + LRU + CPU reactive backup
  kvflow-gpu - KVFlow GPU-only: RadixTree + workflow-aware eviction, no CPU
  kvflow     - KVFlow full: RadixTree + workflow-aware + CPU + prefetch

Usage:
    # Run baseline, save JSON for later comparison
    python -m benchmark.workflow.bench_kvflow --config baseline --port 1919

    # Run KVFlow with speedup comparison against baseline
    python -m benchmark.workflow.bench_kvflow --config kvflow --port 1919 \
        --baseline-json kvflow_bench_baseline_10agents_2048pfx_1conc.json

    # Custom: more rounds, extra warmup
    python -m benchmark.workflow.bench_kvflow --config kvflow --port 1919 \
        --warmup-rounds 2 --num-rounds 15 --prefix-len 4096
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List

import aiohttp

try:
    from minisgl.utils import init_logger
    logger = init_logger(__name__)
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger(__name__)


@dataclass
class AgentConfig:
    agent_id: str
    prefix_text: str  # fixed system prompt text (tokenizer-calibrated)
    prefix_actual_tokens: int  # actual token count of prefix_text
    suffix_len: int  # target dynamic suffix length per call (in tokens)


@dataclass
class StepResult:
    agent_id: str
    round_idx: int
    step_idx: int
    ttft_ms: float
    e2e_ms: float
    output_tokens: int


@dataclass
class WorkflowResult:
    workflow_id: int
    round_results: List[List[StepResult]] = field(default_factory=list)


def generate_calibrated_text(tokenizer, target_tokens: int) -> tuple[str, int]:
    """Generate text that tokenizes to approximately target_tokens.

    Samples random token IDs from the vocabulary, decodes to text.
    Returns (text, actual_token_count).
    """
    vocab_size = tokenizer.vocab_size
    special_ids = set(tokenizer.all_special_ids)

    # Sample random valid token IDs (overshoot slightly, then trim)
    token_ids = []
    for _ in range(target_tokens + 20):
        tid = random.randint(0, vocab_size - 1)
        if tid not in special_ids:
            token_ids.append(tid)
        if len(token_ids) >= target_tokens + 20:
            break

    # Decode to text, re-encode to measure actual count, trim if needed
    text = tokenizer.decode(token_ids[: target_tokens], skip_special_tokens=True)
    actual = len(tokenizer.encode(text, add_special_tokens=False))

    # If too long, trim text by decoding fewer tokens
    while actual > target_tokens and len(token_ids) > 10:
        token_ids = token_ids[: len(token_ids) - 5]
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        actual = len(tokenizer.encode(text, add_special_tokens=False))

    return text, actual


async def send_request(
    session: aiohttp.ClientSession,
    url: str,
    prompt: str,
    max_tokens: int,
    client_id: str | None = None,
    agent_id: str | None = None,
    steps_to_execution: int | None = None,
) -> tuple[float, float, int]:
    """Send a streaming request, return (ttft_ms, e2e_ms, num_output_tokens)."""
    payload: Dict[str, Any] = {
        "model": "",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "ignore_eos": True,
        "top_k": 1,
    }
    if client_id is not None:
        payload["client_id"] = client_id
    if agent_id is not None:
        payload["agent_id"] = agent_id
    if steps_to_execution is not None:
        payload["steps_to_execution"] = steps_to_execution

    start = time.perf_counter()
    ttft = None
    num_tokens = 0

    async with session.post(f"{url}/v1/chat/completions", json=payload) as resp:
        async for line in resp.content:
            line = line.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            num_tokens += 1
            if ttft is None:
                ttft = (time.perf_counter() - start) * 1000

    e2e = (time.perf_counter() - start) * 1000
    return (ttft or e2e, e2e, num_tokens)


async def run_one_workflow(
    session: aiohttp.ClientSession,
    url: str,
    agents: List[AgentConfig],
    num_rounds: int,
    output_len: int,
    workflow_id: int,
    use_workflow_metadata: bool = True,
    tokenizer=None,
) -> WorkflowResult:
    """Run a single workflow: round-robin through agents for num_rounds."""
    result = WorkflowResult(workflow_id=workflow_id)
    client_id = f"workflow-{workflow_id}"
    num_agents = len(agents)

    for round_idx in range(num_rounds):
        round_results: List[StepResult] = []
        for step_idx, agent in enumerate(agents):
            # Dynamic suffix changes each round (tokenizer-calibrated)
            suffix_text, _ = generate_calibrated_text(tokenizer, agent.suffix_len)
            prompt = agent.prefix_text + " " + suffix_text

            # steps_to_execution = how many steps until THIS agent is
            # called again (cycle length). For round-robin with N agents,
            # every agent has the same re-use interval = N.
            # The server uses MRU tiebreaker to correctly order eviction
            # within the same priority level.
            steps_to_next = num_agents

            wf_client_id = client_id if use_workflow_metadata else None
            wf_agent_id = agent.agent_id if use_workflow_metadata else None
            wf_steps = steps_to_next if use_workflow_metadata else None

            ttft_ms, e2e_ms, n_tokens = await send_request(
                session=session,
                url=url,
                prompt=prompt,
                max_tokens=output_len,
                client_id=wf_client_id,
                agent_id=wf_agent_id,
                steps_to_execution=wf_steps,
            )

            round_results.append(
                StepResult(
                    agent_id=agent.agent_id,
                    round_idx=round_idx,
                    step_idx=step_idx,
                    ttft_ms=ttft_ms,
                    e2e_ms=e2e_ms,
                    output_tokens=n_tokens,
                )
            )

        result.round_results.append(round_results)

    return result


async def fetch_stats(session: aiohttp.ClientSession, url: str) -> dict:
    """Fetch cache stats from the server."""
    try:
        async with session.get(f"{url}/stats") as resp:
            return await resp.json()
    except Exception:
        return {}


def print_results(
    all_results: List[WorkflowResult],
    stats_before: dict,
    stats_after: dict,
    args: argparse.Namespace,
) -> None:
    """Print formatted benchmark results."""
    warmup = args.warmup_rounds
    total_rounds = warmup + args.num_rounds

    logger.info("=" * 70)
    config_name = args.config or ("lru-baseline" if args.no_workflow_metadata else "kvflow-custom")
    logger.info(f"KVFlow Benchmark Results [{config_name}]")
    logger.info("=" * 70)
    logger.info(
        f"Config: {args.num_agents} agents, prefix_len={args.prefix_len}, "
        f"suffix_len={args.suffix_len}, output_len={args.output_len}, "
        f"num_rounds={args.num_rounds}, warmup_rounds={warmup}, "
        f"num_concurrent={args.num_concurrent}"
    )
    logger.info("-" * 70)

    # Per-round breakdown (all rounds including warmup)
    for round_idx in range(total_rounds):
        round_ttfts = []
        for wf in all_results:
            if round_idx < len(wf.round_results):
                for s in wf.round_results[round_idx]:
                    round_ttfts.append(s.ttft_ms)
        if round_ttfts:
            avg_ttft = sum(round_ttfts) / len(round_ttfts)
            tag = " [warmup]" if round_idx < warmup else ""
            logger.info(f"  Round {round_idx}: avg TTFT = {avg_ttft:.2f} ms{tag}")

    logger.info("-" * 70)

    # Aggregate stats (excluding warmup rounds)
    measured_ttfts: List[float] = []
    measured_round_e2es: List[float] = []

    for wf in all_results:
        for round_idx, round_steps in enumerate(wf.round_results):
            if round_idx < warmup:
                continue
            measured_ttfts.extend(s.ttft_ms for s in round_steps)
            measured_round_e2es.append(sum(s.e2e_ms for s in round_steps))

    avg_ttft = 0.0
    avg_round_e2e = 0.0

    if measured_ttfts:
        measured_ttfts.sort()
        avg_ttft = sum(measured_ttfts) / len(measured_ttfts)
        p50_ttft = measured_ttfts[len(measured_ttfts) // 2]
        p90_ttft = measured_ttfts[int(len(measured_ttfts) * 0.9)]
        logger.info(
            f"TTFT (measured, excl. {warmup} warmup): "
            f"avg={avg_ttft:.2f}ms, p50={p50_ttft:.2f}ms, p90={p90_ttft:.2f}ms"
        )

    if measured_round_e2es:
        measured_round_e2es.sort()
        avg_round_e2e = sum(measured_round_e2es) / len(measured_round_e2es)
        logger.info(f"Round E2E (measured): avg={avg_round_e2e:.2f}ms")

    # Speedup vs baseline
    baseline_data = None
    if args.baseline_json:
        try:
            with open(args.baseline_json, "r") as f:
                baseline_data = json.load(f)
            bl_ttft = baseline_data["aggregate"]["ttft_avg_ms"]
            bl_e2e = baseline_data["aggregate"]["round_e2e_avg_ms"]
            logger.info("-" * 70)
            logger.info("Speedup vs baseline:")
            if avg_ttft > 0:
                ttft_speedup = bl_ttft / avg_ttft
                logger.info(f"  TTFT: {ttft_speedup:.2f}x (baseline={bl_ttft:.1f}ms, current={avg_ttft:.1f}ms)")
            if avg_round_e2e > 0:
                e2e_speedup = bl_e2e / avg_round_e2e
                logger.info(f"  Round E2E: {e2e_speedup:.2f}x (baseline={bl_e2e:.1f}ms, current={avg_round_e2e:.1f}ms)")
        except (FileNotFoundError, KeyError, json.JSONDecodeError) as e:
            logger.warning(f"Could not load baseline JSON: {e}")

    # Cache stats
    if stats_after:
        logger.info("-" * 70)
        logger.info("Cache Stats (from server):")
        for k, v in stats_after.items():
            if isinstance(v, float):
                logger.info(f"  {k}: {v:.4f}")
            else:
                logger.info(f"  {k}: {v}")

    logger.info("=" * 70)

    # Build JSON output (all rounds preserved, with aggregate of measured only)
    aggregate: Dict[str, Any] = {}
    if measured_ttfts:
        aggregate["ttft_avg_ms"] = avg_ttft
        aggregate["ttft_p50_ms"] = measured_ttfts[len(measured_ttfts) // 2]
        aggregate["ttft_p90_ms"] = measured_ttfts[int(len(measured_ttfts) * 0.9)]
    if measured_round_e2es:
        aggregate["round_e2e_avg_ms"] = avg_round_e2e

    output: Dict[str, Any] = {
        "config": vars(args),
        "warmup_rounds": warmup,
        "aggregate": aggregate,
        "stats_before": stats_before,
        "stats_after": stats_after,
        "results": [
            {
                "workflow_id": wf.workflow_id,
                "rounds": [
                    [
                        {
                            "agent_id": s.agent_id,
                            "round_idx": s.round_idx,
                            "step_idx": s.step_idx,
                            "ttft_ms": s.ttft_ms,
                            "e2e_ms": s.e2e_ms,
                            "output_tokens": s.output_tokens,
                        }
                        for s in round_steps
                    ]
                    for round_steps in wf.round_results
                ],
            }
            for wf in all_results
        ],
    }

    # Add speedup to JSON if baseline was provided
    if baseline_data and avg_ttft > 0 and avg_round_e2e > 0:
        bl_ttft = baseline_data["aggregate"]["ttft_avg_ms"]
        bl_e2e = baseline_data["aggregate"]["round_e2e_avg_ms"]
        output["speedup"] = {
            "baseline_file": args.baseline_json,
            "ttft": bl_ttft / avg_ttft,
            "round_e2e": bl_e2e / avg_round_e2e,
        }

    config_tag = args.config or ("lru" if args.no_workflow_metadata else "kvflow")
    output_file = f"kvflow_bench_{config_tag}_{args.num_agents}agents_{args.prefix_len}pfx_{args.suffix_len}sfx_{args.output_len}out_{args.num_concurrent}conc.json"
    with open(output_file, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Raw results written to {output_file}")


CONFIGS = {
    "baseline": {
        "label": "SGLang baseline (RadixTree + LRU, GPU-only)",
        "use_workflow_metadata": False,
        "server_note": "Server: ./scripts/run_server.sh --config baseline",
    },
    "hicache": {
        "label": "SGLang + HiCache (RadixTree + LRU + CPU reactive)",
        "use_workflow_metadata": False,
        "server_note": "Server: ./scripts/run_server.sh --config hicache",
    },
    "kvflow-gpu": {
        "label": "KVFlow GPU-only (workflow-aware eviction, no CPU)",
        "use_workflow_metadata": True,
        "server_note": "Server: ./scripts/run_server.sh --config kvflow-gpu",
    },
    "kvflow": {
        "label": "KVFlow full (workflow-aware + CPU + prefetch)",
        "use_workflow_metadata": True,
        "server_note": "Server: ./scripts/run_server.sh --config kvflow",
    },
}


async def main():
    parser = argparse.ArgumentParser(description="KVFlow Multi-Agent Workflow Benchmark")
    parser.add_argument("--config", type=str, default=None, choices=list(CONFIGS.keys()),
                        help="Test configuration preset (baseline, hicache, kvflow-gpu, kvflow)")
    parser.add_argument("--num-agents", type=int, default=10, help="Number of agents in the workflow")
    parser.add_argument("--prefix-len", type=int, default=2048, help="Length of each agent's fixed prefix (tokens)")
    parser.add_argument("--suffix-len", type=int, default=64, help="Length of dynamic suffix per step (tokens)")
    parser.add_argument("--output-len", type=int, default=64, help="Output length per step (tokens)")
    parser.add_argument("--num-rounds", type=int, default=10, help="Number of measured rounds through all agents")
    parser.add_argument("--warmup-rounds", type=int, default=1, help="Number of warmup rounds (excluded from aggregated stats)")
    parser.add_argument("--num-concurrent", type=int, default=1, help="Number of concurrent workflows")
    parser.add_argument("--baseline-json", type=str, default=None, help="Path to baseline JSON for speedup comparison")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Server host")
    parser.add_argument("--port", type=int, default=1919, help="Server port")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B", help="Model name (for tokenizer calibration)")
    parser.add_argument("--no-workflow-metadata", action="store_true", help="Disable workflow metadata (use --config instead)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    # Resolve config
    if args.config:
        cfg = CONFIGS[args.config]
        use_metadata = cfg["use_workflow_metadata"]
        config_label = cfg["label"]
        logger.info(f"Config: {args.config} — {config_label}")
        logger.info(f"  {cfg['server_note']}")
    else:
        use_metadata = not args.no_workflow_metadata
        config_label = "custom"

    random.seed(args.seed)
    url = f"http://{args.host}:{args.port}"

    # Load tokenizer for calibrated text generation
    from transformers import AutoTokenizer
    logger.info(f"Loading tokenizer for {args.model}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Create agents with tokenizer-calibrated prefixes
    agents: List[AgentConfig] = []
    for i in range(args.num_agents):
        prefix_text, actual_tokens = generate_calibrated_text(tokenizer, args.prefix_len)
        agents.append(
            AgentConfig(
                agent_id=f"agent-{i}",
                prefix_text=prefix_text,
                prefix_actual_tokens=actual_tokens,
                suffix_len=args.suffix_len,
            )
        )

    actual_counts = [a.prefix_actual_tokens for a in agents]
    logger.info(
        f"Created {args.num_agents} agents: target prefix_len={args.prefix_len}, "
        f"actual tokens min={min(actual_counts)} max={max(actual_counts)} avg={sum(actual_counts)/len(actual_counts):.0f}"
    )
    logger.info(f"Workflow metadata: {'enabled' if use_metadata else 'disabled (LRU baseline)'}")
    logger.info(f"Target server: {url}")

    # Long timeout: prefill of 2048 tokens + generation can take minutes on small GPUs
    timeout = aiohttp.ClientTimeout(total=600, sock_read=300)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        # Test connection
        try:
            async with session.get(f"{url}/v1") as resp:
                if resp.status != 200:
                    logger.error(f"Server not available at {url}")
                    return
        except Exception as e:
            logger.error(f"Cannot connect to server at {url}: {e}")
            return

        logger.info("Server connection successful")

        # Get initial stats
        stats_before = await fetch_stats(session, url)

        # Run concurrent workflows
        total_rounds = args.warmup_rounds + args.num_rounds
        logger.info(
            f"Running {args.num_concurrent} concurrent workflows, "
            f"{total_rounds} rounds each ({args.warmup_rounds} warmup + {args.num_rounds} measured)..."
        )
        tasks = [
            run_one_workflow(
                session=session,
                url=url,
                agents=agents,
                num_rounds=total_rounds,
                output_len=args.output_len,
                workflow_id=wf_id,
                use_workflow_metadata=use_metadata,
                tokenizer=tokenizer,
            )
            for wf_id in range(args.num_concurrent)
        ]
        all_results = await asyncio.gather(*tasks)

        # Wait a bit for stats to propagate
        await asyncio.sleep(1)
        stats_after = await fetch_stats(session, url)

        print_results(list(all_results), stats_before, stats_after, args)


if __name__ == "__main__":
    asyncio.run(main())
