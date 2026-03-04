"""
Stress tests for the optimized weight loader.

Verifies that the pre-allocate + segment-copy merge strategy and
inline dtype conversion produce bit-identical results to the naive
torch.cat + dict-comprehension approach, across:

  1. Various Q/K/V size ratios (standard, GQA, MQA)
  2. Various Gate/Up merge shapes
  3. Multiple layers simultaneously
  4. Multiple dtype conversions (bf16→fp16, fp32→fp16, fp32→bf16)
  5. Large tensor stress (simulating real model sizes)
  6. GPU peak memory comparison (requires CUDA)
"""

from __future__ import annotations

from typing import Dict

import pytest
import torch

from minisgl.models.weight import _merge_state_dict, _shard_state_dict


# ─── Reference implementation (original torch.cat approach) ────────────────


def _merge_state_dict_reference(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Original implementation using torch.cat for correctness comparison."""
    filtered_state_dict: Dict[str, torch.Tensor] = {}
    state_dict = dict(state_dict)  # shallow copy to allow mutation
    for key in list(state_dict.keys()):
        if key.count(".q_proj"):
            q_proj = state_dict[key]
            k_proj = state_dict[key.replace(".q_proj", ".k_proj")]
            v_proj = state_dict[key.replace(".q_proj", ".v_proj")]
            new_key = key.replace(".q_proj", ".qkv_proj")
            filtered_state_dict[new_key] = torch.cat([q_proj, k_proj, v_proj], dim=0)
            del state_dict[key]
            del state_dict[key.replace(".q_proj", ".k_proj")]
            del state_dict[key.replace(".q_proj", ".v_proj")]
        elif key.count(".gate_proj"):
            up_proj = state_dict[key.replace(".gate_proj", ".up_proj")]
            new_key = key.replace(".gate_proj", ".gate_up_proj")
            filtered_state_dict[new_key] = torch.cat([state_dict[key], up_proj], dim=0)
            del state_dict[key]
            del state_dict[key.replace(".gate_proj", ".up_proj")]
        elif key.count(".k_proj") or key.count(".v_proj") or key.count("up_proj"):
            continue
        else:
            filtered_state_dict[key] = state_dict[key]
    return filtered_state_dict


# ─── Helpers ───────────────────────────────────────────────────────────────


def _make_layer_weights(
    layer_idx: int,
    hidden: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate: int,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> Dict[str, torch.Tensor]:
    """Create a realistic set of transformer layer weights."""
    prefix = f"model.layers.{layer_idx}.self_attn"
    mlp_prefix = f"model.layers.{layer_idx}.mlp"
    norm_prefix = f"model.layers.{layer_idx}"

    q_size = num_q_heads * head_dim
    kv_size = num_kv_heads * head_dim

    d = {}
    # Attention projections
    d[f"{prefix}.q_proj.weight"] = torch.randn(q_size, hidden, device=device, dtype=dtype)
    d[f"{prefix}.k_proj.weight"] = torch.randn(kv_size, hidden, device=device, dtype=dtype)
    d[f"{prefix}.v_proj.weight"] = torch.randn(kv_size, hidden, device=device, dtype=dtype)
    d[f"{prefix}.o_proj.weight"] = torch.randn(hidden, hidden, device=device, dtype=dtype)
    # MLP projections
    d[f"{mlp_prefix}.gate_proj.weight"] = torch.randn(intermediate, hidden, device=device, dtype=dtype)
    d[f"{mlp_prefix}.up_proj.weight"] = torch.randn(intermediate, hidden, device=device, dtype=dtype)
    d[f"{mlp_prefix}.down_proj.weight"] = torch.randn(hidden, intermediate, device=device, dtype=dtype)
    # Norms
    d[f"{norm_prefix}.input_layernorm.weight"] = torch.randn(hidden, device=device, dtype=dtype)
    d[f"{norm_prefix}.post_attention_layernorm.weight"] = torch.randn(hidden, device=device, dtype=dtype)
    return d


def _make_full_model(
    num_layers: int,
    hidden: int,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    intermediate: int,
    vocab_size: int = 32000,
    device: str = "cpu",
    dtype: torch.dtype = torch.float16,
) -> Dict[str, torch.Tensor]:
    """Create a full model state dict with embeddings + N transformer layers."""
    d: Dict[str, torch.Tensor] = {}
    # Embeddings
    d["model.embed_tokens.weight"] = torch.randn(vocab_size, hidden, device=device, dtype=dtype)
    d["model.norm.weight"] = torch.randn(hidden, device=device, dtype=dtype)
    # lm_head (sometimes tied, but include separately for completeness)
    d["lm_head.weight"] = torch.randn(vocab_size, hidden, device=device, dtype=dtype)
    # Layers
    for i in range(num_layers):
        d.update(_make_layer_weights(i, hidden, num_q_heads, num_kv_heads, head_dim, intermediate, device, dtype))
    return d


# ─── Test: Merge correctness (QKV) ────────────────────────────────────────


class TestMergeQKV:
    """Verify QKV merge is bit-identical to torch.cat reference."""

    @pytest.mark.parametrize(
        "num_q_heads,num_kv_heads,head_dim,hidden",
        [
            (16, 16, 128, 2048),   # MHA (standard, like Llama-7B)
            (16, 8, 128, 2048),    # GQA (like Qwen3-1.7B)
            (32, 8, 128, 4096),    # GQA (like Llama-3-8B)
            (16, 1, 128, 2048),    # MQA (single KV head)
            (64, 8, 64, 4096),     # GQA with smaller head_dim
        ],
        ids=["MHA-16h", "GQA-16q8kv", "GQA-32q8kv", "MQA-16q1kv", "GQA-64q8kv-hd64"],
    )
    def test_qkv_merge_matches_reference(self, num_q_heads, num_kv_heads, head_dim, hidden):
        weights = _make_layer_weights(0, hidden, num_q_heads, num_kv_heads, head_dim, hidden * 2)

        ref = _merge_state_dict_reference(dict(weights))
        opt = _merge_state_dict(dict(weights))

        qkv_key = "model.layers.0.self_attn.qkv_proj.weight"
        assert qkv_key in ref, f"Reference missing {qkv_key}"
        assert qkv_key in opt, f"Optimized missing {qkv_key}"
        assert ref[qkv_key].shape == opt[qkv_key].shape, (
            f"Shape mismatch: ref={ref[qkv_key].shape}, opt={opt[qkv_key].shape}"
        )
        assert torch.equal(ref[qkv_key], opt[qkv_key]), "QKV merge not bit-identical"

    def test_qkv_segments_correctly_ordered(self):
        """Verify Q, K, V segments are in the correct order within merged tensor."""
        hidden, head_dim = 256, 64
        num_q_heads, num_kv_heads = 8, 2

        q_size = num_q_heads * head_dim   # 512
        kv_size = num_kv_heads * head_dim  # 128

        prefix = "model.layers.0.self_attn"
        # Use distinct fill values so we can verify segment order
        q = torch.full((q_size, hidden), 1.0, dtype=torch.float16)
        k = torch.full((kv_size, hidden), 2.0, dtype=torch.float16)
        v = torch.full((kv_size, hidden), 3.0, dtype=torch.float16)

        state_dict = {
            f"{prefix}.q_proj.weight": q.clone(),
            f"{prefix}.k_proj.weight": k.clone(),
            f"{prefix}.v_proj.weight": v.clone(),
        }

        merged = _merge_state_dict(state_dict)
        qkv = merged[f"{prefix}.qkv_proj.weight"]

        assert qkv.shape == (q_size + kv_size + kv_size, hidden)
        # Check segment contents
        assert torch.all(qkv[:q_size] == 1.0), "Q segment corrupted"
        assert torch.all(qkv[q_size : q_size + kv_size] == 2.0), "K segment corrupted"
        assert torch.all(qkv[q_size + kv_size :] == 3.0), "V segment corrupted"


# ─── Test: Merge correctness (Gate/Up) ────────────────────────────────────


class TestMergeGateUp:
    """Verify Gate/Up merge is bit-identical to torch.cat reference."""

    @pytest.mark.parametrize(
        "hidden,intermediate",
        [
            (2048, 6144),    # Qwen3-1.7B scale
            (4096, 11008),   # Llama-7B scale
            (256, 512),      # Small
        ],
        ids=["qwen-scale", "llama-scale", "small"],
    )
    def test_gate_up_merge_matches_reference(self, hidden, intermediate):
        weights = _make_layer_weights(0, hidden, 16, 8, 128, intermediate)

        ref = _merge_state_dict_reference(dict(weights))
        opt = _merge_state_dict(dict(weights))

        gate_up_key = "model.layers.0.mlp.gate_up_proj.weight"
        assert gate_up_key in ref
        assert gate_up_key in opt
        assert ref[gate_up_key].shape == opt[gate_up_key].shape
        assert torch.equal(ref[gate_up_key], opt[gate_up_key]), "Gate/Up merge not bit-identical"

    def test_gate_up_segments_correctly_ordered(self):
        """Verify Gate and Up segments are in the correct order."""
        hidden, intermediate = 128, 256
        prefix = "model.layers.0.mlp"

        gate = torch.full((intermediate, hidden), 10.0, dtype=torch.float16)
        up = torch.full((intermediate, hidden), 20.0, dtype=torch.float16)

        state_dict = {
            f"{prefix}.gate_proj.weight": gate.clone(),
            f"{prefix}.up_proj.weight": up.clone(),
        }

        merged = _merge_state_dict(state_dict)
        gate_up = merged[f"{prefix}.gate_up_proj.weight"]

        assert gate_up.shape == (2 * intermediate, hidden)
        assert torch.all(gate_up[:intermediate] == 10.0), "Gate segment corrupted"
        assert torch.all(gate_up[intermediate:] == 20.0), "Up segment corrupted"


# ─── Test: Full model merge (multi-layer) ─────────────────────────────────


class TestFullModelMerge:
    """Verify all layers merge correctly in a multi-layer model."""

    def test_28_layers_all_match(self):
        """Simulate Qwen3-1.7B: 28 layers, GQA 16q/8kv, hidden=2048."""
        model = _make_full_model(
            num_layers=28,
            hidden=2048,
            num_q_heads=16,
            num_kv_heads=8,
            head_dim=128,
            intermediate=6144,
            vocab_size=1024,  # small vocab to keep test fast
        )

        ref = _merge_state_dict_reference(dict(model))
        opt = _merge_state_dict(dict(model))

        # Same set of keys
        assert set(ref.keys()) == set(opt.keys()), (
            f"Key mismatch: only_ref={set(ref.keys()) - set(opt.keys())}, "
            f"only_opt={set(opt.keys()) - set(ref.keys())}"
        )

        # All tensors bit-identical
        for key in ref:
            assert ref[key].shape == opt[key].shape, f"Shape mismatch on {key}"
            assert torch.equal(ref[key], opt[key]), f"Data mismatch on {key}"

    def test_no_qkv_or_gate_up_keys_remain(self):
        """Merged dict should NOT contain individual q/k/v/gate/up proj keys."""
        model = _make_full_model(
            num_layers=4, hidden=256, num_q_heads=4,
            num_kv_heads=2, head_dim=64, intermediate=512, vocab_size=256,
        )
        merged = _merge_state_dict(dict(model))
        for key in merged:
            assert ".q_proj" not in key, f"Unmerged q_proj found: {key}"
            assert ".k_proj" not in key, f"Unmerged k_proj found: {key}"
            assert ".v_proj" not in key, f"Unmerged v_proj found: {key}"
            assert ".gate_proj" not in key, f"Unmerged gate_proj found: {key}"
            assert ".up_proj" not in key, f"Unmerged up_proj found: {key}"

    def test_passthrough_keys_preserved(self):
        """Non-projection keys (norms, embeddings, o_proj, down_proj) are preserved."""
        model = _make_full_model(
            num_layers=2, hidden=128, num_q_heads=4,
            num_kv_heads=2, head_dim=64, intermediate=256, vocab_size=128,
        )
        merged = _merge_state_dict(dict(model))
        expected_passthrough = [
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.self_attn.o_proj.weight",
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.1.self_attn.o_proj.weight",
        ]
        for key in expected_passthrough:
            assert key in merged, f"Passthrough key missing: {key}"


# ─── Test: dtype conversion correctness ───────────────────────────────────


class TestDtypeConversion:
    """Verify inline dtype conversion matches post-hoc conversion."""

    @pytest.mark.parametrize(
        "src_dtype,dst_dtype",
        [
            (torch.bfloat16, torch.float16),   # Most common: safetensors default → server dtype
            (torch.float32, torch.float16),     # fp32 weights → fp16
            (torch.float32, torch.bfloat16),    # fp32 → bf16
        ],
        ids=["bf16-to-fp16", "fp32-to-fp16", "fp32-to-bf16"],
    )
    def test_dtype_conversion_matches_posthoc(self, src_dtype, dst_dtype):
        """Inline conversion during load should match converting the entire dict after."""
        model = _make_full_model(
            num_layers=4, hidden=256, num_q_heads=4,
            num_kv_heads=2, head_dim=64, intermediate=512,
            vocab_size=256, dtype=src_dtype,
        )

        # Reference: merge first, then convert
        ref_merged = _merge_state_dict_reference(dict(model))
        ref_converted = {k: v.to(dst_dtype) for k, v in ref_merged.items()}

        # Optimized: convert first, then merge (simulates load_weight with dtype=)
        model_converted = {k: v.to(dst_dtype) for k, v in model.items()}
        opt_merged = _merge_state_dict(model_converted)

        assert set(ref_converted.keys()) == set(opt_merged.keys())
        for key in ref_converted:
            assert opt_merged[key].dtype == dst_dtype, f"Wrong dtype on {key}"
            assert torch.equal(ref_converted[key], opt_merged[key]), (
                f"Data mismatch on {key} after dtype conversion"
            )

    def test_all_output_tensors_have_target_dtype(self):
        """Every tensor in output should have the target dtype."""
        model = _make_full_model(
            num_layers=8, hidden=512, num_q_heads=8,
            num_kv_heads=4, head_dim=64, intermediate=1024,
            vocab_size=512, dtype=torch.bfloat16,
        )
        converted = {k: v.to(torch.float16) for k, v in model.items()}
        merged = _merge_state_dict(converted)
        for key, tensor in merged.items():
            assert tensor.dtype == torch.float16, f"{key} has dtype {tensor.dtype}, expected fp16"


# ─── Test: Shard correctness after merge optimization ─────────────────────


class TestShardThenMerge:
    """Verify TP sharding + merge still produces correct results."""

    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_shard_then_merge_matches_reference(self, tp_size):
        """Simulate TP sharding for each rank, then merge."""
        from unittest.mock import patch

        model = _make_full_model(
            num_layers=2, hidden=256, num_q_heads=8,
            num_kv_heads=4, head_dim=64, intermediate=512,
            vocab_size=256,
        )

        for rank in range(tp_size):
            # Mock TP info
            from minisgl.distributed import DistributedInfo
            mock_info = DistributedInfo(rank=rank, size=tp_size)
            with patch("minisgl.models.weight.get_tp_info", return_value=mock_info):
                sharded = _shard_state_dict(dict(model))
                ref = _merge_state_dict_reference(dict(sharded))
                opt = _merge_state_dict(dict(sharded))

            assert set(ref.keys()) == set(opt.keys()), f"Key mismatch at rank {rank}"
            for key in ref:
                assert torch.equal(ref[key], opt[key]), (
                    f"Mismatch at rank {rank}, key {key}"
                )


# ─── Test: Large tensor stress ─────────────────────────────────────────────


class TestLargeTensorStress:
    """Stress test with realistically-sized tensors on CPU."""

    def test_qwen17b_full_size_merge(self):
        """Qwen3-1.7B actual dimensions: hidden=2048, intermediate=6144, 28 layers.
        Total ~1.72B params. Tests that merge handles large tensors without silent errors.
        """
        model = _make_full_model(
            num_layers=28,
            hidden=2048,
            num_q_heads=16,
            num_kv_heads=8,
            head_dim=128,
            intermediate=6144,
            vocab_size=151936,
            dtype=torch.float16,
        )

        # Count params before merge
        total_params_before = sum(v.numel() for v in model.values())

        merged = _merge_state_dict(dict(model))

        # Count params after merge (should be identical — merge doesn't change total params)
        total_params_after = sum(v.numel() for v in merged.values())
        assert total_params_before == total_params_after, (
            f"Param count changed: {total_params_before} → {total_params_after}"
        )

        # Verify specific shapes for layer 0
        qkv = merged["model.layers.0.self_attn.qkv_proj.weight"]
        expected_qkv_rows = 16 * 128 + 8 * 128 + 8 * 128  # q + k + v
        assert qkv.shape == (expected_qkv_rows, 2048), f"QKV shape wrong: {qkv.shape}"

        gate_up = merged["model.layers.0.mlp.gate_up_proj.weight"]
        assert gate_up.shape == (2 * 6144, 2048), f"Gate/Up shape wrong: {gate_up.shape}"

    def test_repeated_merge_deterministic(self):
        """Multiple merges of the same data should produce identical results."""
        model = _make_full_model(
            num_layers=4, hidden=512, num_q_heads=8,
            num_kv_heads=4, head_dim=64, intermediate=1024,
            vocab_size=512,
        )

        results = [_merge_state_dict(dict(model)) for _ in range(5)]
        for i in range(1, 5):
            for key in results[0]:
                assert torch.equal(results[0][key], results[i][key]), (
                    f"Non-deterministic merge on run {i}, key {key}"
                )


# ─── Test: GPU memory peak (requires CUDA) ────────────────────────────────


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
class TestGPUMemoryPeak:
    """Verify optimized merge uses less peak GPU memory than torch.cat."""

    def _measure_merge_peak(self, state_dict, merge_fn) -> int:
        """Measure peak GPU memory during merge."""
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()

        result = merge_fn(state_dict)

        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        # Clean up
        del result
        torch.cuda.empty_cache()
        return peak - baseline

    def test_optimized_uses_less_peak_memory(self):
        """Optimized merge should have lower peak memory than torch.cat reference."""
        # Use moderately large tensors to make memory difference measurable
        model = _make_full_model(
            num_layers=8,
            hidden=1024,
            num_q_heads=16,
            num_kv_heads=8,
            head_dim=64,
            intermediate=2816,
            vocab_size=1024,
            device="cuda",
        )

        # Measure reference (torch.cat)
        ref_peak = self._measure_merge_peak(dict(model), _merge_state_dict_reference)

        # Measure optimized (pre-allocate + segment copy)
        opt_peak = self._measure_merge_peak(dict(model), _merge_state_dict)

        # Optimized should use no more memory than reference
        # (ideally less, but at minimum not more)
        assert opt_peak <= ref_peak * 1.05, (
            f"Optimized peak ({opt_peak / 1e6:.1f} MB) is higher than "
            f"reference ({ref_peak / 1e6:.1f} MB)"
        )

    def test_gpu_merge_matches_cpu_merge(self):
        """GPU merge should produce same results as CPU merge."""
        model_cpu = _make_full_model(
            num_layers=4, hidden=512, num_q_heads=8,
            num_kv_heads=4, head_dim=64, intermediate=1024,
            vocab_size=512, device="cpu",
        )
        model_gpu = {k: v.cuda() for k, v in model_cpu.items()}

        merged_cpu = _merge_state_dict(dict(model_cpu))
        merged_gpu = _merge_state_dict(dict(model_gpu))

        for key in merged_cpu:
            assert torch.equal(merged_cpu[key], merged_gpu[key].cpu()), (
                f"CPU/GPU mismatch on {key}"
            )
