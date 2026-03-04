from __future__ import annotations

import glob
from typing import Dict

import safetensors
import torch
from tqdm import tqdm
from minisgl.distributed import get_tp_info
from minisgl.utils import div_ceil, download_hf_weight


def _shard_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    shard_state_dict: Dict[str, torch.Tensor] = {}
    tp_info = get_tp_info()
    r = tp_info.rank
    n = tp_info.size
    SPLIT_DIM_0_LIST = [
        ".q_proj",
        ".k_proj",
        ".v_proj",
        ".gate_proj",
        ".up_proj",
    ]
    SPLIT_DIM_1_LIST = [
        ".o_proj",
        ".down_proj",
    ]
    for key, value in state_dict.items():
        if any(key.count(sub) for sub in SPLIT_DIM_0_LIST):
            shard_state_dict[key] = value.chunk(n, dim=0)[r]
        elif any(key.count(sub) for sub in SPLIT_DIM_1_LIST):
            shard_state_dict[key] = value.chunk(n, dim=1)[r]
        elif key.count("lm_head") or key.count("embed_tokens"):
            num_embeddings = value.shape[0]
            num_embeddings_per_partition = div_ceil(num_embeddings, n)
            vocab_start_idx = r * num_embeddings_per_partition
            vocab_end_idx = min((r + 1) * num_embeddings_per_partition, num_embeddings)
            shard_state_dict[key] = value[vocab_start_idx:vocab_end_idx, :]
        else:
            shard_state_dict[key] = value
    return shard_state_dict


def _merge_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    filtered_state_dict: Dict[str, torch.Tensor] = {}
    for key in list(state_dict.keys()):
        if key.count(".q_proj"):
            k_key = key.replace(".q_proj", ".k_proj")
            v_key = key.replace(".q_proj", ".v_proj")
            q = state_dict[key]
            k = state_dict[k_key]
            v = state_dict[v_key]
            new_key = key.replace(".q_proj", ".qkv_proj")
            # Pre-allocate merged tensor, copy segments, free originals immediately
            q_len, k_len, v_len = q.shape[0], k.shape[0], v.shape[0]
            merged = torch.empty(q_len + k_len + v_len, q.shape[1], device=q.device, dtype=q.dtype)
            merged[:q_len] = q
            del q, state_dict[key]
            merged[q_len : q_len + k_len] = k
            del k, state_dict[k_key]
            merged[q_len + k_len :] = v
            del v, state_dict[v_key]
            filtered_state_dict[new_key] = merged
        elif key.count(".gate_proj"):
            up_key = key.replace(".gate_proj", ".up_proj")
            gate = state_dict[key]
            up = state_dict[up_key]
            new_key = key.replace(".gate_proj", ".gate_up_proj")
            # Pre-allocate merged tensor, copy segments, free originals immediately
            g_len = gate.shape[0]
            merged = torch.empty(g_len + up.shape[0], gate.shape[1], device=gate.device, dtype=gate.dtype)
            merged[:g_len] = gate
            del gate, state_dict[key]
            merged[g_len:] = up
            del up, state_dict[up_key]
            filtered_state_dict[new_key] = merged
        elif key.count(".k_proj") or key.count(".v_proj") or key.count("up_proj"):
            continue
        else:
            filtered_state_dict[key] = state_dict[key]
    return filtered_state_dict


def load_weight(
    model_path: str,
    device: torch.device,
    dtype: torch.dtype | None = None,
) -> Dict[str, torch.Tensor]:
    model_folder = download_hf_weight(model_path)
    files = glob.glob(f"{model_folder}/*.safetensors")
    state_dict: Dict[str, torch.Tensor] = {}

    tp_info = get_tp_info()
    disable_tqdm = (tp_info.rank != 0) if tp_info.size > 1 else False
    device_str = str(device)

    for file in tqdm(sorted(files), desc="Loading weights", disable=disable_tqdm):
        with safetensors.safe_open(file, framework="pt", device=device_str) as f:
            for name in f.keys():
                t = f.get_tensor(name)
                # Convert dtype during loading to avoid a second full copy later
                if dtype is not None and t.dtype != dtype:
                    t = t.to(dtype)
                state_dict[name] = t

    if tp_info.size > 1:
        state_dict = _shard_state_dict(state_dict)

    return _merge_state_dict(state_dict)