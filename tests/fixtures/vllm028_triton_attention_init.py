# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Frozen v0.28.0 constructor for guard-regression tests; never imported as vLLM.
# Source: https://github.com/vllm-project/vllm/blob/v0.28.0/vllm/v1/attention/backends/triton_attn.py
# Whole upstream module SHA256: c4b58201d73d1af68719976051f905e4d628b28cc9b6fed91cffe2058e23bcfb

def __init__(
    self,
    num_heads: int,
    head_size: int,
    scale: float,
    num_kv_heads: int,
    alibi_slopes: list[float] | None,
    sliding_window: int | None,
    kv_cache_dtype: str,
    logits_soft_cap: float | None = None,
    attn_type: AttentionType = AttentionType.DECODER,
    kv_sharing_target_layer_name: int | None = None,
    sinks: torch.Tensor | None = None,
    use_alibi_sqrt: bool = False,
    chunk_lookback: int = -1,
) -> None:
    self.num_heads = num_heads
    self.head_size = head_size
    self.scale = float(scale)
    self.num_kv_heads = num_kv_heads
    if alibi_slopes is not None:
        alibi_slopes = torch.tensor(alibi_slopes, dtype=torch.float32)
    self.alibi_slopes = alibi_slopes
    if sliding_window is None:
        self.sliding_window = (-1, -1)
    elif attn_type in (AttentionType.ENCODER, AttentionType.ENCODER_ONLY):
        self.sliding_window = (sliding_window - 1, sliding_window - 1)
    else:
        self.sliding_window = (sliding_window - 1, 0)
    self.kv_cache_dtype = kv_cache_dtype
    if current_platform.is_cuda():
        cap = current_platform.get_device_capability()
        cap_str = cap.as_version_str() if cap is not None else "unknown"
        dev = current_platform.get_device_name()
        if self.kv_cache_dtype.startswith("fp8") and not (
            current_platform.has_device_capability(89)
        ):
            suggested = (
                "float16" if (cap is None or cap.to_int() < 80) else "bfloat16"
            )
            raise ValueError(
                f"FP8 KV cache is not supported by the Triton attention backend "
                f"on {dev} (compute capability {cap_str}); native FP8 (fp8e4nv) "
                f"requires SM89+. Re-run with --kv-cache-dtype {suggested}."
            )
        if self.kv_cache_dtype == "bfloat16" and not (
            current_platform.has_device_capability(80)
        ):
            raise ValueError(
                f"bfloat16 KV cache is not supported on {dev} (compute capability "
                f"{cap_str}); bfloat16 requires SM80+. Re-run with "
                f"--kv-cache-dtype float16."
            )
    if logits_soft_cap is None:
        # In flash-attn, setting logits_soft_cap as 0 means no soft cap.
        logits_soft_cap = 0
    self.logits_soft_cap = logits_soft_cap
    self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

    self.num_queries_per_kv = self.num_heads // self.num_kv_heads

    self.attn_type = attn_type
    self.fp8_dtype = current_platform.fp8_dtype()

    self.sinks = sinks
    if sinks is not None:
        assert sinks.shape[0] == num_heads, (
            "Sinks must have the same number of heads as the number of "
            f"heads in the layer. Sinks shape: {sinks.shape}, "
            f"num_heads: {num_heads}."
        )
    self.use_alibi_sqrt = use_alibi_sqrt
    self.chunk_lookback = chunk_lookback
    self.supports_quant_query_input = current_platform.is_cuda()

    self._kv_quant_mode = get_kv_quant_mode(kv_cache_dtype)
    self._is_per_token_head_quant = self._kv_quant_mode.is_per_token_head

    # Enable tensor descriptors for Q/K/V load/store on platforms that
    # benefit from HW 2D block reads (Intel XPU).  The dead branch
    # is eliminated at Triton compile time, so other platforms see
    # zero cost when TD is off.
    #
    # ``VLLM_TRITON_USE_TD`` is tri-state:
    #   - unset (None): auto-select (TD on for XPU, off elsewhere),
    #   - ``1``: force TD on regardless of platform,
    #   - ``0``: force TD off regardless of platform (useful for A/B).
    td_override = envs.VLLM_TRITON_USE_TD
    if td_override is None:
        self.use_td = current_platform.is_xpu()
    else:
        self.use_td = td_override
