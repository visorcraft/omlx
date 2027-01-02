# SPDX-License-Identifier: Apache-2.0
"""Integration and fail-closed security tests for MongrelKV in oMLX."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from fastapi.testclient import TestClient
from mlx_lm.models import gemma4_text, nemotron_h
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

try:
    from mlx_lm.models.rope_utils import ProportionalRoPE
except ImportError:
    from mlx_lm.layers.rope import ProportionalRoPE
from mongrelkv import (
    BASE_FINGERPRINT_FILENAME,
    BASE_FINGERPRINT_SCHEMA_V2,
    CHSP_MAGIC,
    HYBRID_ENVELOPE_BYTES,
    MHSP_INDEXER_RING_ENTRIES,
    MHSP_MAGIC,
    MHSP_PRESENCE_CONV,
    MHSP_PRESENCE_GDN,
    MHSP_PRESENCE_INDEXER,
    MHSP_PRESENCE_KV,
    CascadeAttnLayer,
    CascadeHeader,
    CascadeKvType,
    CascadeMambaLayer,
    CascadeStatePage,
    HybridEnvelope,
    HybridRecurrentQuant,
    KvQuantKind,
    MongrelKVCompatibilityError,
    Qwen4GdnState,
    Qwen4Header,
    Qwen4IndexerState,
    Qwen4KvType,
    Qwen4LayerRow,
    Qwen4LayerState,
    Qwen4StatePage,
    compute_crc32,
    compute_sha256_hex,
    compute_system_prompt_sha256,
    encode_chsp,
    encode_hybrid_kv_tensor,
    encode_mhsp,
    encode_mkkv_v1,
    encode_mkkv_v2,
    load_mongrelkv_page,
    parse_chsp,
    parse_mhsp,
    parse_mkkv,
    rebase_partial_rope_keys,
    run_conformance_suite,
    sign_manifest_hmac,
)

import omlx.cli as omlx_cli
import omlx.mongrelkv as omlx_mk
import omlx.server as omlx_server
from omlx.cli import _has_cli_overrides
from omlx.engine.base import GenerationOutput
from omlx.engine_pool import EngineEntry, EnginePool
from omlx.exceptions import InvalidRequestError
from omlx.mongrelkv import (
    MongrelKVRequestOptions,
    escape_untrusted_cache_salt,
    extract_anthropic_system_prompt,
    hydrate_omlx_prompt_cache,
    messages_contain_multimodal_media,
    normalize_mongrel_kv_request,
    prepare_mongrelkv_injection,
    reject_unsupported_mongrel_kv_fields,
    validate_mongrelkv_model_compatibility,
)
from omlx.request import Request, SamplingParams
from omlx.scheduler import Scheduler, SchedulerConfig
from omlx.settings import GlobalSettings


def _fp(seed: int) -> bytes:
    return bytes([seed & 0xFF]) * 32


def _tok_sha(tok_hist: np.ndarray) -> bytes:
    return hashlib.sha256(np.asarray(tok_hist, dtype="<i4").tobytes()).digest()


def _make_canonical_manifest(
    raw_bytes: bytes,
    page_bytes: bytes,
    *,
    payload_reference: str,
    system_prompt_sha256: str | None = None,
    vo_basis_sha256: str | None = None,
    is_oscar_rv_folded: bool | None = None,
    captured_token_origin: int | None = None,
    hmac_key: bytes | None = None,
) -> dict:
    from mongrelkv import compute_combined_page_checksum

    manifest: dict = {
        "memory_id": 1,
        "revision_id": 1,
        "parent_id": None,
        "lineage_id": 1,
        "principal_scope": [1, 1],
        "policy_generation": 1,
        "transaction_generation": 1,
        "valid_from_ts": 0,
        "valid_to_ts": 0,
        "content_hash": compute_sha256_hex(raw_bytes),
        "source_byte_ranges": [[0, len(raw_bytes)]],
        "tokenizer_fingerprint": "0" * 64,
        "token_ids": [1, 2, 3],
        "byte_token_map": [[0, 0]],
        "embedder_fingerprint": "0" * 64,
        "representation_kind": "mongrel_kv",
        "model_fingerprint": "0" * 64,
        "adapter_fingerprint": None,
        "layer_set": [5, 11, 17, 23],
        "shape": [4, 3, 2],
        "dtype": "mixed_v2",
        "quantization": "mixed_v2",
        "position_contract": "engine_post_rope",
        "payload_reference": payload_reference,
        "checksum": compute_combined_page_checksum(raw_bytes, page_bytes),
        "enable_thinking": False,
    }
    if system_prompt_sha256 is not None:
        manifest["system_prompt_sha256"] = system_prompt_sha256
    if captured_token_origin is not None:
        manifest["captured_token_origin"] = captured_token_origin
    if vo_basis_sha256 is not None or is_oscar_rv_folded is not None:
        bf: dict = {"schema": BASE_FINGERPRINT_SCHEMA_V2}
        if vo_basis_sha256 is not None:
            bf["vo_basis_sha256"] = vo_basis_sha256
        if is_oscar_rv_folded is not None:
            bf["is_oscar_rv_folded"] = is_oscar_rv_folded
        manifest["base_fingerprint"] = bf
    if hmac_key is not None:
        manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
    return manifest


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-12))


_CACHED_BOLT_MODEL: gemma4_text.Model | None = None
_CACHED_CASCADE_MODEL: nemotron_h.Model | None = None


def _make_bolt_gemma4_model() -> gemma4_text.Model:
    global _CACHED_BOLT_MODEL
    if _CACHED_BOLT_MODEL is not None:
        return _CACHED_BOLT_MODEL
    mx.random.seed(61)
    layer_types = [
        "full_attention" if i in (5, 11, 17, 23) else "sliding_attention"
        for i in range(24)
    ]
    args = gemma4_text.ModelArgs(
        model_type="gemma4_text",
        hidden_size=64,
        num_hidden_layers=24,
        intermediate_size=64,
        num_attention_heads=2,
        head_dim=32,
        global_head_dim=64,
        num_key_value_heads=2,
        num_global_key_value_heads=2,
        sliding_window=16,
        vocab_size=64,
        layer_types=layer_types,
        num_kv_shared_layers=0,
        attention_k_eq_v=False,
        rope_parameters={
            "sliding_attention": {"rope_theta": 10000.0, "type": "default"},
            "full_attention": {
                "rope_theta": 1_000_000.0,
                "partial_rotary_factor": 0.25,
                "type": "proportional",
            },
        },
    )
    _CACHED_BOLT_MODEL = gemma4_text.Model(args)
    return _CACHED_BOLT_MODEL


def _capture_bolt_mkkv_v2(model: gemma4_text.Model, tokens: list[int]) -> bytes:
    cache = model.make_cache()
    _ = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    mx.eval([c.state for c in cache])
    layers_kv = {}
    for lid in (5, 11, 17, 23):
        k_mx, v_mx = cache[lid].keys, cache[lid].values
        off = cache[lid].offset
        layers_kv[lid] = (
            np.transpose(np.asarray(k_mx, dtype=np.float32)[0, :, :off, :], (1, 0, 2)),
            np.transpose(np.asarray(v_mx, dtype=np.float32)[0, :, :off, :], (1, 0, 2)),
        )
    return encode_mkkv_v2(
        scope="fa_5_11_17_23",
        n_tokens=len(tokens),
        layers_kv=layers_kv,
        layer_quants={
            5: KvQuantKind.INT4_G32,
            11: KvQuantKind.INT4_G32,
            17: KvQuantKind.INT4_G32,
            23: KvQuantKind.INT8_G32,
        },
    )


def _make_cascade_nemotron_model() -> nemotron_h.Model:
    global _CACHED_CASCADE_MODEL
    if _CACHED_CASCADE_MODEL is not None:
        return _CACHED_CASCADE_MODEL
    mx.random.seed(71)
    args = nemotron_h.ModelArgs(
        model_type="nemotron_h",
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        max_position_embeddings=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_bias=False,
        mamba_num_heads=2,
        mamba_head_dim=8,
        mamba_proj_bias=False,
        ssm_state_size=8,
        conv_kernel=4,
        n_groups=2,
        time_step_limit=(0.0, float("inf")),
        time_step_min=0.001,
        time_step_max=0.1,
        hybrid_override_pattern="MM*",
        layer_norm_epsilon=1e-5,
        use_bias=False,
        mlp_bias=False,
        use_conv_bias=True,
        head_dim=16,
    )
    _CACHED_CASCADE_MODEL = nemotron_h.Model(args)
    return _CACHED_CASCADE_MODEL


def _capture_cascade_chsp(
    model: nemotron_h.Model, tokens: list[int], rq: HybridRecurrentQuant
) -> bytes:
    cache = model.make_cache()
    logits = model(mx.array([tokens], dtype=mx.int32), cache=cache)
    mx.eval(logits, [c.state for c in cache])
    n_pos = len(tokens)
    ch = CascadeHeader(
        hidden=32,
        n_mamba=2,
        n_attn=1,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        rope_dim=0,
        ssm_conv_kernel=4,
        ssm_inner_size=16,
        ssm_n_groups=2,
        ssm_state_size=8,
        ssm_n_heads=2,
        ssm_head_dim=8,
        kv_type=CascadeKvType.F16,
        last_hidden_valid=1,
        position_contract=b"engine_post_rope",
        layer_pattern=b"MM*",
    )
    mamba_layers = []
    for idx in (0, 1):
        conv_np = np.asarray(cache[idx][0], dtype=np.float32)[0]
        ssm_np = np.asarray(cache[idx][1], dtype=np.float32)[0]
        mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))
    off = cache[2].offset
    k_np = np.transpose(
        np.asarray(cache[2].keys, dtype=np.float32)[0, :, :off, :], (1, 0, 2)
    )
    v_np = np.transpose(
        np.asarray(cache[2].values, dtype=np.float32)[0, :, :off, :], (1, 0, 2)
    )
    attn_layer = CascadeAttnLayer(
        k_bytes=encode_hybrid_kv_tensor(k_np, CascadeKvType.F16),
        v_bytes=encode_hybrid_kv_tensor(v_np, CascadeKvType.F16),
    )
    page = CascadeStatePage(
        envelope=HybridEnvelope(
            magic=CHSP_MAGIC,
            version=1,
            flags=0,
            header_bytes=HYBRID_ENVELOPE_BYTES
            + 58
            + len(ch.position_contract)
            + len(ch.layer_pattern),
            payload_bytes=0,
            n_pos=n_pos,
            tmax=128,
            model_fingerprint=_fp(0xA1),
            tokenizer_fingerprint=_fp(0xB2),
            adapter_fingerprint=_fp(0xC3),
            prefix_token_sha256=_fp(0xD4),
        ),
        header=ch,
        mamba_layers=tuple(mamba_layers),
        attn_layers=(attn_layer,),
        last_hidden=np.zeros((32,), dtype=np.float32),
    )
    return encode_chsp(page, quant=rq)


class _DummyQwen4Model(nn.Module):
    """Minimal MLX QSA + GDN + 4-slot PLE stub matching Qwen4 cache geometry."""

    def __init__(self) -> None:
        super().__init__()
        self.args = SimpleNamespace(model_type="qwen4_exp", eos_token_id=63)
        self.embed_tokens = nn.Embedding(64, 32)
        self.layers = [
            SimpleNamespace(self_attn=SimpleNamespace(n_kv_heads=2, head_dim=32)),
            SimpleNamespace(
                linear_attn=SimpleNamespace(
                    n_k=2, n_v=2, dk=8, dv=8, conv_kernel_size=4
                )
            ),
        ]

    def make_cache(self) -> list:
        return [CacheList(KVCache(), KVCache()), ArraysCache(size=4)]


class _FakeDetokenizer:
    def __init__(self) -> None:
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token: int) -> None:
        self.last_segment = f"t{token}"

    def finalize(self) -> None:
        self.last_segment = ""


class _FakeTokenizer:
    eos_token_ids = {63}
    eos_token_id = 63
    bos_token = None
    has_chat_template = False
    chat_template = None
    tool_parser = None
    think_start = None
    think_end = None

    @property
    def detokenizer(self) -> _FakeDetokenizer:
        return _FakeDetokenizer()

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if not text:
            return [1]
        return [((ord(ch) % 50) + 2) for ch in text[:12]]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        return " ".join(f"t{t}" for t in token_ids)

    def apply_chat_template(
        self, messages, tokenize: bool = False, **kwargs
    ) -> str | list[int]:
        joined = "\n".join(
            f"{m.get('role', 'user')}:{m.get('content', '')}" for m in messages
        )
        return self.encode(joined) if tokenize else joined


class _RecordingEngine:
    """Test double capturing forwarded kwargs on oMLX FastAPI routes."""

    def __init__(self, model: gemma4_text.Model, model_dir: Path) -> None:
        self._model = model
        self._model_name = str(model_dir)
        self.model_type = "gemma4_text"
        self.tokenizer = _FakeTokenizer()
        self.supports_logprobs = True
        self.is_diffusion_model = False
        self.specprefill_draft_path = None
        self.lora_adapters = None
        self.unsupported_request_fields: tuple[str, ...] = ()
        self.calls: list[dict] = []

    def count_chat_tokens(self, messages, tools=None, **kwargs) -> int:
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False)
        return len(self.tokenizer.encode(prompt))

    async def start(self) -> None:
        return None

    async def preflight_chat(self, messages, **kwargs) -> None:
        return None

    async def preflight_completion(self, prompt, **kwargs) -> None:
        return None

    async def chat(self, messages, **kwargs) -> GenerationOutput:
        self.calls.append(
            {"kind": "chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        return GenerationOutput(
            text="ok-chat",
            prompt_tokens=6,
            completion_tokens=2,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def stream_chat(self, messages, **kwargs):
        self.calls.append(
            {"kind": "stream_chat", "messages": messages, "kwargs": dict(kwargs)}
        )
        yield GenerationOutput(
            text="ok-stream",
            new_text="ok-stream",
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def generate(self, prompt, **kwargs) -> GenerationOutput:
        self.calls.append(
            {"kind": "generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        return GenerationOutput(
            text="ok-comp",
            prompt_tokens=6,
            completion_tokens=2,
            finish_reason="stop",
            cached_tokens=3,
        )

    async def stream_generate(self, prompt, **kwargs):
        self.calls.append(
            {"kind": "stream_generate", "prompt": prompt, "kwargs": dict(kwargs)}
        )
        yield GenerationOutput(
            text="ok-comp-stream",
            new_text="ok-comp-stream",
            prompt_tokens=6,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
            cached_tokens=3,
        )


class TestOMLXMongrelKV(unittest.TestCase):
    """End-to-end tests for oMLX MongrelKV codec consumption, scheduler isolation, and HTTP API."""

    def test_consumes_canonical_mongrelkv_and_passes_conformance(self) -> None:
        self.assertTrue(omlx_mk.HAS_MONGRELKV)
        self.assertIs(omlx_mk.load_mongrelkv_page, load_mongrelkv_page)
        self.assertIs(omlx_mk.rebase_partial_rope_keys, rebase_partial_rope_keys)

        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        conf_dir = (
            Path(conf_env)
            if conf_env
            else Path(__file__).resolve().parents[2] / "mongrelkv" / "conformance"
        )
        if not (conf_dir / "vectors.json").is_file():
            self.skipTest("MongrelKV conformance/vectors.json not present")
        report = run_conformance_suite(conf_dir)
        failures = [f"{r.name}: {r.detail}" for r in report.results if not r.passed]
        self.assertTrue(report.passed, f"Conformance failures: {failures}")
        self.assertGreaterEqual(len(report.results), 45)

    def test_bolt_sparse_4layer_hydration_pos_offset_and_scheduler_ssd_isolation(
        self,
    ) -> None:
        model = _make_bolt_gemma4_model()
        page_tokens = [10, 11, 12]
        mkkv_blob = _capture_bolt_mkkv_v2(model, page_tokens)

        # Verify FP64 proportional RoPE rebasing matches mlx_lm ProportionalRoPE.
        rng = np.random.default_rng(19)
        raw = rng.normal(0.0, 1.0, size=(1, 2, 5, 64)).astype(np.float32)
        rope = ProportionalRoPE(
            64, rotated_dims=16, traditional=False, base=1_000_000.0
        )
        k_pos0 = np.asarray(rope(mx.array(raw), offset=0), dtype=np.float32)
        k_pos17 = np.asarray(rope(mx.array(raw), offset=17), dtype=np.float32)
        rebased = rebase_partial_rope_keys(
            k_pos0,
            delta_pos=17,
            rope_dim=16,
            rope_base=1_000_000.0,
            rope_type="proportional",
        )
        self.assertLess(float(np.max(np.abs(rebased - k_pos17))), 1e-5)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            ssd_dir = root / "ssd_cache"
            page_dir.mkdir()
            ssd_dir.mkdir()
            (page_dir / "bolt.mkkv").write_bytes(mkkv_blob)

            # 1. Direct hydration at pos_offset=0 keeps all 20 SWA layers strictly empty.
            prep0 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            self.assertTrue(prep0.cache_salt.startswith("mongrelkv:"))
            self.assertEqual(
                escape_untrusted_cache_salt("mongrelkv:forged"),
                "standard:mongrelkv:forged",
            )
            self.assertEqual(escape_untrusted_cache_salt("user:abc"), "user:abc")

            cache0, rem0, cached0, sum0 = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep0
            )
            self.assertEqual(sum0.populated_layers, (5, 11, 17, 23))
            self.assertEqual(len(sum0.untouched_swa_layers), 20)
            self.assertEqual(cached0, len(page_tokens))
            self.assertEqual(rem0, [1, 2, 3, 4, 5, 6])
            for lid in sum0.untouched_swa_layers:
                self.assertIsInstance(cache0[lid], RotatingKVCache)
                self.assertIsNone(cache0[lid].keys)
                self.assertIsNone(cache0[lid].values)
                self.assertEqual(cache0[lid].offset, 0)

            # 2. pos_offset=3 warms system prefix [0:3] and rebases page keys into [3:6].
            prep3 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache3, rem3, cached3, sum3 = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep3
            )
            self.assertEqual(rem3, [4, 5, 6])
            self.assertEqual(cached3, 3 + len(page_tokens))
            self.assertEqual(cache3[5].offset, 6)
            self.assertEqual(
                cache3[0].offset, 3
            )  # SWA layer warmed on system prefix only

            # 2b. captured_token_origin P_orig=3 with pos_offset=3 yields delta_pos=0 (no re-rotation).
            orig3_raw = b"bolt-orig3-raw"
            (page_dir / "bolt_orig3.raw").write_bytes(orig3_raw)
            (page_dir / "bolt_orig3.mkkv").write_bytes(mkkv_blob)
            (page_dir / "bolt_orig3.manifest.json").write_text(
                json.dumps(
                    _make_canonical_manifest(
                        orig3_raw,
                        mkkv_blob,
                        payload_reference="bolt_orig3.mkkv",
                        captured_token_origin=3,
                    )
                ),
                encoding="utf-8",
            )
            prep_orig3 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt_orig3.mkkv", pos_offset=3),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )
            cache_orig3, _, _, _ = hydrate_omlx_prompt_cache(
                model, [1, 2, 3, 4, 5, 6], prep_orig3
            )
            k_raw_l5 = np.transpose(
                parse_mkkv((page_dir / "bolt_orig3.mkkv").read_bytes()).layers[0].k,
                (1, 0, 2),
            )[None, ...]
            k_inj_l5 = np.asarray(cache_orig3[5].keys[:, :, 3:6, :], dtype=np.float32)
            self.assertLess(float(np.max(np.abs(k_inj_l5 - k_raw_l5))), 1e-5)

            # 3. Live oMLX Scheduler + BlockAwarePrefixCache + PagedSSDCacheManager isolation.
            sched_cfg = SchedulerConfig(
                max_num_seqs=2,
                paged_cache_block_size=4,
                initial_cache_blocks=16,
                paged_ssd_cache_dir=str(ssd_dir),
                paged_ssd_cache_max_size=64 * 1024 * 1024,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="bolt-test",
            )
            scheduler = Scheduler(model, _FakeTokenizer(), sched_cfg)

            def _drain_stores() -> None:
                for fut in list(scheduler._inflight_store_futures.values()):
                    fut.result(timeout=10)
                if scheduler.paged_ssd_cache_manager is not None:
                    scheduler.paged_ssd_cache_manager.wait_for_pending_writes(10.0)

            try:
                prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
                # First run a standard text request so paged/SSD prefix cache is warm.
                std_req = Request(
                    request_id="std-1",
                    prompt=prompt_ids,
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                )
                scheduler.add_request(std_req)
                std_done = False
                for _ in range(16):
                    out = scheduler.step()
                    if any(o.request_id == "std-1" and o.finished for o in out.outputs):
                        std_done = True
                        break
                self.assertTrue(std_done)
                _drain_stores()

                ssd_files_before = {p.name for p in ssd_dir.rglob("*") if p.is_file()}
                ssd_stats_before = (
                    scheduler.paged_ssd_cache_manager.get_stats_dict()
                    if scheduler.paged_ssd_cache_manager is not None
                    else {}
                )
                stats_before = (
                    scheduler.block_aware_cache.get_stats()
                    if scheduler.block_aware_cache is not None
                    else {}
                )

                # Now run a MongrelKV request on the EXACT SAME prompt_ids.
                prep_sched = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                    allowed_dir=page_dir,
                    model=model,
                    model_key="bolt-test",
                    num_prompt_tokens=len(prompt_ids),
                )
                mk_req = Request(
                    request_id="mk-1",
                    prompt=prompt_ids,
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                    mongrel_kv=prep_sched,
                    mongrel_kv_cache_salt=prep_sched.cache_salt,
                )
                scheduler.add_request(mk_req)
                self.assertTrue(mk_req.bypass_prefix_cache)
                self.assertTrue(mk_req.skip_cache_store)
                self.assertTrue(mk_req.packed_prefill_excluded)

                mk_out = None
                for _ in range(16):
                    out = scheduler.step()
                    for item in out.outputs:
                        if item.request_id == "mk-1" and item.finished:
                            mk_out = item
                            break
                    if mk_out is not None:
                        break
                self.assertIsNotNone(mk_out)
                self.assertIsNone(mk_out.error)
                self.assertEqual(len(mk_out.output_token_ids), 2)
                self.assertEqual(mk_req.cached_tokens, len(page_tokens))
                _drain_stores()

                ssd_files_after = {p.name for p in ssd_dir.rglob("*") if p.is_file()}
                ssd_stats_after = (
                    scheduler.paged_ssd_cache_manager.get_stats_dict()
                    if scheduler.paged_ssd_cache_manager is not None
                    else {}
                )
                stats_after = (
                    scheduler.block_aware_cache.get_stats()
                    if scheduler.block_aware_cache is not None
                    else {}
                )
                # Zero new SSD cache files written and zero prefix cache reads/stores performed.
                self.assertEqual(ssd_files_after - ssd_files_before, set())
                self.assertEqual(stats_before, stats_after)
                self.assertEqual(
                    ssd_stats_before.get("saves"), ssd_stats_after.get("saves")
                )
                self.assertEqual(
                    ssd_stats_before.get("loads"), ssd_stats_after.get("loads")
                )
            finally:
                scheduler.shutdown()

    def test_cascade3_chsp_and_qwen4_mhsp_hydration_and_fail_closed_arch(self) -> None:
        # 1. Cascade 3 CHSP v1 & v2 on real nemotron_h model with continuation parity.
        cmodel = _make_cascade_nemotron_model()
        prefix = [2, 3, 4, 5, 6, 7]
        cont = [8, 9]
        ref_cache = cmodel.make_cache()
        _ = cmodel(mx.array([prefix], dtype=mx.int32), cache=ref_cache)
        ref_logits = cmodel(mx.array([cont], dtype=mx.int32), cache=ref_cache)
        mx.eval(ref_logits)
        ref_np = np.asarray(ref_logits, dtype=np.float32)

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            for rq, min_cos in (
                (HybridRecurrentQuant.FP32, 0.9999),
                (HybridRecurrentQuant.INT8_G32, 0.999),
                (HybridRecurrentQuant.BF16, 0.999),
            ):
                blob = _capture_cascade_chsp(cmodel, prefix, rq)
                fname = f"cascade_{rq.name.lower()}.chsp"
                (pdir / fname).write_bytes(blob)
                prep = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=fname, pos_offset=0),
                    allowed_dir=pdir,
                    model=cmodel,
                    model_key="cascade3-test",
                    num_prompt_tokens=len(cont),
                )
                hcache, rem, cached, summary = hydrate_omlx_prompt_cache(
                    cmodel, cont, prep
                )
                self.assertEqual(rem, cont)
                self.assertEqual(cached, len(prefix))
                self.assertEqual(summary.recurrent_layers, (0, 1))
                self.assertEqual(summary.populated_layers, (2,))
                got_logits = cmodel(mx.array([cont], dtype=mx.int32), cache=hcache)
                mx.eval(got_logits)
                self.assertGreater(_cosine(ref_np, np.asarray(got_logits)), min_cos)

            # Unsupported architecture: CHSP against gemma4_text MUST fail closed.
            bolt_model = _make_bolt_gemma4_model()
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bolt_model, parse_chsp((pdir / "cascade_fp32.chsp").read_bytes())
                )

            # 2. Qwen4 MHSP v1 & v2 hydration into QSA CacheList + GDN/PLE 4-slot ArraysCache.
            qmodel = _DummyQwen4Model()
            qh = Qwen4Header(
                hidden=32,
                n_layers=2,
                n_qsa=1,
                n_gdn=1,
                n_kv_heads=2,
                head_dim=32,
                idx_hd=16,
                idx_kpool=4,
                ple_index=1,
                hc=2,
                gdn_nk=2,
                gdn_nv=2,
                gdn_dk=8,
                gdn_dv=8,
                gdn_dconv=4,
                ple_conv_k=3,
                ple_ngram=3,
                vocab=64,
                kv_type=Qwen4KvType.F16,
                has_mtp=0,
            )
            n_pos = 8
            k_arr = np.linspace(-0.5, 0.5, n_pos * 2 * 32, dtype=np.float32).reshape(
                n_pos, 2, 32
            )
            v_arr = np.linspace(0.5, -0.5, n_pos * 2 * 32, dtype=np.float32).reshape(
                n_pos, 2, 32
            )
            qtok = np.arange(1, n_pos + 1, dtype=np.int32)
            qpage = Qwen4StatePage(
                envelope=HybridEnvelope(
                    magic=MHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                    payload_bytes=0,
                    n_pos=n_pos,
                    tmax=64,
                    model_fingerprint=_fp(0x11),
                    tokenizer_fingerprint=_fp(0x22),
                    adapter_fingerprint=_fp(0x33),
                    prefix_token_sha256=_tok_sha(qtok),
                ),
                header=qh,
                layers=(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=0,
                            layer_type=2,
                            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            pool_stride=4,
                            n_pool=2,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_arr, Qwen4KvType.F16),
                        v_bytes=encode_hybrid_kv_tensor(v_arr, Qwen4KvType.F16),
                        indexer=Qwen4IndexerState(
                            ring=np.ones(
                                (MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32
                            )
                            * 0.25,
                            pooled_keys=np.ones((2, 16), dtype=np.float32) * 0.5,
                        ),
                    ),
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=1,
                            layer_type=1,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(
                            conv_state=np.ones((3, 48), dtype=np.float32) * 0.125,
                            state=np.ones((2, 8, 8), dtype=np.float32) * 0.25,
                        ),
                    ),
                ),
                ple_conv=np.ones((2, 3, 2, 32), dtype=np.float32) * 0.0625,
                tok_hist=np.arange(1, n_pos + 1, dtype=np.int32),
                last_h_nextn=np.zeros((2, 32), dtype=np.float32),
            )
            mhsp_blob = encode_mhsp(qpage, quant=HybridRecurrentQuant.INT8_G32)
            (pdir / "qwen4.mhsp").write_bytes(mhsp_blob)
            qprep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="qwen4.mhsp", pos_offset=0),
                allowed_dir=pdir,
                model=qmodel,
                model_key="qwen4-test",
                num_prompt_tokens=4,
            )
            qcache, qrem, qcached, qsum = hydrate_omlx_prompt_cache(
                qmodel, [10, 11, 12, 13], qprep
            )
            self.assertEqual(qrem, [10, 11, 12, 13])
            self.assertEqual(qcached, n_pos)
            self.assertEqual(qsum.populated_layers, (0,))
            self.assertEqual(qsum.recurrent_layers, (1,))
            self.assertEqual(qcache[0][0].offset, n_pos)
            self.assertEqual(qcache[0][1].offset, n_pos)
            self.assertEqual(qcache[1][0].shape, (1, 3, 48))
            self.assertEqual(qcache[1][1].shape, (1, 2, 8, 8))
            self.assertEqual(qcache[1][2].shape, (1, 6, 64))
            self.assertEqual(np.asarray(qcache[1][3]).tolist(), [[7 ^ 63, 8 ^ 63]])

            # Unsupported architecture: MHSP against gemma4_text fails closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bolt_model, parse_mhsp(mhsp_blob)
                )
            # Non-zero pos_offset on MHSP fails closed.
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    qmodel, parse_mhsp(mhsp_blob), pos_offset=1, num_prompt_tokens=4
                )
            # Targeting an SWA RotatingKVCache layer (layer 22 in fa_plus_22) fails closed.
            bad_mkkv = encode_mkkv_v2(
                scope="fa_plus_22",
                n_tokens=2,
                layers_kv={
                    lid: (
                        np.zeros((2, 2, 64), dtype=np.float32),
                        np.zeros((2, 2, 64), dtype=np.float32),
                    )
                    for lid in (5, 11, 17, 22, 23)
                },
                layer_quants={lid: KvQuantKind.BF16 for lid in (5, 11, 17, 22, 23)},
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(bolt_model, parse_mkkv(bad_mkkv))

    def test_fastapi_openai_and_anthropic_endpoints_security_and_noop(self) -> None:
        model = _make_bolt_gemma4_model()
        mkkv_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])
        chsp_blob = _capture_cascade_chsp(
            _make_cascade_nemotron_model(), [2, 3, 4, 5], HybridRecurrentQuant.FP32
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            model_dir = root / "model_dir"
            outside_file = root / "outside.mkkv"
            page_dir.mkdir()
            model_dir.mkdir()
            outside_file.write_bytes(mkkv_blob)

            sys_prompt = "You are a helpful memory assistant."
            sys_sha = compute_system_prompt_sha256(sys_prompt)
            good_vo = hashlib.sha256(b"omlx-vo-good").hexdigest()
            bad_vo = hashlib.sha256(b"omlx-vo-bad").hexdigest()
            hmac_key = b"omlx-test-hmac-key"

            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": good_vo,
                        "is_oscar_rv_folded": True,
                    }
                ),
                encoding="utf-8",
            )

            # Valid signed page + manifest + .raw sidecar
            valid_raw = b"valid-page-raw-source"
            (page_dir / "valid.raw").write_bytes(valid_raw)
            (page_dir / "valid.mkkv").write_bytes(mkkv_blob)
            valid_manifest = _make_canonical_manifest(
                valid_raw,
                mkkv_blob,
                payload_reference="valid.mkkv",
                system_prompt_sha256=sys_sha,
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "valid.manifest.json").write_text(
                json.dumps(valid_manifest), encoding="utf-8"
            )

            # Completion page without system_prompt_sha256 (for /v1/completions)
            comp_raw = b"comp-page-raw-source"
            (page_dir / "comp.raw").write_bytes(comp_raw)
            (page_dir / "comp.mkkv").write_bytes(mkkv_blob)
            comp_manifest = _make_canonical_manifest(
                comp_raw,
                mkkv_blob,
                payload_reference="comp.mkkv",
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "comp.manifest.json").write_text(
                json.dumps(comp_manifest), encoding="utf-8"
            )

            # Bad base fingerprint page
            bad_vo_raw = b"bad-vo-raw-source"
            (page_dir / "bad_vo.raw").write_bytes(bad_vo_raw)
            (page_dir / "bad_vo.mkkv").write_bytes(mkkv_blob)
            bad_vo_manifest = _make_canonical_manifest(
                bad_vo_raw,
                mkkv_blob,
                payload_reference="bad_vo.mkkv",
                system_prompt_sha256=sys_sha,
                vo_basis_sha256=bad_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "bad_vo.manifest.json").write_text(
                json.dumps(bad_vo_manifest), encoding="utf-8"
            )

            # Wrong architecture page (CHSP against gemma4_text)
            wrong_raw = b"wrong-arch-raw-source"
            (page_dir / "wrong_arch.raw").write_bytes(wrong_raw)
            (page_dir / "wrong_arch.chsp").write_bytes(chsp_blob)
            chsp_man = _make_canonical_manifest(
                wrong_raw,
                chsp_blob,
                payload_reference="wrong_arch.chsp",
                vo_basis_sha256=good_vo,
                is_oscar_rv_folded=True,
                hmac_key=hmac_key,
            )
            (page_dir / "wrong_arch.manifest.json").write_text(
                json.dumps(chsp_man), encoding="utf-8"
            )

            # Symlinks & POSIX FIFO inside page_dir
            real_sub = page_dir / "real_sub"
            real_sub.mkdir()
            (real_sub / "nested.mkkv").write_bytes(mkkv_blob)
            (page_dir / "intra.mkkv").symlink_to(page_dir / "valid.mkkv")
            (page_dir / "sub_link").symlink_to(real_sub)
            if hasattr(os, "mkfifo"):
                os.mkfifo(page_dir / "pipe.mkkv")

            engine = _RecordingEngine(model, model_dir)
            orig_get_engine = omlx_server.get_engine_for_model
            orig_pool = omlx_server._server_state.engine_pool
            orig_gs = omlx_server._server_state.global_settings
            orig_hmac = omlx_server._server_state.mongrel_kv_hmac_key
            orig_api_key = omlx_server._server_state.api_key
            orig_bind = omlx_server._server_state.bind_host

            async def _fake_get_engine(model_id, lease=None):
                if lease is not None:
                    lease._resolved_model_id = model_id
                return engine

            pool = EnginePool()
            pool._entries["bolt"] = EngineEntry(
                model_id="bolt",
                model_path=str(model_dir),
                model_type="llm",
                engine_type="batched",
                estimated_size=0,
                config_model_type="gemma4_text",
                engine=engine,
            )
            gs = GlobalSettings(base_path=root / "omlx_home")
            gs.cache.mongrel_kv_dir = None  # Disabled by default!
            gs.auth.allow_unauthenticated_inference = True

            omlx_server.get_engine_for_model = _fake_get_engine
            omlx_server._server_state.engine_pool = pool
            omlx_server._server_state.global_settings = gs
            omlx_server._server_state.mongrel_kv_hmac_key = hmac_key
            omlx_server._server_state.api_key = None
            omlx_server._server_state.bind_host = "127.0.0.1"

            try:
                client = TestClient(omlx_server.app)

                # 1. Default no-op request without mongrel_kv works normally and leaves cache intact.
                resp_noop = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [{"role": "user", "content": "hello world"}],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(resp_noop.status_code, 200, resp_noop.text)
                self.assertNotIn("mongrel_kv", engine.calls[-1]["kwargs"])
                self.assertFalse(
                    engine.calls[-1]["kwargs"].get("bypass_prefix_cache", False)
                )
                self.assertFalse(
                    engine.calls[-1]["kwargs"].get("skip_cache_store", False)
                )

                # 2. Disabled by default (mongrel_kv_dir=None) -> fail closed HTTP 400!
                resp_disabled = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_disabled.status_code, 400)

                # Enable allowlisted directory.
                gs.cache.mongrel_kv_dir = str(page_dir)

                # 3. Valid OpenAI /v1/chat/completions (non-streaming & streaming).
                for stream_flag in (False, True):
                    resp_ok = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "stream": stream_flag,
                            "mongrel_kv": {
                                "page": "valid.mkkv",
                                "expected_crc32": f"{compute_crc32(mkkv_blob):08x}",
                            },
                        },
                    )
                    self.assertEqual(resp_ok.status_code, 200, resp_ok.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 4. Valid OpenAI /v1/completions (non-streaming & streaming).
                for stream_flag in (False, True):
                    resp_comp = client.post(
                        "/v1/completions",
                        json={
                            "model": "bolt",
                            "prompt": "hello completion",
                            "max_tokens": 4,
                            "stream": stream_flag,
                            "mongrel_kv_page": "comp.mkkv",
                        },
                    )
                    self.assertEqual(resp_comp.status_code, 200, resp_comp.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 5. Valid Anthropic /v1/messages (system string & block list, streaming & non-streaming).
                for sys_val, stream_flag in (
                    (sys_prompt, False),
                    ([{"type": "text", "text": sys_prompt}], True),
                ):
                    resp_anth = client.post(
                        "/v1/messages",
                        json={
                            "model": "bolt",
                            "max_tokens": 4,
                            "system": sys_val,
                            "stream": stream_flag,
                            "messages": [{"role": "user", "content": "query"}],
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(resp_anth.status_code, 200, resp_anth.text)
                    last_kw = engine.calls[-1]["kwargs"]
                    self.assertIsNotNone(last_kw.get("mongrel_kv"))
                    self.assertTrue(last_kw.get("bypass_prefix_cache"))
                    self.assertTrue(last_kw.get("skip_cache_store"))

                # 6. Adversarial HTTP 400 checks (including stream=True BEFORE SSE starts!).
                bad_chat_cases = [
                    # Path traversal
                    {"page": "../outside.mkkv"},
                    # Intra-dir symlink
                    {"page": "intra.mkkv"},
                    # Intermediate dir symlink
                    {"page": "sub_link/nested.mkkv"},
                    # Corrupt expected CRC32
                    {
                        "page": "valid.mkkv",
                        "expected_crc32": f"{compute_crc32(mkkv_blob) ^ 1:08x}",
                    },
                    # Base fingerprint mismatch vs model_dir/mindfall_base_fingerprint.json
                    {"page": "bad_vo.mkkv"},
                    # Wrong architecture (CHSP on gemma4_text)
                    {"page": "wrong_arch.chsp"},
                    # pos_offset >= prompt length
                    {"page": "valid.mkkv", "pos_offset": 999},
                ]
                if hasattr(os, "mkfifo"):
                    bad_chat_cases.append({"page": "pipe.mkkv"})

                for mk_payload in bad_chat_cases:
                    resp_bad = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "stream": True,
                            "mongrel_kv": mk_payload,
                        },
                    )
                    self.assertEqual(
                        resp_bad.status_code,
                        400,
                        f"Expected 400 for {mk_payload}, got {resp_bad.status_code}: {resp_bad.text}",
                    )

                # System prompt mismatch on OpenAI and Anthropic routes -> HTTP 400
                resp_sys_bad = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": "Different prompt"},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_sys_bad.status_code, 400)

                resp_anth_sys_bad = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": "Different Anthropic system",
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_anth_sys_bad.status_code, 400)

                # enable_thinking=True rejected fail-closed on both OpenAI & Anthropic routes
                resp_think_oai = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "enable_thinking": True,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_oai.status_code, 400)

                resp_think_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "thinking": {"type": "enabled", "budget_tokens": 128},
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_anth.status_code, 400)

                # Multi-prompt /v1/completions list rejected cleanly
                resp_multi = client.post(
                    "/v1/completions",
                    json={
                        "model": "bolt",
                        "prompt": ["prompt a", "prompt b"],
                        "max_tokens": 4,
                        "mongrel_kv_page": "comp.mkkv",
                    },
                )
                self.assertEqual(resp_multi.status_code, 400)

                # Wrong server HMAC key fails closed -> HTTP 400
                omlx_server._server_state.mongrel_kv_hmac_key = b"wrong-key"
                resp_hmac = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "query"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_hmac.status_code, 400)
                omlx_server._server_state.mongrel_kv_hmac_key = hmac_key

                # Anthropic thinking.type == "adaptive" rejected fail-closed -> HTTP 400
                resp_think_adapt = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "thinking": {"type": "adaptive"},
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_think_adapt.status_code, 400)

                # Engine default _enable_thinking=True rejected unless caller opts out
                engine._enable_thinking = True
                try:
                    resp_default_think = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(resp_default_think.status_code, 400)

                    resp_explicit_off = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "query"},
                            ],
                            "max_tokens": 4,
                            "chat_template_kwargs": {"enable_thinking": False},
                            "mongrel_kv": {"page": "valid.mkkv"},
                        },
                    )
                    self.assertEqual(
                        resp_explicit_off.status_code, 200, resp_explicit_off.text
                    )
                finally:
                    engine._enable_thinking = None

                # Anthropic non-text system block fails closed -> HTTP 400
                resp_anth_nontext_sys = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": "AAAA",
                                },
                            },
                            {"type": "text", "text": sys_prompt},
                        ],
                        "messages": [{"role": "user", "content": "query"}],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_anth_nontext_sys.status_code, 400)

                # Multimodal media + MongrelKV fails closed on OpenAI and Anthropic -> HTTP 400
                resp_vlm_oai = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": "describe"},
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": "data:image/png;base64,AAAA"
                                        },
                                    },
                                ],
                            },
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_vlm_oai.status_code, 400)

                resp_vlm_anth = client.post(
                    "/v1/messages",
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "messages": [
                            {
                                "role": "user",
                                "content": [
                                    {
                                        "type": "image",
                                        "source": {
                                            "type": "base64",
                                            "media_type": "image/png",
                                            "data": "AAAA",
                                        },
                                    },
                                    {"type": "text", "text": "describe"},
                                ],
                            }
                        ],
                        "mongrel_kv": {"page": "valid.mkkv"},
                    },
                )
                self.assertEqual(resp_vlm_anth.status_code, 400)

                # /v1/responses fails closed when mongrel_kv* fields are supplied
                for bad_key, bad_val in (
                    ("mongrel_kv", {"page": "valid.mkkv"}),
                    ("mongrel_kv_page", "valid.mkkv"),
                    ("mongrel_kv_pages", ["valid.mkkv"]),
                ):
                    resp_r_bad = client.post(
                        "/v1/responses",
                        json={
                            "model": "bolt",
                            "input": "hello",
                            bad_key: bad_val,
                        },
                    )
                    self.assertEqual(resp_r_bad.status_code, 400)
            finally:
                omlx_server.get_engine_for_model = orig_get_engine
                omlx_server._server_state.engine_pool = orig_pool
                omlx_server._server_state.global_settings = orig_gs
                omlx_server._server_state.mongrel_kv_hmac_key = orig_hmac
                omlx_server._server_state.api_key = orig_api_key
                omlx_server._server_state.bind_host = orig_bind

    def test_cli_settings_validation_and_secret_non_persistence(self) -> None:
        import sys
        from unittest import mock

        from fastapi import HTTPException

        captured = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            page_dir.mkdir()
            not_a_dir = root / "plain_file"
            not_a_dir.write_text("x", encoding="utf-8")

            with (
                mock.patch.object(
                    omlx_cli, "serve_command", side_effect=lambda a: captured.append(a)
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "omlx",
                        "serve",
                        "--enable-mongrel-kv-dir",
                        str(page_dir),
                        "--mongrel-kv-hmac-key",
                        "ephemeral-secret",
                    ],
                ),
            ):
                omlx_cli.main()
            self.assertEqual(len(captured), 1)
            args = captured[-1]
            self.assertEqual(args.enable_mongrel_kv_dir, str(page_dir))
            self.assertEqual(args.mongrel_kv_hmac_key, "ephemeral-secret")
            self.assertTrue(_has_cli_overrides(args))

            # HMAC key alone MUST NOT count as a persisted CLI override.
            with (
                mock.patch.object(
                    omlx_cli, "serve_command", side_effect=lambda a: captured.append(a)
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    ["omlx", "serve", "--mongrel-kv-hmac-key", "ephemeral-secret"],
                ),
            ):
                omlx_cli.main()
            secret_only = captured[-1]
            self.assertFalse(_has_cli_overrides(secret_only))

            settings = GlobalSettings(base_path=root / "home")
            settings._apply_cli_overrides(args)
            self.assertEqual(settings.cache.mongrel_kv_dir, str(page_dir))
            self.assertEqual(settings.validate(), [])
            # Roundtrip to_dict / from_dict preserves mongrel_kv_dir and never stores secrets.
            dumped = settings.cache.to_dict()
            self.assertEqual(dumped["mongrel_kv_dir"], str(page_dir))
            self.assertNotIn("ephemeral-secret", json.dumps(dumped))
            reloaded = type(settings.cache).from_dict(dumped)
            self.assertEqual(reloaded.mongrel_kv_dir, str(page_dir))

            # Non-existent or file mongrel_kv_dir fails settings.validate().
            settings.cache.mongrel_kv_dir = str(root / "does_not_exist")
            self.assertTrue(any("mongrel_kv_dir" in e for e in settings.validate()))
            settings.cache.mongrel_kv_dir = str(not_a_dir)
            self.assertTrue(any("mongrel_kv_dir" in e for e in settings.validate()))

        # Contradictory flat vs structured request fields fail closed.
        with self.assertRaises(InvalidRequestError):
            normalize_mongrel_kv_request(
                MongrelKVRequestOptions(page="a.mkkv"), mongrel_kv_page="b.mkkv"
            )
        with self.assertRaises(InvalidRequestError):
            normalize_mongrel_kv_request(None, mongrel_kv_pos_offset=4)

    def test_live_batch_isolation_speculative_guards_and_fail_closed_edges(
        self,
    ) -> None:
        from unittest import mock

        from mongrelkv import encode_mkkv_v1

        from omlx import scheduler as omlx_sched_mod

        model = _make_bolt_gemma4_model()
        mkkv_blob = _capture_bolt_mkkv_v2(model, [10, 11, 12])

        with tempfile.TemporaryDirectory() as td:
            page_dir = Path(td)
            (page_dir / "bolt.mkkv").write_bytes(mkkv_blob)
            prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                allowed_dir=page_dir,
                model=model,
                model_key="bolt-test",
                num_prompt_tokens=6,
            )

            # 1. Live-batch isolation against self.running and self.prefilling.
            sched_cfg = SchedulerConfig(
                max_num_seqs=4,
                paged_cache_block_size=4,
                initial_cache_blocks=16,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="bolt-test",
            )
            scheduler = Scheduler(model, _FakeTokenizer(), sched_cfg)
            try:
                std_live = Request(
                    request_id="std-live",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                )
                scheduler.add_request(std_live)
                scheduler.step()
                self.assertIn("std-live", scheduler.running)

                mk_live = Request(
                    request_id="mk-live",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                    mongrel_kv=prep,
                    mongrel_kv_cache_salt=prep.cache_salt,
                )
                scheduler.add_request(mk_live)
                # Next step while std-live is still running MUST NOT admit mk-live.
                scheduler.step()
                if "std-live" in scheduler.running:
                    self.assertNotIn("mk-live", scheduler.running)
                    self.assertTrue(
                        any(r.request_id == "mk-live" for r in scheduler.waiting)
                    )

                # Drain until mk-live is admitted solo, then verify a waiting
                # standard request cannot co-admit while mk-live is running.
                for _ in range(12):
                    if "mk-live" in scheduler.running:
                        break
                    scheduler.step()
                self.assertIn("mk-live", scheduler.running)
                self.assertEqual(list(scheduler.running.keys()), ["mk-live"])

                std_after = Request(
                    request_id="std-after",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                )
                scheduler.add_request(std_after)
                scheduler.step()
                if "mk-live" in scheduler.running:
                    self.assertNotIn("std-after", scheduler.running)
                    self.assertTrue(
                        any(r.request_id == "std-after" for r in scheduler.waiting)
                    )
                for _ in range(16):
                    if not scheduler.running and not scheduler.waiting:
                        break
                    scheduler.step()
                self.assertFalse(scheduler.running)
                self.assertFalse(scheduler.waiting)

                # 2. SpecPrefill, DFlash, VLM MTP, and _mtp_priming MUST NOT run on MongrelKV.
                dflash_calls: list[str] = []
                vlm_mtp_calls: list[str] = []
                mtp_priming_calls: list[str] = []

                class _FakeDrafter:
                    window = 4
                    target_layer_ids = [0]

                    def prepare_request(self, *args, **kwargs):
                        dflash_calls.append("prepare")

                    def seed_request(self, *args, **kwargs):
                        dflash_calls.append("seed")

                    def bind_uid(self, *args, **kwargs):
                        dflash_calls.append("bind_uid")

                    def release_request(self, *args, **kwargs):
                        pass

                fake_drafter = _FakeDrafter()
                scheduler._specprefill_draft_model = object()
                scheduler._vlm_mtp_drafter = object()
                mk_spec = Request(
                    request_id="mk-spec",
                    prompt=[1, 2, 3, 4, 5, 6],
                    sampling_params=SamplingParams(max_tokens=2, temperature=0.0),
                    mongrel_kv=prep,
                    mongrel_kv_cache_salt=prep.cache_salt,
                )
                mk_spec._specprefill_enabled = True
                with (
                    mock.patch.object(
                        omlx_sched_mod, "_block_drafter_for", return_value=fake_drafter
                    ),
                    mock.patch.object(
                        scheduler,
                        "_route_to_vlm_mtp",
                        side_effect=lambda *a, **kw: (
                            vlm_mtp_calls.append("route") or None
                        ),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "activate_request",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("act"),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "bind_uid",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("bind"),
                    ),
                    mock.patch.object(
                        omlx_sched_mod._mtp_priming,
                        "capture_tail_boundary",
                        side_effect=lambda *a, **kw: mtp_priming_calls.append("cap"),
                    ),
                ):
                    scheduler.add_request(mk_spec)
                    self.assertFalse(getattr(mk_spec, "_specprefill_enabled", True))
                    scheduler._try_specprefill_scoring(mk_spec)
                    self.assertIsNone(mk_spec.specprefill_indices)
                    for _ in range(12):
                        if not scheduler.running and not scheduler.waiting:
                            break
                        scheduler.step()
                self.assertEqual(dflash_calls, [])
                self.assertEqual(vlm_mtp_calls, [])
                self.assertEqual(mtp_priming_calls, [])
            finally:
                scheduler.shutdown()

        # 3. Partial-presence MHSP GDN (GDN without CONV) fails closed with MongrelKVCompatibilityError.
        qmodel = _DummyQwen4Model()
        qh = Qwen4Header(
            hidden=32,
            n_layers=2,
            n_qsa=1,
            n_gdn=1,
            n_kv_heads=2,
            head_dim=32,
            idx_hd=16,
            idx_kpool=4,
            ple_index=1,
            hc=2,
            gdn_nk=2,
            gdn_nv=2,
            gdn_dk=8,
            gdn_dv=8,
            gdn_dconv=4,
            ple_conv_k=3,
            ple_ngram=3,
            vocab=64,
            kv_type=Qwen4KvType.F16,
            has_mtp=0,
        )
        n_pos = 4
        k_arr = np.zeros((n_pos, 2, 32), dtype=np.float32)
        v_arr = np.zeros((n_pos, 2, 32), dtype=np.float32)
        partial_tok = np.arange(1, n_pos + 1, dtype=np.int32)
        partial_qpage = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=n_pos,
                tmax=64,
                model_fingerprint=_fp(0x11),
                tokenizer_fingerprint=_fp(0x22),
                adapter_fingerprint=_fp(0x33),
                prefix_token_sha256=_tok_sha(partial_tok),
            ),
            header=qh,
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=4,
                        n_pool=1,
                    ),
                    k_bytes=encode_hybrid_kv_tensor(k_arr, Qwen4KvType.F16),
                    v_bytes=encode_hybrid_kv_tensor(v_arr, Qwen4KvType.F16),
                    indexer=Qwen4IndexerState(
                        ring=np.zeros(
                            (MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32
                        ),
                        pooled_keys=np.zeros((1, 16), dtype=np.float32),
                    ),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=1,
                        presence=MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=n_pos,
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=None,
                        state=np.ones((2, 8, 8), dtype=np.float32),
                    ),
                ),
            ),
            ple_conv=np.zeros((2, 3, 2, 32), dtype=np.float32),
            tok_hist=np.arange(1, n_pos + 1, dtype=np.int32),
            last_h_nextn=np.zeros((2, 32), dtype=np.float32),
        )
        parsed_partial = parse_mhsp(encode_mhsp(partial_qpage))
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(qmodel, parsed_partial)

        # 4. Non-global MKKV layer with delta_pos != 0 on dense non-rotating KVCache fails closed,
        # and flat rope_parameters/rope_scaling with yarn fails closed.
        class _DenseModel:
            def __init__(
                self,
                rope_params: dict | None = None,
                rope_scaling: dict | None = None,
            ):
                self.args = SimpleNamespace(
                    rope_parameters=rope_params,
                    rope_scaling=rope_scaling,
                    rope_theta=10000.0,
                )
                self.layers = [
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            n_kv_heads=2,
                            head_dim=64,
                            rope=SimpleNamespace(
                                dims=64, base=10000.0, traditional=False, scale=1.0
                            ),
                            is_sliding=False,
                            config=self.args,
                        )
                    )
                    for _ in range(24)
                ]

            def make_cache(self):
                return [KVCache() for _ in range(24)]

        dense_plain = _DenseModel()
        non_global_blob = encode_mkkv_v1(
            scope="donor_22_23",
            n_tokens=2,
            layers_kv={
                22: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                ),
            },
            quant=KvQuantKind.BF16,
        )
        parsed_non_global = parse_mkkv(non_global_blob)
        self.assertFalse(parsed_non_global.layers[0].is_global)
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(
                dense_plain,
                parsed_non_global,
                pos_offset=2,
                num_prompt_tokens=6,
            )

        global_blob = encode_mkkv_v1(
            scope="donor_23_only",
            n_tokens=2,
            layers_kv={
                23: (
                    np.zeros((2, 2, 64), dtype=np.float32),
                    np.zeros((2, 2, 64), dtype=np.float32),
                )
            },
            quant=KvQuantKind.BF16,
        )
        parsed_global = parse_mkkv(global_blob)
        self.assertTrue(parsed_global.layers[0].is_global)
        for bad_dense in (
            _DenseModel(rope_params={"rope_type": "yarn", "factor": 4.0}),
            _DenseModel(rope_scaling={"type": "yarn", "factor": 4.0}),
        ):
            with self.assertRaises(MongrelKVCompatibilityError):
                validate_mongrelkv_model_compatibility(
                    bad_dense,
                    parsed_global,
                    pos_offset=2,
                    num_prompt_tokens=6,
                )

        # 5. Direct unit checks for extract_anthropic_system_prompt, media detection, and /v1/responses guard.
        with self.assertRaises(InvalidRequestError):
            extract_anthropic_system_prompt(
                [{"type": "image", "source": {}}, {"type": "text", "text": "hello"}]
            )
        self.assertTrue(
            messages_contain_multimodal_media(
                [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "x"}}],
                    }
                ]
            )
        )
        self.assertEqual(
            escape_untrusted_cache_salt("mongrelkv:spoof"), "standard:mongrelkv:spoof"
        )
        with self.assertRaises(InvalidRequestError):
            reject_unsupported_mongrel_kv_fields(
                SimpleNamespace(model_extra={"mongrel_kv_page": "a.mkkv"})
            )

    def test_capabilities_live_extraction_and_r4_security_hardening(self) -> None:
        """Verify dynamic capability reporting, live MLX extract->parse->hydrate->forward
        round-trips (Bolt MKKV v2, Qwen4 MHSP v2 rec8, Cascade 3 CHSP v2 rec8),
        expired SWA reset, looped-model guard, /v1/completions system_prompt block,
        and complete thinking/reasoning/effort/budget fail-closed guards."""
        from omlx.mongrelkv import (
            PreparedMongrelKVInjection,
            describe_omlx_mongrelkv_capabilities,
            enforce_mongrel_kv_thinking_disabled,
            extract_omlx_chsp_page,
            extract_omlx_mhsp_page,
            extract_omlx_mkkv_page,
            extract_omlx_mongrelkv_page,
        )

        # 1. Dynamic capability discovery across Bolt Gemma4, Qwen4, Cascade 3, and Looped Qwen4.
        bmodel = _make_bolt_gemma4_model()
        bcaps = describe_omlx_mongrelkv_capabilities(bmodel)
        self.assertEqual(bcaps.arch_family, "gemma4")
        self.assertTrue(bcaps.supports_mkkv and bcaps.supports_inject and bcaps.supports_extract)
        self.assertFalse(bcaps.supports_mhsp or bcaps.supports_chsp)
        self.assertEqual(bcaps.global_layers, (5, 11, 17, 23))
        self.assertIn("fa_5_11_17_23", bcaps.supported_mkkv_scopes)

        qmodel = _DummyQwen4Model()
        qcaps = describe_omlx_mongrelkv_capabilities(qmodel)
        self.assertEqual(qcaps.arch_family, "qwen4_hybrid")
        self.assertTrue(qcaps.supports_mhsp and qcaps.supports_inject and qcaps.supports_extract)
        self.assertFalse(qcaps.supports_mkkv or qcaps.supports_chsp)

        looped_q = _DummyQwen4Model()
        looped_q.args.is_looped = True
        lcaps = describe_omlx_mongrelkv_capabilities(looped_q)
        self.assertTrue(lcaps.is_looped)
        self.assertFalse(lcaps.supports_mhsp or lcaps.supports_inject or lcaps.supports_extract)

        cmodel = _make_cascade_nemotron_model()
        ccaps = describe_omlx_mongrelkv_capabilities(cmodel)
        self.assertEqual(ccaps.arch_family, "nemotron_h_cascade")
        self.assertTrue(ccaps.supports_chsp and ccaps.supports_inject and ccaps.supports_extract)
        self.assertEqual(ccaps.mamba2_layers, (0, 1))
        self.assertEqual(ccaps.global_layers, (2,))

        # 2. Bolt Gemma4 MKKV v2 live-cache extract -> parse -> hydrate -> forward parity + expired SWA reset.
        doc_tokens = [4, 7, 11, 13, 17, 19]
        bcache = bmodel.make_cache()
        _ = bmodel(mx.array([doc_tokens], dtype=mx.int32), cache=bcache)
        mx.eval([c.state for c in bcache])
        mkkv_bytes = extract_omlx_mongrelkv_page(bmodel, bcache, version=2, last_layer_q8=True)
        parsed_mkkv = parse_mkkv(mkkv_bytes)
        self.assertEqual(parsed_mkkv.version, 2)
        self.assertEqual(parsed_mkkv.n_tokens, len(doc_tokens))
        self.assertEqual(tuple(l.layer_id for l in parsed_mkkv.layers), (5, 11, 17, 23))
        self.assertEqual(parsed_mkkv.layers[-1].quant, KvQuantKind.INT8_G32)

        # Hydrate at pos_offset=2 with a page >= sliding_window to verify expired SWA reset!
        big_tokens = list(range(2, 2 + int(bmodel.args.sliding_window) + 2))
        big_cache = bmodel.make_cache()
        _ = bmodel(mx.array([big_tokens], dtype=mx.int32), cache=big_cache)
        mx.eval([c.state for c in big_cache])
        big_mkkv = extract_omlx_mkkv_page(bmodel, big_cache, version=2)
        big_parsed = parse_mkkv(big_mkkv)
        prep_big = PreparedMongrelKVInjection(
            loaded=omlx_mk.LoadedMongrelKVPage(
                page=big_parsed,
                crc32=compute_crc32(big_mkkv),
                sha256=compute_sha256_hex(big_mkkv),
                nbytes=len(big_mkkv),
                manifest=None,
                source_path=Path("big.mkkv"),
            ),
            pos_offset=2,
            cache_salt="mongrelkv:test",
            page_ref="big.mkkv",
        )
        hcache, rem, cached_n, _ = hydrate_omlx_prompt_cache(
            bmodel, [1, 2, 3, 4], prep_big
        )
        self.assertEqual(rem, [3, 4])
        self.assertEqual(cached_n, 2 + len(big_tokens))
        # Expired SWA layers MUST be reset cleanly to offset == 0 (no stale pre-window keys!).
        for swa_id in bcaps.swa_layers:
            self.assertEqual(hcache[swa_id].offset, 0)
            self.assertIsNone(hcache[swa_id].keys)

        # 3. Cascade 3 / Nemotron-H CHSP v2 rec8 live-cache extract -> parse -> hydrate -> forward parity.
        ctokens = [5, 8, 12, 19, 23, 31]
        ccache = cmodel.make_cache()
        _ = cmodel(mx.array([ctokens], dtype=mx.int32), cache=ccache)
        mx.eval([c.state for c in ccache])
        cont = mx.array([[41, 42]], dtype=mx.int32)
        ref_logits = np.asarray(cmodel(cont, cache=ccache), dtype=np.float32)

        # Re-run prefix into a fresh cache and extract CHSP v2 rec8 via unified extractor!
        ccache2 = cmodel.make_cache()
        _ = cmodel(mx.array([ctokens], dtype=mx.int32), cache=ccache2)
        mx.eval([c.state for c in ccache2])
        chsp_bytes = extract_omlx_mongrelkv_page(
            cmodel,
            ccache2,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0x11),
            tokenizer_fingerprint=_fp(0x22),
            adapter_fingerprint=_fp(0x33),
            prefix_token_sha256=_fp(0x44),
        )
        parsed_chsp = parse_chsp(chsp_bytes)
        self.assertEqual(parsed_chsp.envelope.version, 2)
        self.assertEqual(parsed_chsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        prep_chsp = PreparedMongrelKVInjection(
            loaded=omlx_mk.LoadedMongrelKVPage(
                page=parsed_chsp,
                crc32=compute_crc32(chsp_bytes),
                sha256=compute_sha256_hex(chsp_bytes),
                nbytes=len(chsp_bytes),
                manifest=None,
                source_path=Path("c.chsp"),
            ),
            pos_offset=0,
            cache_salt="mongrelkv:chsp",
            page_ref="c.chsp",
        )
        ch_cache, _, _, _ = hydrate_omlx_prompt_cache(cmodel, [41, 42], prep_chsp)
        hyd_logits = np.asarray(cmodel(cont, cache=ch_cache), dtype=np.float32)
        self.assertGreater(_cosine(ref_logits, hyd_logits), 0.995)

        # 4. Qwen4 MHSP v2 rec8 live-cache extract -> parse -> hydrate round-trip.
        qcache = qmodel.make_cache()
        rng = np.random.default_rng(77)
        qcache[0][0].update_and_fetch(
            mx.array(rng.normal(0, 0.25, (1, 2, 4, 32)).astype(np.float32)),
            mx.array(rng.normal(0, 0.25, (1, 2, 4, 32)).astype(np.float32)),
        )
        qcache[0][1].update_and_fetch(
            mx.array(rng.normal(0, 0.25, (1, 1, 4, 16)).astype(np.float32)),
            mx.array(rng.normal(0, 0.25, (1, 1, 4, 16)).astype(np.float32)),
        )
        qcache[1][0] = mx.array(rng.normal(0, 0.25, (1, 3, 48)).astype(np.float32))
        qcache[1][1] = mx.array(rng.normal(0, 0.25, (1, 2, 8, 8)).astype(np.float32))
        qcache[1][2] = mx.array(rng.normal(0, 0.25, (1, 6, 64)).astype(np.float32))
        qtoks = [10, 11, 12, 13]
        qcache[1][3] = mx.array([[12 ^ 63, 13 ^ 63]], dtype=mx.int32)
        mhsp_bytes = extract_omlx_mhsp_page(
            qmodel,
            qcache,
            qtoks,
            recurrent_quant=HybridRecurrentQuant.INT8_G32,
            model_fingerprint=_fp(0x51),
            tokenizer_fingerprint=_fp(0x52),
            adapter_fingerprint=_fp(0x53),
        )
        parsed_mhsp = parse_mhsp(mhsp_bytes)
        self.assertEqual(parsed_mhsp.envelope.version, 2)
        self.assertEqual(parsed_mhsp.recurrent_quant, HybridRecurrentQuant.INT8_G32)
        validate_mongrelkv_model_compatibility(qmodel, parsed_mhsp)
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(looped_q, parsed_mhsp)
        # Non-zero captured_token_origin MUST fail closed on MHSP & CHSP.
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(
                qmodel,
                omlx_mk.LoadedMongrelKVPage(
                    page=parsed_mhsp,
                    crc32=compute_crc32(mhsp_bytes),
                    sha256=compute_sha256_hex(mhsp_bytes),
                    nbytes=len(mhsp_bytes),
                    manifest={"captured_token_origin": 4},
                    source_path=Path("q.mhsp"),
                ),
            )

        # 5. /v1/completions MUST unconditionally reject system_prompt_sha256 (even sha256("")).
        empty_sys_sha = compute_system_prompt_sha256("")
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            raw_b = b"bolt-raw-empty-sys"
            (pdir / "bolt.raw").write_bytes(raw_b)
            (pdir / "bolt.mkkv").write_bytes(mkkv_bytes)
            (pdir / "bolt.manifest.json").write_text(
                json.dumps(
                    _make_canonical_manifest(
                        raw_b,
                        mkkv_bytes,
                        payload_reference="bolt.mkkv",
                        system_prompt_sha256=empty_sys_sha,
                    )
                ),
                encoding="utf-8",
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt.mkkv"),
                    allowed_dir=pdir,
                    model=bmodel,
                    model_key="bolt",
                    effective_system_prompt="",
                    num_prompt_tokens=8,
                    is_completions=True,
                )

        # 6. Complete thinking/reasoning/effort/budget/output_config/preserve_thinking fail-closed guards.
        for bad_req in (
            {"thinking": {}},
            {"thinking": {"type": "disabled", "budget_tokens": 512}},
            {"reasoning": {}},
            {"reasoning": {"effort": "low"}},
            {"reasoning": {"enabled": True}},
            {"reasoning": {"budget_tokens": 256}},
            {"output_config": {"effort": "high"}},
            {"reasoning_effort": "medium"},
            {"effort": "low"},
            {"thinking_budget_tokens": 128},
            {"preserve_thinking": True},
            {"chat_template_kwargs": "not-an-object"},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # 7. GET /v1/mongrelkv/capabilities endpoint reports dynamic model capabilities.
        async def _noop_async() -> None:
            return None

        fake_pool = SimpleNamespace(
            _engines={
                "bolt-e4b": SimpleNamespace(engine=SimpleNamespace(_model=bmodel)),
                "cascade-3": SimpleNamespace(engine=SimpleNamespace(_model=cmodel)),
            },
            shutdown=_noop_async,
            preload_pinned_models=_noop_async,
        )
        old_pool = omlx_server._server_state.engine_pool
        omlx_server._server_state.engine_pool = fake_pool
        try:
            client = TestClient(omlx_server.app)
            resp = client.get("/v1/mongrelkv/capabilities")
            self.assertEqual(resp.status_code, 200)
            data = resp.json()
            self.assertTrue(data["models"]["bolt-e4b"]["supports_mkkv"])
            self.assertTrue(data["models"]["cascade-3"]["supports_chsp"])
        finally:
            omlx_server._server_state.engine_pool = old_pool

    def test_pr_review_nested_thinking_pure_nope_and_kept_turn_cache_isolation(self):
        """Regression tests for nested chat_template_kwargs thinking, pure-NoPE, and _KeptTurnCache."""
        from omlx.mongrelkv import (
            _infer_layer_rope_params,
            enforce_mongrel_kv_thinking_disabled,
        )

        # 1. Nested chat_template_kwargs.{thinking,reasoning,output_config} MUST fail closed.
        for bad_req in (
            {"chat_template_kwargs": {"thinking": {"type": "enabled"}}},
            {"chat_template_kwargs": {"thinking": {"type": "disabled", "budget_tokens": 64}}},
            {"chat_template_kwargs": {"thinking": True}},
            {"chat_template_kwargs": {"reasoning": {}}},
            {"chat_template_kwargs": {"reasoning": {"enabled": True}}},
            {"chat_template_kwargs": {"reasoning": {"effort": "high"}}},
            {"chat_template_kwargs": {"reasoning": {"budget_tokens": 128}}},
            {"chat_template_kwargs": {"output_config": {"effort": "medium"}}},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # Explicitly disabled nested forms remain permitted.
        enforce_mongrel_kv_thinking_disabled(
            {
                "chat_template_kwargs": {
                    "enable_thinking": False,
                    "thinking": {"type": "disabled"},
                    "reasoning": {"enabled": False, "effort": "none"},
                    "output_config": {"effort": "none"},
                }
            }
        )

        # 2. Pure-NoPE Nemotron-H MUST return rope_dim=0, rope_type="none" regardless
        #    of any stray partial_rotary_factor on model args.
        nope_model = SimpleNamespace(
            model_type="nemotron_h",
            args=SimpleNamespace(
                model_type="nemotron_h",
                partial_rotary_factor=0.5,
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 1000000.0,
                    "partial_rotary_factor": 0.5,
                },
            ),
            layers=[
                SimpleNamespace(
                    mixer=SimpleNamespace(
                        config=SimpleNamespace(
                            model_type="nemotron_h",
                            partial_rotary_factor=0.5,
                        ),
                        rope=SimpleNamespace(dims=32),
                    )
                )
            ],
        )
        self.assertEqual(
            _infer_layer_rope_params(nope_model, 0, 64),
            (0, 10000.0, "none", 1.0),
        )

        # 3. Upstream _KeptTurnCache MUST never store or serve a MongrelKV request.
        sched = Scheduler.__new__(Scheduler)
        sched._kept_turn_cache = None
        sched.waiting = []
        sched.prefilling = []
        sched.running = {}
        mk_req = Request(
            request_id="mk-kept-1",
            prompt="hi",
            prompt_token_ids=[1, 2, 3, 4],
            sampling_params=SamplingParams(max_tokens=4),
            mongrel_kv=SimpleNamespace(cache_salt="mk:salt"),
        )
        kv = KVCache()
        kv.keys = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
        kv.values = mx.zeros((1, 2, 4, 8), dtype=mx.float32)
        kv.offset = 4
        sched._keep_turn_cache({"mk-kept-1"}, mk_req, [1, 2, 3, 4], [{}], [kv])
        self.assertIsNone(sched._kept_turn_cache)

        sched._kept_turn_cache = SimpleNamespace(
            tokens=[1, 2, 3], keys=[1, 2, 3], layers=[(kv, None)]
        )
        self.assertFalse(sched._kept_turn_cache_serves(mk_req))

    def test_pass2_developer_role_hmac_keyfile_and_thinking_hardening(self):
        """Regression tests for developer-role prompt binding, 0600 HMAC keyfile, and thinking guards."""
        from omlx.mongrelkv import (
            enforce_mongrel_kv_thinking_disabled,
            extract_effective_chat_system_prompt,
            load_hmac_key_file,
            resolve_mongrel_kv_hmac_key,
        )

        # 1. OpenAI developer role MUST be included in effective system prompt extraction.
        self.assertEqual(
            extract_effective_chat_system_prompt(
                [
                    {"role": "developer", "content": "Be strict."},
                    {
                        "role": "system",
                        "content": [{"type": "input_text", "text": "No leaks."}],
                    },
                    {"role": "user", "content": "hi"},
                ]
            ),
            "Be strict.\nNo leaks.",
        )
        with self.assertRaises(InvalidRequestError):
            extract_effective_chat_system_prompt(
                [
                    {
                        "role": "developer",
                        "content": [{"type": "image_url", "image_url": "data:..."}],
                    }
                ]
            )

        # 2. Extra thinking/reasoning/budget controls MUST fail closed (top-level & nested).
        for bad_req in (
            {"effort_name": "high"},
            {"thinking_mode": "enabled"},
            {"reasoning_budget_tokens": 256},
            {"output_config": {"thinking": {"type": "enabled"}}},
            {"output_config": {"budget_tokens": 128}},
            {"chat_template_kwargs": {"effort_name": "medium"}},
            {"chat_template_kwargs": {"thinking_mode": "enabled"}},
            {"chat_template_kwargs": {"reasoning_budget_tokens": 64}},
            {"chat_template_kwargs": {"output_config": {"thinking": True}}},
            {"chat_template_kwargs": {"output_config": {"budget_tokens": 64}}},
        ):
            with self.assertRaises(InvalidRequestError, msg=f"Failed to reject {bad_req}"):
                enforce_mongrel_kv_thinking_disabled(bad_req)

        # 3. Hardened 0600 HMAC keyfile loader rejects 0644, symlink, FIFO, empty, >4096 B, and dual flags.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kf = root / "hmac.key"
            kf.write_bytes(b"  omlx-pass2-secret\n")
            os.chmod(kf, 0o644)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf)
            os.chmod(kf, 0o600)
            self.assertEqual(load_hmac_key_file(kf), b"omlx-pass2-secret")
            self.assertEqual(
                resolve_mongrel_kv_hmac_key(key_file=kf), b"omlx-pass2-secret"
            )
            with self.assertRaises(ValueError):
                resolve_mongrel_kv_hmac_key(key_str="inline", key_file=kf)

            kf_empty = root / "empty.key"
            kf_empty.write_bytes(b" \t\r\n")
            os.chmod(kf_empty, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_empty)

            kf_big = root / "big.key"
            kf_big.write_bytes(b"x" * 4097)
            os.chmod(kf_big, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_big)

            kf_link = root / "link.key"
            kf_link.symlink_to(kf)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_link)

            kf_fifo = root / "fifo.key"
            os.mkfifo(kf_fifo, 0o600)
            with self.assertRaises(ValueError):
                load_hmac_key_file(kf_fifo)

        # 4. Official security conformance fixtures fail closed via prepare_mongrelkv_injection.
        conf_env = os.environ.get("MONGRELKV_CONFORMANCE_DIR")
        if conf_env:
            sec_dir = Path(conf_env) / "security"
            if sec_dir.is_dir():
                bolt_stub = SimpleNamespace(
                    model_type="gemma4_text",
                    args=SimpleNamespace(model_type="gemma4_text"),
                    layers=[
                        SimpleNamespace(
                            layer_type=(
                                "full_attention"
                                if i in (5, 11, 17, 23)
                                else "sliding_attention"
                            ),
                            self_attn=SimpleNamespace(
                                n_kv_heads=2,
                                head_dim=512 if i in (5, 11, 17, 23) else 256,
                            ),
                        )
                        for i in range(24)
                    ],
                )
                # bound_page.mkkv binds system_prompt_sha256; smuggled developer prompt MUST fail closed!
                with self.assertRaises(InvalidRequestError):
                    prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(page="bound_page.mkkv"),
                        allowed_dir=sec_dir,
                        model=bolt_stub,
                        model_key="bolt",
                        model_path=sec_dir,
                        effective_system_prompt=extract_effective_chat_system_prompt(
                            [{"role": "developer", "content": "attacker override"}]
                        ),
                        hmac_key=b"mongrelkv-conformance-bundle-key",
                    )
                # Matching developer prompt succeeds cleanly!
                prep_ok = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bound_page.mkkv"),
                    allowed_dir=sec_dir,
                    model=bolt_stub,
                    model_key="bolt",
                    model_path=sec_dir,
                    effective_system_prompt=extract_effective_chat_system_prompt(
                        [
                            {
                                "role": "developer",
                                "content": "You are a concise, faithful assistant answering from memory.",
                            }
                        ]
                    ),
                    hmac_key=b"mongrelkv-conformance-bundle-key",
                )
                self.assertEqual(prep_ok.page.n_tokens, 4)

    def test_host_load_and_staging_performance_invariants(self) -> None:
        """Verify single-pass ingress validation, zero FP32 decode on MHSP/CHSP, batched finiteness, and vectorized indexer."""
        from unittest import mock

        import mongrelkv as canonical_mk
        from omlx.mongrelkv import extract_omlx_mhsp_page

        # 1. Single validate_mongrelkv_model_compatibility call across prepare -> add_request -> hydrate!
        bmodel = _make_bolt_gemma4_model()
        page_tokens = [4, 5, 6, 7]
        mkkv_blob = _capture_bolt_mkkv_v2(bmodel, page_tokens)

        class _FakeTok:
            eos_token_id = 1
            eos_token_ids = {1}

            def encode(self, text: str) -> list[int]:
                return [1, 2, 3, 4]

            def decode(self, ids: list[int]) -> str:
                return "ok"

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "bolt.mkkv").write_bytes(mkkv_blob)
            orig_validate = omlx_mk.validate_mongrelkv_model_compatibility
            val_calls = 0

            def _counting_validate(*args, **kwargs):
                nonlocal val_calls
                val_calls += 1
                return orig_validate(*args, **kwargs)

            sched_cfg = SchedulerConfig(
                max_num_seqs=2,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="bolt-perf-test",
            )
            scheduler = Scheduler(bmodel, _FakeTok(), sched_cfg)
            try:
                with mock.patch.object(
                    omlx_mk,
                    "validate_mongrelkv_model_compatibility",
                    side_effect=_counting_validate,
                ):
                    prep = prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(page="bolt.mkkv", pos_offset=0),
                        allowed_dir=pdir,
                        model=bmodel,
                        model_key="bolt-perf",
                        num_prompt_tokens=4,
                    )
                    self.assertEqual(val_calls, 1)
                    req = Request(
                        request_id="mk-once",
                        prompt=[10, 11, 12, 13],
                        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                        mongrel_kv=prep,
                        mongrel_kv_cache_salt=prep.cache_salt,
                    )
                    scheduler.add_request(req)
                    self.assertEqual(val_calls, 1)
                    hcache, rem, cached, _ = hydrate_omlx_prompt_cache(
                        bmodel, [10, 11, 12, 13], prep
                    )
                    self.assertEqual(val_calls, 1)
                    self.assertEqual(cached, len(page_tokens))
                    self.assertEqual(rem, [10, 11, 12, 13])
            finally:
                scheduler.shutdown()

        # 2. MHSP (F16 & Q8_0, n_pos=72 ring wrap + n_pos=2 n_pool=0) and CHSP (Q8_0) MUST NOT call
        #    decode_hybrid_kv_tensor during validation OR hydration, and MUST match exact numeric parity!
        qmodel = _DummyQwen4Model()
        rng = np.random.default_rng(123)
        for n_pos, kv_type in (
            (72, Qwen4KvType.F16),
            (72, Qwen4KvType.Q8_0),
            (2, Qwen4KvType.Q8_0),
        ):
            stride = 4
            n_pool = n_pos // stride
            k_arr = rng.normal(0, 0.5, (n_pos, 2, 32)).astype(np.float32)
            v_arr = rng.normal(0, 0.5, (n_pos, 2, 32)).astype(np.float32)
            ring = rng.normal(0, 0.25, (MHSP_INDEXER_RING_ENTRIES, 16)).astype(np.float32)
            pooled = rng.normal(0, 0.25, (n_pool, 16)).astype(np.float32)
            qtok = np.asarray([1 + (i % 60) for i in range(n_pos)], dtype=np.int32)
            qpage = Qwen4StatePage(
                envelope=HybridEnvelope(
                    magic=MHSP_MAGIC,
                    version=1,
                    flags=0,
                    header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                    payload_bytes=0,
                    n_pos=n_pos,
                    tmax=128,
                    model_fingerprint=_fp(0x11),
                    tokenizer_fingerprint=_fp(0x22),
                    adapter_fingerprint=_fp(0x33),
                    prefix_token_sha256=_tok_sha(qtok),
                ),
                header=Qwen4Header(
                    hidden=32,
                    n_layers=2,
                    n_qsa=1,
                    n_gdn=1,
                    n_kv_heads=2,
                    head_dim=32,
                    idx_hd=16,
                    idx_kpool=stride,
                    ple_index=1,
                    hc=2,
                    gdn_nk=2,
                    gdn_nv=2,
                    gdn_dk=8,
                    gdn_dv=8,
                    gdn_dconv=4,
                    ple_conv_k=3,
                    ple_ngram=3,
                    vocab=64,
                    kv_type=kv_type,
                    has_mtp=0,
                ),
                layers=(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=0,
                            layer_type=2,
                            presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                            pool_stride=stride,
                            n_pool=n_pool,
                        ),
                        k_bytes=encode_hybrid_kv_tensor(k_arr, kv_type),
                        v_bytes=encode_hybrid_kv_tensor(v_arr, kv_type),
                        indexer=Qwen4IndexerState(ring=ring, pooled_keys=pooled),
                    ),
                    Qwen4LayerState(
                        row=Qwen4LayerRow(
                            layer_id=1,
                            layer_type=1,
                            presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                            pool_stride=1,
                            n_pool=n_pos,
                        ),
                        gdn=Qwen4GdnState(
                            conv_state=np.ones((3, 48), dtype=np.float32) * 0.1,
                            state=np.ones((2, 8, 8), dtype=np.float32) * 0.2,
                        ),
                    ),
                ),
                ple_conv=np.ones((2, 3, 2, 32), dtype=np.float32) * 0.05,
                tok_hist=qtok,
                last_h_nextn=np.zeros((2, 32), dtype=np.float32),
            )
            mhsp_blob = encode_mhsp(qpage, quant=HybridRecurrentQuant.INT8_G32)
            parsed_q = parse_mhsp(mhsp_blob)
            exp_k = canonical_mk.decode_hybrid_kv_tensor(
                parsed_q.layers[0].k_bytes, kv_type, (n_pos, 2, 32)
            )
            exp_v = canonical_mk.decode_hybrid_kv_tensor(
                parsed_q.layers[0].v_bytes, kv_type, (n_pos, 2, 32)
            )
            prep_q = omlx_mk.PreparedMongrelKVInjection(
                loaded=omlx_mk.LoadedMongrelKVPage(
                    page=parsed_q,
                    crc32=compute_crc32(mhsp_blob),
                    sha256=compute_sha256_hex(mhsp_blob),
                    nbytes=len(mhsp_blob),
                    manifest=None,
                    source_path=Path("q.mhsp"),
                ),
                pos_offset=0,
                cache_salt="mongrelkv:q",
                page_ref="q.mhsp",
            )
            with mock.patch.object(
                canonical_mk,
                "decode_hybrid_kv_tensor",
                side_effect=AssertionError("must not decode full FP32 KV on host"),
            ):
                validate_mongrelkv_model_compatibility(qmodel, prep_q.loaded)
                qcache, _, qcached, _ = hydrate_omlx_prompt_cache(
                    qmodel, [10, 11], prep_q
                )
            self.assertEqual(qcached, n_pos)
            got_k = np.asarray(qcache[0][0].keys[0, :, :n_pos, :].astype(mx.float32))
            got_v = np.asarray(qcache[0][0].values[0, :, :n_pos, :].astype(mx.float32))
            np.testing.assert_allclose(got_k, np.transpose(exp_k, (1, 0, 2)), atol=1e-6)
            np.testing.assert_allclose(got_v, np.transpose(exp_v, (1, 0, 2)), atol=1e-6)

            # Verify exact vectorized ring tail & pooled_keys placement and round-trip extraction!
            raw_k = np.asarray(qcache[0][1].keys[0, 0, :n_pos, :].astype(mx.float32))
            blk_v = np.asarray(qcache[0][1].values[0, 0, :n_pos, :].astype(mx.float32))
            ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
            for p in range(n_pos):
                if p < ring_start:
                    np.testing.assert_array_equal(raw_k[p], np.zeros(16, dtype=np.float32))
                else:
                    np.testing.assert_allclose(raw_k[p], ring[p & 63], atol=1e-6)
            for blk in range(n_pool):
                np.testing.assert_allclose(
                    blk_v[(blk + 1) * stride - 1], pooled[blk], atol=1e-6
                )
            re_blob = extract_omlx_mhsp_page(qmodel, qcache, qtok.tolist(), kv_type=kv_type)
            re_parsed = parse_mhsp(re_blob)
            np.testing.assert_allclose(
                re_parsed.layers[0].indexer.pooled_keys, pooled, atol=1e-6
            )
            for p in range(ring_start, n_pos):
                np.testing.assert_allclose(
                    re_parsed.layers[0].indexer.ring[p & 63], ring[p & 63], atol=1e-6
                )

        # 3. Batched finiteness check catches float16 overflow BEFORE mutating any cache entry!
        f16_qmodel = _DummyQwen4Model()
        f16_qmodel.embed_tokens.weight = mx.zeros((64, 32), dtype=mx.float16)
        overflow_k = np.full((4, 2, 32), 70000.0, dtype=np.float32)
        overflow_q8 = encode_hybrid_kv_tensor(overflow_k, Qwen4KvType.Q8_0)
        qtok4 = np.arange(1, 5, dtype=np.int32)
        ov_page = Qwen4StatePage(
            envelope=HybridEnvelope(
                magic=MHSP_MAGIC,
                version=1,
                flags=0,
                header_bytes=HYBRID_ENVELOPE_BYTES + 76,
                payload_bytes=0,
                n_pos=4,
                tmax=64,
                model_fingerprint=_fp(0x11),
                tokenizer_fingerprint=_fp(0x22),
                adapter_fingerprint=_fp(0x33),
                prefix_token_sha256=_tok_sha(qtok4),
            ),
            header=Qwen4Header(
                hidden=32,
                n_layers=2,
                n_qsa=1,
                n_gdn=1,
                n_kv_heads=2,
                head_dim=32,
                idx_hd=16,
                idx_kpool=4,
                ple_index=1,
                hc=2,
                gdn_nk=2,
                gdn_nv=2,
                gdn_dk=8,
                gdn_dv=8,
                gdn_dconv=4,
                ple_conv_k=3,
                ple_ngram=3,
                vocab=64,
                kv_type=Qwen4KvType.Q8_0,
                has_mtp=0,
            ),
            layers=(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=0,
                        layer_type=2,
                        presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                        pool_stride=4,
                        n_pool=1,
                    ),
                    k_bytes=overflow_q8,
                    v_bytes=encode_hybrid_kv_tensor(
                        np.zeros((4, 2, 32), dtype=np.float32), Qwen4KvType.Q8_0
                    ),
                    indexer=Qwen4IndexerState(
                        ring=np.zeros((MHSP_INDEXER_RING_ENTRIES, 16), dtype=np.float32),
                        pooled_keys=np.zeros((1, 16), dtype=np.float32),
                    ),
                ),
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=1,
                        layer_type=1,
                        presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                        pool_stride=1,
                        n_pool=4,
                    ),
                    gdn=Qwen4GdnState(
                        conv_state=np.zeros((3, 48), dtype=np.float32),
                        state=np.zeros((2, 8, 8), dtype=np.float32),
                    ),
                ),
            ),
            ple_conv=np.zeros((2, 3, 2, 32), dtype=np.float32),
            tok_hist=qtok4,
            last_h_nextn=np.zeros((2, 32), dtype=np.float32),
        )
        ov_blob = encode_mhsp(ov_page, quant=HybridRecurrentQuant.FP32)
        ov_parsed = parse_mhsp(ov_blob)
        with self.assertRaises(MongrelKVCompatibilityError):
            validate_mongrelkv_model_compatibility(f16_qmodel, ov_parsed)
        ov_prep = omlx_mk.PreparedMongrelKVInjection(
            loaded=omlx_mk.LoadedMongrelKVPage(
                page=ov_parsed,
                crc32=compute_crc32(ov_blob),
                sha256=compute_sha256_hex(ov_blob),
                nbytes=len(ov_blob),
                manifest=None,
                source_path=Path("ov.mhsp"),
            ),
            pos_offset=0,
            cache_salt="mongrelkv:ov",
            page_ref="ov.mhsp",
        )
        with self.assertRaises(MongrelKVCompatibilityError):
            hydrate_omlx_prompt_cache(f16_qmodel, [10, 11], ov_prep)

    def test_gemma4_30l_60l_e2b_scope8_generic_global_and_24l_fail_closed(self):
        import tempfile
        from types import SimpleNamespace
        from omlx.mongrelkv import (
            _encode_mkkv_scope8_compat,
            _load_mongrelkv_page_compat,
            describe_omlx_mongrelkv_capabilities,
            validate_mongrelkv_model_compatibility,
        )

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            for n_layers, n_shared, nkv, lids, ver in (
                (30, 0, 2, (5, 11, 17, 23, 29), 2),
                (60, 0, 4, (5, 11, 17, 23, 29, 35, 41, 47, 53, 59), 1),
                (35, 20, 1, (4, 9, 14), 2),
            ):
                layers = [
                    SimpleNamespace(
                        layer_type="full_attention" if i in lids else "sliding_attention",
                        self_attn=SimpleNamespace(
                            is_sliding=(i not in lids),
                            n_kv_heads=nkv if i in lids else nkv * 4,
                            head_dim=512 if i in lids else 256,
                        ),
                    )
                    for i in range(n_layers)
                ]
                model = SimpleNamespace(
                    model_type="gemma4",
                    layers=layers,
                    args=SimpleNamespace(num_kv_shared_layers=n_shared, model_type="gemma4"),
                )
                caps = describe_omlx_mongrelkv_capabilities(model)
                self.assertTrue(caps.supports_mkkv)
                self.assertIn("generic_global", caps.supported_mkkv_scopes)
                lmap = {
                    lid: (
                        np.ones((4, nkv, 512), dtype=np.float32),
                        np.ones((4, nkv, 512), dtype=np.float32) * 0.5,
                    )
                    for lid in lids
                }
                wire = _encode_mkkv_scope8_compat(
                    version=ver,
                    n_tokens=4,
                    n_kv_heads=nkv,
                    layers_kv=lmap,
                    quant="bf16",
                    layer_quants={lid: "bf16" for lid in lids},
                )
                p = tp / f"g4_{n_layers}.mkkv"
                p.write_bytes(wire)
                loaded = _load_mongrelkv_page_compat(p.name, allowed_dir=tp)
                self.assertEqual(loaded.page.scope, "generic_global")
                validate_mongrelkv_model_compatibility(model, loaded, pos_offset=0)
                if n_layers in (30, 60):
                    l24 = {lid: lmap[lid] for lid in (5, 11, 17, 23)}
                    w24 = encode_mkkv_v1(
                        scope="fa_5_11_17_23",
                        quant="bf16",
                        n_tokens=4,
                        layers_kv=l24,
                        n_kv_heads=nkv,
                        strict_bolt_geometry=False,
                    )
                    p24 = tp / f"g4_24_for_{n_layers}.mkkv"
                    p24.write_bytes(w24)
                    loaded24 = _load_mongrelkv_page_compat(p24.name, allowed_dir=tp)
                    with self.assertRaises(MongrelKVCompatibilityError):
                        validate_mongrelkv_model_compatibility(model, loaded24, pos_offset=0)

    def test_wave3_p0_uppercase_block_type_and_batched_extract(self) -> None:
        """I1/I2 P0 BUG: _classify_model_layer handles uppercase block_type ('M','*','E') + batched extract mx.eval."""
        from unittest import mock

        from mlx_lm.models import llama as llama_mod
        from mlx_lm.models.cache import make_prompt_cache

        # P0 BUG fix: uppercase block_type strings from Nemotron-H / hybrid models
        self.assertEqual(
            omlx_mk._classify_model_layer(SimpleNamespace(block_type="M")), "mamba2"
        )
        self.assertEqual(
            omlx_mk._classify_model_layer(SimpleNamespace(block_type=" A ")),
            "full_attention",
        )
        self.assertEqual(
            omlx_mk._classify_model_layer(SimpleNamespace(block_type="*")),
            "full_attention",
        )
        self.assertEqual(
            omlx_mk._classify_model_layer(SimpleNamespace(block_type="E")), "other"
        )
        self.assertEqual(
            omlx_mk._classify_model_layer(SimpleNamespace(block_type="-")), "other"
        )

        # Batched mx.eval (1 call total across 4 layers) in extract_omlx_mkkv_page.
        mx.random.seed(11)
        cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=4,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(cfg)
        pc = make_prompt_cache(model)
        _ = model(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=pc)
        mx.eval([c.state for c in pc])

        orig_eval = mx.eval
        eval_calls = 0

        def _count_eval(*args, **kwargs):
            nonlocal eval_calls
            eval_calls += 1
            return orig_eval(*args, **kwargs)

        with mock.patch.object(mx, "eval", side_effect=_count_eval):
            blob = omlx_mk.extract_omlx_mkkv_page(
                model, pc, scope="generic_global", quant=KvQuantKind.INT8_G32
            )
        self.assertEqual(eval_calls, 1)
        self.assertEqual(len(parse_mkkv(blob).layers), 4)

    def test_wave3_i3_temporal_window_enforcement(self) -> None:
        """I3: enforce [valid_from_ts, valid_to_ts] via current_unix_ts and automatic manifest check."""
        import time as _time

        from mlx_lm.models import llama as llama_mod

        cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(cfg)
        rng = np.random.default_rng(19)
        lmap = {
            lid: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.25,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.25,
            )
            for lid in (0, 1)
        }
        blob = encode_mkkv_v1(
            scope="generic_global",
            quant=KvQuantKind.INT8_G32,
            n_tokens=4,
            layers_kv=lmap,
            n_kv_heads=2,
        )
        sha = compute_sha256_hex(blob)
        now = int(_time.time())
        base_man = {
            "memory_id": 1,
            "revision_id": 1,
            "parent_id": None,
            "lineage_id": 1,
            "principal_scope": [0, 0],
            "policy_generation": 0,
            "transaction_generation": 0,
            "valid_from_ts": now - 60,
            "valid_to_ts": now + 60,
            "content_hash": "",
            "source_byte_ranges": [],
            "tokenizer_fingerprint": "",
            "token_ids": [],
            "byte_token_map": [],
            "embedder_fingerprint": "",
            "representation_kind": "mongrel_kv",
            "model_fingerprint": "",
            "adapter_fingerprint": None,
            "layer_set": [0, 1],
            "shape": [2, 4, 2],
            "dtype": "int8",
            "quantization": "int8_g32",
            "position_contract": "",
            "payload_reference": "",
            "checksum": "",
        }
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "ok.mkkv").write_bytes(blob)
            (tp / "ok.manifest.json").write_text(json.dumps(base_man))
            cache = omlx_mk.MongrelKVPageCache(immutable_page_cache=False)
            prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="ok.mkkv"),
                allowed_dir=tp,
                model=model,
                model_key="llama-ts",
                page_cache=cache,
            )
            self.assertTrue(prep.is_pure_gqa)
            # Explicit expired current_unix_ts fails even on digest cache hit!
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="ok.mkkv"),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-ts",
                    current_unix_ts=now + 120,
                    page_cache=cache,
                )
            # Expired manifest fails automatically without explicit current_unix_ts.
            (tp / "exp.mkkv").write_bytes(blob)
            (tp / "exp.manifest.json").write_text(
                json.dumps(dict(base_man, valid_to_ts=now - 10))
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="exp.mkkv"),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-ts",
                    page_cache=cache,
                )
            # Future manifest fails automatically.
            (tp / "fut.mkkv").write_bytes(blob)
            (tp / "fut.manifest.json").write_text(
                json.dumps(dict(base_man, valid_from_ts=now + 60, valid_to_ts=now + 120))
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="fut.mkkv"),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-ts",
                    page_cache=cache,
                )

    def test_wave3_i4_i5_pure_gqa_partial_overlap_salted_block_cache_and_concurrency(
        self,
    ) -> None:
        """I4/I5: pure-GQA partial-overlap slice-injection, salted block_aware_cache, and concurrent batching."""
        from mlx_lm.models import llama as llama_mod
        from mlx_lm.models.cache import make_prompt_cache

        mx.random.seed(42)
        cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(cfg)
        n_tok = 8
        rng = np.random.default_rng(77)
        lmap = {
            lid: (
                rng.standard_normal((n_tok, 2, 32)).astype(np.float32) * 0.5,
                rng.standard_normal((n_tok, 2, 32)).astype(np.float32) * 0.5,
            )
            for lid in (0, 1)
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=n_tok,
            layers_kv=lmap,
            layer_quants={0: KvQuantKind.INT4_G32, 1: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )
        sha = compute_sha256_hex(blob)

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "gqa.mkkv").write_bytes(blob)
            man = {
                "memory_id": 1,
                "revision_id": 1,
                "parent_id": None,
                "lineage_id": 1,
                "principal_scope": [0, 0],
                "policy_generation": 0,
                "transaction_generation": 0,
                "valid_from_ts": 0,
                "valid_to_ts": 0,
                "content_hash": "",
                "source_byte_ranges": [],
                "tokenizer_fingerprint": "",
                "token_ids": [],
                "byte_token_map": [],
                "embedder_fingerprint": "",
                "representation_kind": "mongrel_kv",
                "model_fingerprint": "",
                "adapter_fingerprint": None,
                "layer_set": [0, 1],
                "shape": [2, n_tok, 2],
                "dtype": "mixed_v2",
                "quantization": "mixed_v2",
                "position_contract": "",
                "payload_reference": "",
                "checksum": "",
                "captured_token_origin": 2,
            }
            (tp / "gqa.manifest.json").write_text(json.dumps(man))
            cache = omlx_mk.MongrelKVPageCache()
            prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="gqa.mkkv", pos_offset=4, tenant_id="tenant-a"
                ),
                allowed_dir=tp,
                model=model,
                model_key="llama-gqa",
                num_prompt_tokens=8,
                page_cache=cache,
            )
            self.assertTrue(prep.is_pure_gqa)

            # 1. Partial-overlap slice-injection with FP64 RoPE delta_pos (+2) matches full injection.
            prompt_ids = [1, 2, 3, 4, 5, 6, 7, 8]
            full_cache, _, _, _ = hydrate_omlx_prompt_cache(
                model, prompt_ids, prep, page_cache=cache
            )
            part_cache = make_prompt_cache(model)
            for lid in (0, 1):
                part_cache[lid].update_and_fetch(
                    full_cache[lid].keys[:, :, :7, :],
                    full_cache[lid].values[:, :, :7, :],
                )
            _, _, _, part_sum = hydrate_omlx_prompt_cache(
                model, prompt_ids, prep, prompt_cache=part_cache, page_cache=cache
            )
            self.assertTrue(part_sum.extra_metadata["partial_overlap"])
            self.assertEqual(part_sum.extra_metadata["source_token_start"], 3)
            self.assertEqual(part_sum.extra_metadata["delta_pos"], 2)
            self.assertEqual(part_sum.n_tokens, 5)
            for lid in (0, 1):
                self.assertEqual(part_cache[lid].offset, 12)
                self.assertLess(
                    float(
                        mx.max(
                            mx.abs(
                                part_cache[lid].keys[:, :, :12, :]
                                - full_cache[lid].keys[:, :, :12, :]
                            )
                        ).item()
                    ),
                    1e-6,
                )

            # Full overlap returns 0-token no-op.
            _, _, _, cov_sum = hydrate_omlx_prompt_cache(
                model, prompt_ids, prep, prompt_cache=part_cache, page_cache=cache
            )
            self.assertTrue(cov_sum.extra_metadata["already_covered"])
            self.assertEqual(cov_sum.n_tokens, 0)

            # 2. Concurrent scheduling (I5) + salted block_aware_cache isolation (I4).
            (tp / "gqa0.mkkv").write_bytes(blob)
            prep_a = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="gqa0.mkkv", pos_offset=0, tenant_id="tenant-a"
                ),
                allowed_dir=tp,
                model=model,
                model_key="llama-gqa",
                num_prompt_tokens=8,
                page_cache=cache,
            )
            prep_b = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="gqa0.mkkv", pos_offset=0, tenant_id="tenant-b"
                ),
                allowed_dir=tp,
                model=model,
                model_key="llama-gqa",
                num_prompt_tokens=8,
                page_cache=cache,
            )
            self.assertNotEqual(prep_a.cache_salt, prep_b.cache_salt)

            class _FakeTok:
                eos_token_id = 127
                eos_token_ids = {127}

                def encode(self, text: str) -> list[int]:
                    return [1, 2, 3, 4, 5, 6, 7, 8]

                def decode(self, ids: list[int]) -> str:
                    return "ok"

            sched_cfg = SchedulerConfig(
                max_num_seqs=4,
                paged_cache_block_size=4,
                initial_cache_blocks=32,
                chunked_prefill=False,
                decode_fairness=False,
                model_name="llama-gqa-conc",
            )
            scheduler = Scheduler(model, _FakeTok(), sched_cfg)
            try:
                # Two pure-GQA MongrelKV requests co-admit in the SAME step (no blanket concurrency=1)!
                mk1 = Request(
                    request_id="mk-conc-1",
                    prompt=[1, 2, 3, 4, 5, 6, 7, 8],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                    mongrel_kv=prep_a,
                    mongrel_kv_cache_salt=prep_a.cache_salt,
                )
                mk2 = Request(
                    request_id="mk-conc-2",
                    prompt=[9, 10, 11, 12, 13, 14, 15, 16],
                    sampling_params=SamplingParams(max_tokens=4, temperature=0.0),
                    mongrel_kv=prep_b,
                    mongrel_kv_cache_salt=prep_b.cache_salt,
                )
                scheduler.add_request(mk1)
                scheduler.add_request(mk2)
                scheduler.step()
                self.assertIn("mk-conc-1", scheduler.running)
                self.assertIn("mk-conc-2", scheduler.running)
                self.assertEqual(len(scheduler.running), 2)

                # Standard request ALSO co-runs concurrently while pure-GQA MongrelKV is running!
                std_co = Request(
                    request_id="std-co",
                    prompt=[1, 2, 3, 4, 5, 6, 7, 8],
                    sampling_params=SamplingParams(max_tokens=3, temperature=0.0),
                )
                scheduler.add_request(std_co)
                scheduler.step()
                self.assertIn("std-co", scheduler.running)
                self.assertGreaterEqual(len(scheduler.running), 2)

                # Drain all requests so mk-conc-1's salted blocks are stored.
                for _ in range(20):
                    if (
                        not scheduler.running
                        and not scheduler.waiting
                        and not scheduler._pending_async_removes
                    ):
                        break
                    scheduler.step()

                # Salted block_aware_cache isolation: tenant-a hits, tenant-b & unsalted miss!
                if scheduler.block_aware_cache is not None:
                    mk_hit = Request(
                        request_id="mk-hit-a",
                        prompt=[1, 2, 3, 4, 5, 6, 7, 8],
                        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                        mongrel_kv=prep_a,
                        mongrel_kv_cache_salt=prep_a.cache_salt,
                    )
                    mk_cross = Request(
                        request_id="mk-cross-b",
                        prompt=[1, 2, 3, 4, 5, 6, 7, 8],
                        sampling_params=SamplingParams(max_tokens=1, temperature=0.0),
                        mongrel_kv=prep_b,
                        mongrel_kv_cache_salt=prep_b.cache_salt,
                    )
                    self.assertIn(prep_a.cache_salt, mk_hit.vlm_extra_keys_for_cache)
                    bt_a, _ = scheduler.block_aware_cache.fetch_cache(
                        "probe-a",
                        scheduler._mongrel_kv_cache_tokens(mk_hit),
                        extra_keys=mk_hit.vlm_extra_keys_for_cache,
                        record_stats=False,
                    )
                    bt_b, _ = scheduler.block_aware_cache.fetch_cache(
                        "probe-b",
                        scheduler._mongrel_kv_cache_tokens(mk_cross),
                        extra_keys=mk_cross.vlm_extra_keys_for_cache,
                        record_stats=False,
                    )
                    self.assertIsNotNone(bt_a)
                    self.assertGreater(bt_a.num_tokens, 0)
                    self.assertTrue(bt_b is None or bt_b.num_tokens == 0)
            finally:
                scheduler.shutdown()

    def test_wave3_i6_i7_f2_f7_single_read_cache_gpu_dequant_warmup_and_rollback(
        self,
    ) -> None:
        """I6/I7/F2/F7/Issue 11: single scope_id=8 read, zero-dequant metadata, TOCTOU cache, no trailing eval, warmup, F2 rollback."""
        from unittest import mock

        import mongrelkv as canonical_mk
        from mlx_lm.models import llama as llama_mod

        # Startup warmup idempotency (Issue 11).
        w1 = omlx_mk.warmup_mongrelkv_mlx(force=True)
        self.assertTrue(w1["warmed"])
        w2 = omlx_mk.warmup_mongrelkv_mlx()
        self.assertFalse(w2["warmed"])
        self.assertTrue(w2["already_warmed"])

        cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(cfg)
        rng = np.random.default_rng(91)
        lmap = {
            lid: (
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.5,
                rng.standard_normal((4, 2, 32)).astype(np.float32) * 0.5,
            )
            for lid in (0, 1)
        }
        blob = encode_mkkv_v2(
            scope="generic_global",
            n_tokens=4,
            layers_kv=lmap,
            layer_quants={0: KvQuantKind.INT4_G32, 1: KvQuantKind.INT8_G32},
            n_kv_heads=2,
        )

        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            p = tp / "s8.mkkv"
            p.write_bytes(blob)

            # 1. Single disk read for scope_id=8 (no double read on Unknown scope_id 8!).
            orig_read_leaf = canonical_mk.security._read_confined_leaf
            leaf_reads = 0

            def _count_leaf(dir_fd, leaf, *args, **kwargs):
                nonlocal leaf_reads
                if leaf == "s8.mkkv":
                    leaf_reads += 1
                return orig_read_leaf(dir_fd, leaf, *args, **kwargs)

            with mock.patch.object(
                canonical_mk.security, "_read_confined_leaf", side_effect=_count_leaf
            ):
                loaded = omlx_mk._load_mongrelkv_page_compat("s8.mkkv", allowed_dir=tp)
            self.assertEqual(leaf_reads, 1)
            self.assertEqual(loaded.page.scope, "generic_global")

            # 2. Zero CPU FP32 dequant during prepare + GPU dequant + hydrated MLX cache + NO trailing _eval_cache_arrays (F7).
            cache = omlx_mk.MongrelKVPageCache()
            self.assertFalse(cache.immutable_page_cache)
            with (
                mock.patch.object(
                    canonical_mk.mkkv,
                    "dequantize_mkkv_tensor",
                    side_effect=AssertionError("must not CPU-dequant MKKV"),
                ),
                mock.patch.object(
                    omlx_mk,
                    "_eval_cache_arrays",
                    side_effect=AssertionError("must not run redundant trailing _eval_cache_arrays"),
                ),
            ):
                prep1 = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="s8.mkkv"),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-gpu",
                    page_cache=cache,
                )
                self.assertEqual(cache.stats["digest_misses"], 1)
                self.assertEqual(cache.stats["stat_fast_path_misses"], 1)
                pc1, _, _, _ = hydrate_omlx_prompt_cache(
                    model, [1, 2, 3], prep1, page_cache=cache
                )
                self.assertEqual(cache.stats["hydrated_misses"], 1)
                # Second call hits TOCTOU-safe stat-verified hydrated-first fast path
                # AND hydrated MLX cache (skipping full-file read & SHA-256 re-hash)!
                prep2 = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="s8.mkkv"),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-gpu",
                    page_cache=cache,
                )
                self.assertEqual(cache.stats["stat_fast_path_hits"], 1)
                self.assertEqual(cache.stats["digest_hits"], 0)
                self.assertIsNone(prep2.raw_blob)
                pc2, _, _, _ = hydrate_omlx_prompt_cache(
                    model, [1, 2, 3], prep2, page_cache=cache
                )
                self.assertEqual(cache.stats["hydrated_hits"], 1)

            # Verify GPU dequant matches CPU reference exactly.
            ref_page = parse_mkkv(blob)
            for layer in ref_page.layers:
                got_k = np.asarray(pc1[layer.layer_id].keys[0, :, :4, :].astype(mx.float32))
                got_v = np.asarray(pc2[layer.layer_id].values[0, :, :4, :].astype(mx.float32))
                np.testing.assert_allclose(
                    got_k, np.transpose(layer.k, (1, 0, 2)), atol=1e-5
                )
                np.testing.assert_allclose(
                    got_v, np.transpose(layer.v, (1, 0, 2)), atol=1e-5
                )

            # 3. TOCTOU safety: tampering file on disk immediately rejects under default immutable_page_cache=False.
            import time as _time

            _time.sleep(0.02)
            bad = bytearray(blob)
            bad[-1] ^= 0xFF
            p.write_bytes(bytes(bad))
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        page="s8.mkkv", expected_sha256=compute_sha256_hex(blob)
                    ),
                    allowed_dir=tp,
                    model=model,
                    model_key="llama-gpu",
                    page_cache=cache,
                )

        # 4. F2 defensive per-entry rollback: failure restoring entry 0 still scrubs entry 1.
        class _BadRollbackKV:
            def __init__(self):
                self._fail = True
                self.values = "dirty_v"
                self.offset = 99

            @property
            def keys(self):
                return "dirty_k"

            @keys.setter
            def keys(self, val):
                if self._fail:
                    self._fail = False
                    raise RuntimeError("boom on entry 0")

        c0 = _BadRollbackKV()
        c1 = KVCache()
        c1.keys = mx.zeros((1, 2, 4, 32))
        c1.values = mx.zeros((1, 2, 4, 32))
        c1.offset = 4
        omlx_mk._rollback_kv_entries(
            [(c0, None, None, 0, None), (c1, None, None, 0, None)]
        )
        self.assertIsNone(c1.keys)
        self.assertIsNone(c1.values)
        self.assertEqual(c1.offset, 0)

    def test_vlm_gemma4_end_to_end_engine_cache_dtype_and_chunked_prefill(
        self,
    ) -> None:
        """Regression test for VLMModelAdapter + VLMBatchedEngine Gemma-4 MongrelKV path.

        Covers:
        - VLMBatchedEngine.generate / stream_generate / chat / stream_chat forwarding mongrel_kv
        - mlx_vlm.models.cache KVCache / RotatingKVCache recognition during hydration & extraction
        - VLMModelAdapter + 4-bit quantized bfloat16 dtype inference (never falling back to fp32)
        - End-to-end Scheduler + BatchGenerator (normal + chunked prefill) token-exact parity
        - In-RAM hydrated cache reuse and cold-request isolation
        - MONGRELKV_MAX_BLOB_BYTES exact-minimum hint from MongrelKVPageCache._read_page_bundle
        """
        import asyncio
        from unittest import mock

        from mlx_vlm.models.gemma4 import Model as VlmGemma4Model
        from mlx_vlm.models.gemma4.config import ModelConfig, TextConfig, VisionConfig

        from omlx.engine.vlm import VLMBatchedEngine, _VLMPreparedPrompt
        from omlx.engine_core import AsyncEngineCore, EngineConfig
        from omlx.models.vlm import VLMModelAdapter

        mx.random.seed(42)
        layer_types = [
            "full_attention" if i in (2, 5) else "sliding_attention" for i in range(6)
        ]
        tcfg = TextConfig(
            hidden_size=64,
            num_hidden_layers=6,
            intermediate_size=64,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            num_kv_shared_layers=0,
            hidden_size_per_layer_input=0,
            vocab_size=64,
            sliding_window=16,
            sliding_window_pattern=3,
            layer_types=layer_types,
            attention_k_eq_v=True,
            use_double_wide_mlp=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "rope_type": "proportional",
                },
            },
        )
        vcfg = VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=16,
        )
        mcfg = ModelConfig(
            text_config=tcfg, vision_config=vcfg, hidden_size=64, vocab_size=64
        )
        vlm_model = VlmGemma4Model(mcfg)
        nn.quantize(vlm_model.language_model, group_size=32, bits=4)
        vlm_model.language_model.set_dtype(mx.bfloat16)
        adapter = VLMModelAdapter(vlm_model)

        # 1. Dtype inference must see bfloat16 through VLMModelAdapter + QuantizedEmbedding.
        self.assertEqual(omlx_mk._infer_model_dtype(adapter), mx.bfloat16)
        self.assertEqual(omlx_mk._infer_model_dtype_name_pure(adapter), "bfloat16")

        doc_tokens = [2] + list(range(10, 29))  # 20 tokens > sliding_window=16
        query_tokens = [2, 30, 31, 32, 33]

        # 2. Live extraction must accept mlx_vlm.models.cache KVCache instances.
        doc_cache = adapter.make_cache()
        _ = adapter(mx.array([doc_tokens], dtype=mx.int32), cache=doc_cache)
        mx.eval([c.state for c in doc_cache])
        blob = omlx_mk.extract_omlx_mkkv_page(
            adapter,
            doc_cache,
            version=2,
            scope="generic_global",
            quant=KvQuantKind.BF16,
            last_layer_q8=False,
        )

        # Build direct hydrated reference vs cold (no-page) greedy continuations.
        ref_cache = adapter.make_cache()
        for lid in (2, 5):
            off = doc_cache[lid].offset
            ref_cache[lid].update_and_fetch(
                doc_cache[lid].keys[:, :, :off, :],
                doc_cache[lid].values[:, :, :off, :],
            )
        ref_logits = adapter(mx.array([query_tokens], dtype=mx.int32), cache=ref_cache)
        ref_toks = [int(mx.argmax(ref_logits[0, -1, :]).item())]
        for _ in range(3):
            lg = adapter(mx.array([[ref_toks[-1]]], dtype=mx.int32), cache=ref_cache)
            ref_toks.append(int(mx.argmax(lg[0, -1, :]).item()))

        cold_cache = adapter.make_cache()
        cold_logits = adapter(
            mx.array([query_tokens], dtype=mx.int32), cache=cold_cache
        )
        cold_toks = [int(mx.argmax(cold_logits[0, -1, :]).item())]
        for _ in range(3):
            lg = adapter(mx.array([[cold_toks[-1]]], dtype=mx.int32), cache=cold_cache)
            cold_toks.append(int(mx.argmax(lg[0, -1, :]).item()))
        self.assertNotEqual(
            ref_toks,
            cold_toks,
            "Test setup requires hydrated memory to change model output",
        )
        ref_str = " ".join(str(t) for t in ref_toks)
        cold_str = " ".join(str(t) for t in cold_toks)

        class _DummyTok:
            eos_token_ids = {63}
            eos_token_id = 63

            def encode(self, s, add_special_tokens=True):
                return [int(x) for x in str(s).split() if x.isdigit()] or [2]

            def decode(self, ids):
                return " ".join(str(x) for x in ids)

            @property
            def detokenizer(self):
                class _Detok:
                    def __init__(self):
                        self.toks: list[int] = []
                        self._last = ""

                    def reset(self):
                        self.toks = []
                        self._last = ""

                    def add_token(self, t):
                        self.toks.append(t)
                        self._last = f"{t} "

                    def finalize(self):
                        self._last = ""

                    @property
                    def last_segment(self):
                        return self._last

                    @property
                    def text(self):
                        return " ".join(str(x) for x in self.toks)

                return _Detok()

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "doc.mkkv").write_bytes(blob)
            pcache = omlx_mk.MongrelKVPageCache()

            # 3. Verify exact-minimum MONGRELKV_MAX_BLOB_BYTES override hint in _read_page_bundle.
            with mock.patch.dict(os.environ, {"MONGRELKV_MAX_BLOB_BYTES": "128"}):
                with self.assertRaises(InvalidRequestError) as cm:
                    prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(page="doc.mkkv", pos_offset=0),
                        allowed_dir=pdir,
                        model=adapter,
                        model_key="gemma4-vlm-e2e",
                        num_prompt_tokens=len(query_tokens),
                        page_cache=pcache,
                    )
                self.assertIn(f"at least {len(blob)}", str(cm.exception))

            prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="doc.mkkv", pos_offset=0),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-vlm-e2e",
                num_prompt_tokens=len(query_tokens),
                page_cache=pcache,
            )

            # 4. Hydration on mlx_vlm caches preserves bfloat16 & tracks/guards SWA layers.
            pc0, rem0, cached0, sum0 = hydrate_omlx_prompt_cache(
                adapter, query_tokens, prep, page_cache=pcache
            )
            self.assertEqual(rem0, query_tokens)
            self.assertEqual(cached0, len(doc_tokens))
            self.assertEqual(sum0.populated_layers, (2, 5))
            self.assertEqual(sum0.untouched_swa_layers, (0, 1, 3, 4))
            self.assertEqual(pc0[2].keys.dtype, mx.bfloat16)
            self.assertEqual(pc0[5].keys.dtype, mx.bfloat16)
            self.assertEqual(pc0[0].offset, 0)
            self.assertIsNone(pc0[0].keys)

            # Dirty mlx_vlm RotatingKVCache must fail closed at pos_offset=0.
            dirty_cache = adapter.make_cache()
            dirty_cache[0].update_and_fetch(
                mx.zeros((1, 2, 1, 32), dtype=mx.bfloat16),
                mx.zeros((1, 2, 1, 32), dtype=mx.bfloat16),
            )
            with self.assertRaises(MongrelKVCompatibilityError):
                hydrate_omlx_prompt_cache(
                    adapter,
                    query_tokens,
                    prep,
                    prompt_cache=dirty_cache,
                    page_cache=pcache,
                )

            # Expired mlx_vlm RotatingKVCache must be reset at pos_offset>0 when n_tokens >= max_size.
            prep_off = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="doc.mkkv", pos_offset=2),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-vlm-e2e",
                num_prompt_tokens=len(query_tokens),
                page_cache=pcache,
            )
            pc_off, rem_off, cached_off, _ = hydrate_omlx_prompt_cache(
                adapter, query_tokens, prep_off, page_cache=pcache
            )
            self.assertEqual(rem_off, query_tokens[2:])
            self.assertEqual(cached_off, 2 + len(doc_tokens))
            self.assertEqual(pc_off[0].offset, 0)
            self.assertIsNone(pc_off[0].keys)
            self.assertEqual(pc_off[2].offset, 2 + len(doc_tokens))

            # 5. Full VLMBatchedEngine (generate, stream_generate, chat, stream_chat) + chunked prefill.
            async def _run_engine_checks(
                *, chunked_prefill: bool, prefill_step_size: int
            ) -> None:
                eng = VLMBatchedEngine("gemma4-vlm-test", enable_thinking=False)
                eng._loaded = True
                eng._vlm_model = vlm_model
                eng._adapter = adapter
                eng._tokenizer = _DummyTok()
                eng._diffusion_family = None
                eng._model_type = "gemma4"
                eng._engine = AsyncEngineCore(
                    model=adapter,
                    tokenizer=_DummyTok(),
                    config=EngineConfig(
                        model_name="gemma4-vlm-test",
                        scheduler_config=SchedulerConfig(
                            max_num_seqs=2,
                            prefill_step_size=prefill_step_size,
                            chunked_prefill=chunked_prefill,
                            paged_ssd_cache_dir=None,
                        ),
                    ),
                )
                await eng._engine.engine.start()
                try:
                    # Non-streaming generate()
                    g1 = await eng.generate(
                        prompt=list(query_tokens),
                        max_tokens=4,
                        temperature=0.0,
                        mongrel_kv=prep,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(g1.text.strip(), ref_str)
                    self.assertEqual(g1.cached_tokens, len(doc_tokens))
                    hits_after_g1 = pcache.stats["hydrated_hits"]

                    # Streaming stream_generate() — must also hit hydrated cache
                    s_last = None
                    async for chunk in eng.stream_generate(
                        prompt=list(query_tokens),
                        max_tokens=4,
                        temperature=0.0,
                        mongrel_kv=prep,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    ):
                        s_last = chunk
                    self.assertIsNotNone(s_last)
                    self.assertEqual(s_last.text.strip(), ref_str)
                    self.assertEqual(s_last.cached_tokens, len(doc_tokens))
                    self.assertGreater(pcache.stats["hydrated_hits"], hits_after_g1)

                    # Chat & stream_chat with prepared text-only prompt
                    prepared_prompt = _VLMPreparedPrompt(
                        prompt="query", token_ids=list(query_tokens)
                    )
                    c1 = await eng.chat(
                        messages=[{"role": "user", "content": "query"}],
                        max_tokens=4,
                        temperature=0.0,
                        _prepared_prompt=prepared_prompt,
                        mongrel_kv=prep,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(c1.text.strip(), ref_str)
                    self.assertEqual(c1.cached_tokens, len(doc_tokens))

                    sc_last = None
                    async for chunk in eng.stream_chat(
                        messages=[{"role": "user", "content": "query"}],
                        max_tokens=4,
                        temperature=0.0,
                        _prepared_prompt=prepared_prompt,
                        mongrel_kv=prep,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    ):
                        sc_last = chunk
                    self.assertIsNotNone(sc_last)
                    self.assertEqual(sc_last.text.strip(), ref_str)
                    self.assertEqual(sc_last.cached_tokens, len(doc_tokens))

                    # Cold follow-up request must not see injected memory
                    cold_out = await eng.generate(
                        prompt=list(query_tokens),
                        max_tokens=4,
                        temperature=0.0,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(cold_out.text.strip(), cold_str)
                    self.assertEqual(cold_out.cached_tokens, 0)
                finally:
                    await eng._engine.stop()

            asyncio.run(_run_engine_checks(chunked_prefill=False, prefill_step_size=64))
            asyncio.run(_run_engine_checks(chunked_prefill=True, prefill_step_size=2))

            # 6. Diffusion VLM guard rejects mongrel_kv fail-closed.
            diff_eng = VLMBatchedEngine("diff-test", enable_thinking=False)
            diff_eng._diffusion_family = "block"
            with self.assertRaises(InvalidRequestError):
                diff_eng._validate_diffusion_request(kwargs={"mongrel_kv": prep})

    def test_feature1_multipage_composition_vlm_batched_and_fail_closed(self) -> None:
        """Feature 1: multi-page composition on VLMBatchedEngine, BatchedEngine, and pure-GQA."""
        import asyncio

        from mlx_lm.models import llama as llama_mod
        from mlx_lm.models.cache import make_prompt_cache
        from mlx_vlm.models.gemma4 import Model as VlmGemma4Model
        from mlx_vlm.models.gemma4.config import ModelConfig, TextConfig, VisionConfig
        from pydantic import ValidationError as PydanticValidationError

        from omlx.api.shared_models import MAX_PAGES_PER_REQUEST, MongrelKVPageSpec
        from omlx.engine.batched import BatchedEngine
        from omlx.engine.vlm import VLMBatchedEngine, _VLMPreparedPrompt
        from omlx.engine_core import AsyncEngineCore, EngineConfig
        from omlx.models.vlm import VLMModelAdapter

        # 1. Schema validation & mutual-exclusion edge cases.
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions()
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(page="a.mkkv", pages=[MongrelKVPageSpec(page="b.mkkv")])
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(pages=[])
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(
                pages=[MongrelKVPageSpec(page=f"p{i}.mkkv") for i in range(MAX_PAGES_PER_REQUEST + 1)]
            )
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(
                pages=[MongrelKVPageSpec(page="a.mkkv")], pos_offset=0
            )
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(
                pages=[MongrelKVPageSpec(page="a.mkkv")], expected_sha256="0" * 64
            )
        with self.assertRaises(PydanticValidationError):
            MongrelKVPageSpec.model_validate({"page": "a.mkkv", "pos_offset": True})
        with self.assertRaises(PydanticValidationError):
            MongrelKVRequestOptions(
                pages=[
                    MongrelKVPageSpec(page="a.mkkv", pos_offset=10),
                    MongrelKVPageSpec(page="b.mkkv", pos_offset=5),
                ]
            )
        with self.assertRaises(InvalidRequestError):
            normalize_mongrel_kv_request(
                {"pages": [{"page": "a.mkkv"}, {"page": "b.mkkv"}]},
                mongrel_kv_page="a.mkkv",
            )

        # 2. Synthetic 4-bit bfloat16 mlx_vlm Gemma-4 model for VLMBatchedEngine + BatchedEngine.
        mx.random.seed(123)
        layer_types = [
            "full_attention" if i in (2, 5) else "sliding_attention" for i in range(6)
        ]
        tcfg = TextConfig(
            hidden_size=64,
            num_hidden_layers=6,
            intermediate_size=64,
            num_attention_heads=4,
            head_dim=32,
            global_head_dim=64,
            num_key_value_heads=2,
            num_global_key_value_heads=2,
            num_kv_shared_layers=0,
            hidden_size_per_layer_input=0,
            vocab_size=64,
            sliding_window=16,
            sliding_window_pattern=3,
            layer_types=layer_types,
            attention_k_eq_v=True,
            use_double_wide_mlp=False,
            rope_parameters={
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                "full_attention": {
                    "rope_theta": 1_000_000.0,
                    "partial_rotary_factor": 0.25,
                    "rope_type": "proportional",
                },
            },
        )
        vcfg = VisionConfig(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=16,
            global_head_dim=16,
        )
        vlm_model = VlmGemma4Model(
            ModelConfig(text_config=tcfg, vision_config=vcfg, hidden_size=64, vocab_size=64)
        )
        nn.quantize(vlm_model.language_model, group_size=32, bits=4)
        vlm_model.language_model.set_dtype(mx.bfloat16)
        adapter = VLMModelAdapter(vlm_model)

        base_tokens = [2, 5, 6, 7, 8, 9, 10, 11, 12, 13]  # N1 = 10
        proj_tokens = [2, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]  # N2 = 12
        alt_tokens = [2, 40, 41, 42, 43, 44, 45]  # N3 = 7
        query_tokens = [2, 50, 51, 52, 53]

        def _extract_bf16(toks: list[int]) -> tuple[bytes, list]:
            c = adapter.make_cache()
            _ = adapter(mx.array([toks], dtype=mx.int32), cache=c)
            mx.eval([x.state for x in c])
            b = omlx_mk.extract_omlx_mkkv_page(
                adapter,
                c,
                version=2,
                scope="generic_global",
                quant=KvQuantKind.BF16,
                last_layer_q8=False,
            )
            return b, c

        base_blob, base_cache = _extract_bf16(base_tokens)
        proj_blob, proj_cache = _extract_bf16(proj_tokens)
        alt_blob, _ = _extract_bf16(alt_tokens)

        # Build sequential reference cache: base_rules at [0..N1) + project_notes rebased to [N1..N1+N2).
        ref_cache = adapter.make_cache()
        for lid in (2, 5):
            k1 = base_cache[lid].keys[:, :, : len(base_tokens), :]
            v1 = base_cache[lid].values[:, :, : len(base_tokens), :]
            k2_thd = np.transpose(
                np.asarray(
                    proj_cache[lid].keys[:, :, : len(proj_tokens), :].astype(mx.float32)
                )[0],
                (1, 0, 2),
            )
            k2_rebased = rebase_partial_rope_keys(
                k2_thd,
                delta_pos=len(base_tokens),
                rope_dim=16,
                rope_base=1_000_000.0,
                rope_type="proportional",
            )
            k2_mx = mx.array(np.transpose(k2_rebased, (1, 0, 2))[None, ...], dtype=mx.bfloat16)
            v2_mx = proj_cache[lid].values[:, :, : len(proj_tokens), :]
            ref_cache[lid].update_and_fetch(
                mx.concatenate([k1, k2_mx], axis=2),
                mx.concatenate([v1, v2_mx], axis=2),
            )
        ref_lg = adapter(mx.array([query_tokens], dtype=mx.int32), cache=ref_cache)
        ref_toks = [int(mx.argmax(ref_lg[0, -1, :]).item())]
        for _ in range(3):
            lg = adapter(mx.array([[ref_toks[-1]]], dtype=mx.int32), cache=ref_cache)
            ref_toks.append(int(mx.argmax(lg[0, -1, :]).item()))
        ref_str = " ".join(str(t) for t in ref_toks)

        class _DummyTok:
            eos_token_ids = {63}
            eos_token_id = 63

            def encode(self, s, add_special_tokens=True):
                return [int(x) for x in str(s).split() if x.isdigit()] or [2]

            def decode(self, ids):
                return " ".join(str(x) for x in ids)

            @property
            def detokenizer(self):
                class _Detok:
                    def __init__(self):
                        self.toks: list[int] = []
                        self._last = ""

                    def reset(self):
                        self.toks = []
                        self._last = ""

                    def add_token(self, t):
                        self.toks.append(t)
                        self._last = f"{t} "

                    def finalize(self):
                        self._last = ""

                    @property
                    def last_segment(self):
                        return self._last

                    @property
                    def text(self):
                        return " ".join(str(x) for x in self.toks)

                return _Detok()

        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / "base_rules.mkkv").write_bytes(base_blob)
            (pdir / "project_notes.mkkv").write_bytes(proj_blob)
            (pdir / "alt_notes.mkkv").write_bytes(alt_blob)
            pcache = omlx_mk.MongrelKVPageCache()

            # Auto-chained offsets (0, N1) match explicit contiguous offsets (0, N1).
            prep_auto = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="base_rules.mkkv", pos_offset=0),
                        MongrelKVPageSpec(page="project_notes.mkkv"),
                    ]
                ),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-multi",
                num_prompt_tokens=len(query_tokens),
                page_cache=pcache,
            )
            self.assertTrue(prep_auto.is_multi_page)
            self.assertEqual(
                [p.pos_offset for p in prep_auto.resolved_pages],
                [0, len(base_tokens)],
            )
            self.assertEqual(
                prep_auto.total_page_tokens, len(base_tokens) + len(proj_tokens)
            )

            prep_explicit = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="base_rules.mkkv", pos_offset=0),
                        MongrelKVPageSpec(
                            page="project_notes.mkkv", pos_offset=len(base_tokens)
                        ),
                    ]
                ),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-multi",
                num_prompt_tokens=len(query_tokens),
                page_cache=pcache,
            )
            self.assertEqual(prep_auto.cache_salt, prep_explicit.cache_salt)

            # Non-contiguous gapped pos_offset (> N1) MUST fail closed (MLX KVCache cannot represent gaps).
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="base_rules.mkkv", pos_offset=0),
                            MongrelKVPageSpec(
                                page="project_notes.mkkv", pos_offset=len(base_tokens) + 4
                            ),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=adapter,
                    model_key="gemma4-multi",
                    num_prompt_tokens=len(query_tokens),
                    page_cache=pcache,
                )

            # Overlapping offset (< N1) fails closed!
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="base_rules.mkkv", pos_offset=0),
                            MongrelKVPageSpec(
                                page="project_notes.mkkv", pos_offset=len(base_tokens) - 1
                            ),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=adapter,
                    model_key="gemma4-multi",
                    num_prompt_tokens=len(query_tokens),
                    page_cache=pcache,
                )

            # Combined max_decoded_bytes ceiling emits exact full-composition minimum hint!
            p0_decoded = omlx_mk._mkkv_page_decoded_fp32_bytes(parse_mkkv(base_blob, decode_tensors=False))
            p1_decoded = omlx_mk._mkkv_page_decoded_fp32_bytes(parse_mkkv(proj_blob, decode_tensors=False))
            total_decoded = p0_decoded + p1_decoded
            for cap in (total_decoded - 1, p0_decoded - 1):
                with self.assertRaises(InvalidRequestError) as cm:
                    prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(
                            pages=[
                                MongrelKVPageSpec(page="base_rules.mkkv"),
                                MongrelKVPageSpec(page="project_notes.mkkv"),
                            ]
                        ),
                        allowed_dir=pdir,
                        model=adapter,
                        model_key="gemma4-multi",
                        num_prompt_tokens=len(query_tokens),
                        page_cache=omlx_mk.MongrelKVPageCache(),
                        max_decoded_bytes=cap,
                    )
                self.assertIn(f"at least {total_decoded}", str(cm.exception))
            prep_exact_cap = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="base_rules.mkkv"),
                        MongrelKVPageSpec(page="project_notes.mkkv"),
                    ]
                ),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-multi",
                num_prompt_tokens=len(query_tokens),
                page_cache=omlx_mk.MongrelKVPageCache(),
                max_decoded_bytes=total_decoded,
            )
            self.assertEqual(prep_exact_cap.total_page_tokens, len(base_tokens) + len(proj_tokens))

            # Non-zero captured_token_origin=4 on page[1] yields delta_pos = N1 - 4.
            raw_o4 = b"proj-origin4"
            (pdir / "proj_orig4.raw").write_bytes(raw_o4)
            (pdir / "proj_orig4.mkkv").write_bytes(proj_blob)
            man_o4 = _make_canonical_manifest(
                raw_o4,
                proj_blob,
                payload_reference="proj_orig4.mkkv",
                captured_token_origin=4,
            )
            man_o4["principal_scope"] = [0, 0]
            man_o4["layer_set"] = [2, 5]
            man_o4["shape"] = [2, len(proj_tokens), 2]
            (pdir / "proj_orig4.manifest.json").write_text(json.dumps(man_o4), encoding="utf-8")
            prep_o4 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="base_rules.mkkv"),
                        MongrelKVPageSpec(page="proj_orig4.mkkv"),
                    ]
                ),
                allowed_dir=pdir,
                model=adapter,
                model_key="gemma4-multi",
                num_prompt_tokens=len(query_tokens),
                page_cache=pcache,
            )
            _, _, _, sum_o4 = hydrate_omlx_prompt_cache(
                adapter, query_tokens, prep_o4, page_cache=pcache
            )
            self.assertEqual(sum_o4.extra_metadata["page_deltas"], [0, len(base_tokens) - 4])
            # Composed cache_salt MUST incorporate captured_token_origin!
            self.assertNotEqual(prep_o4.cache_salt, prep_auto.cache_salt)
            # Cross-page distinct principal_scope ([1,1] vs [2,2] AND [0,0]/unscoped vs [2,2]) MUST fail closed!
            man_ps1 = dict(man_o4, principal_scope=[1, 1], captured_token_origin=0, payload_reference="proj_ps1.mkkv")
            (pdir / "proj_ps1.raw").write_bytes(raw_o4)
            (pdir / "proj_ps1.mkkv").write_bytes(proj_blob)
            (pdir / "proj_ps1.manifest.json").write_text(json.dumps(man_ps1), encoding="utf-8")
            man_ps2 = dict(man_o4, principal_scope=[2, 2], captured_token_origin=0, payload_reference="proj_ps2.mkkv")
            (pdir / "proj_ps2.raw").write_bytes(raw_o4)
            (pdir / "proj_ps2.mkkv").write_bytes(proj_blob)
            (pdir / "proj_ps2.manifest.json").write_text(json.dumps(man_ps2), encoding="utf-8")
            for pair in (
                ("proj_ps1.mkkv", "proj_ps2.mkkv"),
                ("base_rules.mkkv", "proj_ps2.mkkv"),
            ):
                with self.assertRaises(InvalidRequestError):
                    prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(
                            pages=[
                                MongrelKVPageSpec(page=pair[0]),
                                MongrelKVPageSpec(page=pair[1]),
                            ]
                        ),
                        allowed_dir=pdir,
                        model=adapter,
                        model_key="gemma4-multi",
                        num_prompt_tokens=len(query_tokens),
                        page_cache=pcache,
                    )

            # Fail closed on non-composable CHSP recurrent pages in multi-page composition!
            cmodel = _make_cascade_nemotron_model()
            chsp_blob = _capture_cascade_chsp(cmodel, [2, 3, 4], HybridRecurrentQuant.FP32)
            (pdir / "c1.chsp").write_bytes(chsp_blob)
            (pdir / "c2.chsp").write_bytes(chsp_blob)
            with self.assertRaises(InvalidRequestError) as cm_chsp:
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="c1.chsp"),
                            MongrelKVPageSpec(page="c2.chsp"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=cmodel,
                    model_key="cascade-multi",
                    num_prompt_tokens=4,
                    page_cache=pcache,
                )
            self.assertIn("recurrent", str(cm_chsp.exception).lower())

            # Fail closed on local SWA scope (fa_plus_22) in multi-page composition!
            bolt_model = _make_bolt_gemma4_model()
            swa_blob = encode_mkkv_v2(
                scope="fa_plus_22",
                n_tokens=2,
                layers_kv={
                    lid: (
                        np.zeros((2, 2, 64), dtype=np.float32),
                        np.zeros((2, 2, 64), dtype=np.float32),
                    )
                    for lid in (5, 11, 17, 22, 23)
                },
                layer_quants={lid: KvQuantKind.BF16 for lid in (5, 11, 17, 22, 23)},
            )
            (pdir / "swa1.mkkv").write_bytes(swa_blob)
            (pdir / "swa2.mkkv").write_bytes(swa_blob)
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="swa1.mkkv"),
                            MongrelKVPageSpec(page="swa2.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=bolt_model,
                    model_key="bolt-swa-multi",
                    num_prompt_tokens=4,
                    page_cache=pcache,
                )

            # Fail closed on mismatched base_fingerprint & system_prompt_sha256 across pages!
            fp_a = hashlib.sha256(b"fp-a").hexdigest()
            fp_b = hashlib.sha256(b"fp-b").hexdigest()
            for name, blob, vo, sys_s in (
                ("m_a.mkkv", base_blob, fp_a, compute_system_prompt_sha256("sys-a")),
                ("m_b_fp.mkkv", proj_blob, fp_b, compute_system_prompt_sha256("sys-a")),
                ("m_b_sys.mkkv", proj_blob, fp_a, compute_system_prompt_sha256("sys-b")),
            ):
                rb = f"raw-{name}".encode()
                stem = Path(name).stem
                (pdir / f"{stem}.raw").write_bytes(rb)
                (pdir / name).write_bytes(blob)
                man = _make_canonical_manifest(
                    rb,
                    blob,
                    payload_reference=name,
                    system_prompt_sha256=sys_s,
                    vo_basis_sha256=vo,
                )
                man["layer_set"] = [2, 5]
                man["shape"] = [2, parse_mkkv(blob, decode_tensors=False).n_tokens, 2]
                (pdir / f"{stem}.manifest.json").write_text(json.dumps(man), encoding="utf-8")

            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="m_a.mkkv"),
                            MongrelKVPageSpec(page="m_b_fp.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=adapter,
                    model_key="gemma4-multi",
                    effective_system_prompt="sys-a",
                    num_prompt_tokens=len(query_tokens),
                    page_cache=pcache,
                )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="m_a.mkkv"),
                            MongrelKVPageSpec(page="m_b_sys.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=adapter,
                    model_key="gemma4-multi",
                    effective_system_prompt="sys-a",
                    num_prompt_tokens=len(query_tokens),
                    page_cache=pcache,
                )
            # Mixed present/missing system_prompt_sha256 or model_fingerprint MUST fail closed!
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="m_a.mkkv"),
                            MongrelKVPageSpec(page="project_notes.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=adapter,
                    model_key="gemma4-multi",
                    effective_system_prompt="sys-a",
                    num_prompt_tokens=len(query_tokens),
                    page_cache=pcache,
                )
            # Stateless MKKV on a hybrid recurrent model (Cascade/Nemotron-H) MUST fail closed!
            c_mkkv_blob = encode_mkkv_v1(
                scope="generic_global",
                quant=KvQuantKind.BF16,
                n_tokens=2,
                layers_kv={
                    2: (
                        np.zeros((2, 2, 16), dtype=np.float32),
                        np.zeros((2, 2, 16), dtype=np.float32),
                    )
                },
                n_kv_heads=2,
            )
            (pdir / "c_mkkv.mkkv").write_bytes(c_mkkv_blob)
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="c_mkkv.mkkv"),
                    allowed_dir=pdir,
                    model=cmodel,
                    model_key="cascade-mkkv-reject",
                    num_prompt_tokens=4,
                    page_cache=pcache,
                )
            # Scheduler._mongrel_kv_page_tokens handles CHSP (no n_tokens) without AttributeError!
            c_prep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="c1.chsp"),
                allowed_dir=pdir,
                model=cmodel,
                model_key="cascade-chsp-toks",
                num_prompt_tokens=4,
                page_cache=pcache,
            )
            self.assertEqual(Scheduler._mongrel_kv_page_tokens(c_prep), 3)

            # 3. End-to-end VLMBatchedEngine AND BatchedEngine parity & cached_tokens == N1 + N2!
            async def _run_multipage_engines() -> None:
                # 3a. VLMBatchedEngine
                vlm_eng = VLMBatchedEngine("gemma4-vlm-multi", enable_thinking=False)
                vlm_eng._loaded = True
                vlm_eng._vlm_model = vlm_model
                vlm_eng._adapter = adapter
                vlm_eng._tokenizer = _DummyTok()
                vlm_eng._diffusion_family = None
                vlm_eng._model_type = "gemma4"
                vlm_eng._engine = AsyncEngineCore(
                    model=adapter,
                    tokenizer=_DummyTok(),
                    config=EngineConfig(
                        model_name="gemma4-vlm-multi",
                        scheduler_config=SchedulerConfig(
                            max_num_seqs=2,
                            prefill_step_size=64,
                            chunked_prefill=False,
                            paged_ssd_cache_dir=None,
                        ),
                    ),
                )
                await vlm_eng._engine.engine.start()
                try:
                    out_vlm = await vlm_eng.generate(
                        prompt=list(query_tokens),
                        max_tokens=4,
                        temperature=0.0,
                        mongrel_kv=prep_auto,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(out_vlm.text.strip(), ref_str)
                    self.assertEqual(
                        out_vlm.cached_tokens, len(base_tokens) + len(proj_tokens)
                    )

                    # Reuse base_rules.mkkv from hydrated_cache when composing with alt_notes.mkkv!
                    hits_before = pcache.stats["hydrated_hits"]
                    prep_alt = prepare_mongrelkv_injection(
                        MongrelKVRequestOptions(
                            pages=[
                                MongrelKVPageSpec(page="base_rules.mkkv"),
                                MongrelKVPageSpec(page="alt_notes.mkkv"),
                            ]
                        ),
                        allowed_dir=pdir,
                        model=adapter,
                        model_key="gemma4-multi",
                        num_prompt_tokens=len(query_tokens),
                        page_cache=pcache,
                    )
                    prep_prompt = _VLMPreparedPrompt(
                        prompt="query", token_ids=list(query_tokens)
                    )
                    out_alt = await vlm_eng.chat(
                        messages=[{"role": "user", "content": "query"}],
                        max_tokens=4,
                        temperature=0.0,
                        _prepared_prompt=prep_prompt,
                        mongrel_kv=prep_alt,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(
                        out_alt.cached_tokens, len(base_tokens) + len(alt_tokens)
                    )
                    self.assertGreater(pcache.stats["hydrated_hits"], hits_before)
                finally:
                    await vlm_eng._engine.stop()

                # 3b. BatchedEngine on gemma4 language_model (same weights & reference output)
                batched_eng = BatchedEngine("gemma4-batched-multi", enable_thinking=False)
                batched_eng._loaded = True
                batched_eng._model = adapter
                batched_eng._tokenizer = _DummyTok()
                batched_eng._model_type = "gemma4"
                batched_eng._engine = AsyncEngineCore(
                    model=adapter,
                    tokenizer=_DummyTok(),
                    config=EngineConfig(
                        model_name="gemma4-batched-multi",
                        scheduler_config=SchedulerConfig(
                            max_num_seqs=2,
                            prefill_step_size=64,
                            chunked_prefill=False,
                            paged_ssd_cache_dir=None,
                        ),
                    ),
                )
                await batched_eng._engine.engine.start()
                try:
                    out_batched = await batched_eng.generate(
                        prompt=list(query_tokens),
                        max_tokens=4,
                        temperature=0.0,
                        mongrel_kv=prep_explicit,
                        bypass_prefix_cache=True,
                        skip_cache_store=True,
                    )
                    self.assertEqual(out_batched.text.strip(), ref_str)
                    self.assertEqual(
                        out_batched.cached_tokens, len(base_tokens) + len(proj_tokens)
                    )
                finally:
                    await batched_eng._engine.stop()

            asyncio.run(_run_multipage_engines())

            # 4. Pure-GQA multi-page composition supports is_pure_gqa=True and exact cached_tokens.
            mx.random.seed(55)
            lcfg = llama_mod.ModelArgs(
                model_type="llama",
                hidden_size=64,
                num_hidden_layers=2,
                intermediate_size=128,
                num_attention_heads=4,
                rms_norm_eps=1e-5,
                vocab_size=128,
                head_dim=32,
                num_key_value_heads=2,
            )
            lmodel = llama_mod.Model(lcfg)
            lc1 = make_prompt_cache(lmodel)
            _ = lmodel(mx.array([[1, 2, 3, 4]], dtype=mx.int32), cache=lc1)
            mx.eval([c.state for c in lc1])
            lc2 = make_prompt_cache(lmodel)
            _ = lmodel(mx.array([[5, 6, 7, 8, 9]], dtype=mx.int32), cache=lc2)
            mx.eval([c.state for c in lc2])
            (pdir / "l1.mkkv").write_bytes(
                omlx_mk.extract_omlx_mkkv_page(
                    lmodel, lc1, version=2, scope="generic_global", quant=KvQuantKind.BF16, last_layer_q8=False
                )
            )
            (pdir / "l2.mkkv").write_bytes(
                omlx_mk.extract_omlx_mkkv_page(
                    lmodel, lc2, version=2, scope="generic_global", quant=KvQuantKind.BF16, last_layer_q8=False
                )
            )
            lprep = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[MongrelKVPageSpec(page="l1.mkkv"), MongrelKVPageSpec(page="l2.mkkv")]
                ),
                allowed_dir=pdir,
                model=lmodel,
                model_key="llama-multi",
                num_prompt_tokens=4,
                page_cache=pcache,
            )
            self.assertTrue(lprep.is_pure_gqa)
            self.assertEqual(lprep.total_page_tokens, 9)
            lhc, lrem, lcached, _ = hydrate_omlx_prompt_cache(
                lmodel, [10, 11, 12, 13], lprep, page_cache=pcache
            )
            self.assertEqual(lrem, [10, 11, 12, 13])
            self.assertEqual(lcached, 9)
            self.assertEqual(lhc[0].offset, 9)
            self.assertEqual(lhc[1].offset, 9)

    def test_feature2_model_alias_profiles_and_x_mongrel_kv_page_header(self) -> None:
        """Feature 2: --mongrel-kv-profiles virtual aliases and X-Mongrel-KV-Page header."""
        import sys
        from unittest import mock

        from fastapi import HTTPException

        model = _make_bolt_gemma4_model()
        blob_rules = _capture_bolt_mkkv_v2(model, [10, 11, 12])  # N1 = 3
        blob_proj = _capture_bolt_mkkv_v2(model, [20, 21, 22, 23])  # N2 = 4

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            page_dir = root / "pages"
            model_dir = root / "model_dir"
            page_dir.mkdir()
            model_dir.mkdir()
            (root / "outside.mkkv").write_bytes(blob_rules)

            sys_prompt = "You are a specialist video agent."
            sys_sha = compute_system_prompt_sha256(sys_prompt)
            good_vo = hashlib.sha256(b"alias-vo-good").hexdigest()
            bad_vo = hashlib.sha256(b"alias-vo-bad").hexdigest()
            hmac_key = b"alias-hmac-secret"

            (model_dir / BASE_FINGERPRINT_FILENAME).write_text(
                json.dumps(
                    {
                        "schema": BASE_FINGERPRINT_SCHEMA_V2,
                        "vo_basis_sha256": good_vo,
                        "is_oscar_rv_folded": False,
                    }
                ),
                encoding="utf-8",
            )

            def _write_bundle(
                stem: str,
                blob: bytes,
                *,
                vo: str = good_vo,
                sys_s: str | None = sys_sha,
                key: bytes | None = hmac_key,
            ) -> None:
                raw_b = f"raw-{stem}".encode()
                (page_dir / f"{stem}.raw").write_bytes(raw_b)
                (page_dir / f"{stem}.mkkv").write_bytes(blob)
                man = _make_canonical_manifest(
                    raw_b,
                    blob,
                    payload_reference=f"{stem}.mkkv",
                    system_prompt_sha256=sys_s,
                    vo_basis_sha256=vo,
                    is_oscar_rv_folded=False,
                    hmac_key=None,
                )
                man["shape"] = [4, parse_mkkv(blob, decode_tensors=False).n_tokens, 2]
                if key is not None:
                    man["manifest_hmac_hex"] = sign_manifest_hmac(man, key)
                (page_dir / f"{stem}.manifest.json").write_text(
                    json.dumps(man), encoding="utf-8"
                )

            _write_bundle("video_rules", blob_rules)
            _write_bundle("project_bg", blob_proj)
            _write_bundle("comp_rules", blob_rules, sys_s=None)
            _write_bundle("bad_vo", blob_rules, vo=bad_vo)
            (page_dir / "corrupt.mkkv").write_bytes(b"NOT_A_VALID_MKKV_BLOB")
            (page_dir / "sym_rules.mkkv").symlink_to(page_dir / "video_rules.mkkv")

            profiles_path = root / "profiles.json"
            profiles_doc = {
                "gemma-video-agent": {
                    "model": "bolt",
                    "pages": [
                        {"page": "video_rules.mkkv"},
                        {"page": "project_bg.mkkv"},
                    ],
                    "disable_thinking": True,
                },
                "gemma-comp-agent": {
                    "model": "bolt",
                    "page": "comp_rules.mkkv",
                    "disable_thinking": True,
                },
                "ghost-agent": {
                    "model": "nonexistent-model",
                    "page": "comp_rules.mkkv",
                },
                "bolt": {
                    "model": "bolt",
                    "page": "comp_rules.mkkv",
                },
            }
            profiles_path.write_text(json.dumps(profiles_doc), encoding="utf-8")

            # 1. CLI & settings validation for --mongrel-kv-profiles.
            captured_args = []
            with (
                mock.patch.object(
                    omlx_cli, "serve_command", side_effect=lambda a: captured_args.append(a)
                ),
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "omlx",
                        "serve",
                        "--enable-mongrel-kv-dir",
                        str(page_dir),
                        "--mongrel-kv-profiles",
                        str(profiles_path),
                    ],
                ),
            ):
                omlx_cli.main()
            cli_args = captured_args[-1]
            self.assertEqual(cli_args.mongrel_kv_profiles, str(profiles_path))
            self.assertTrue(_has_cli_overrides(cli_args))

            settings = GlobalSettings(base_path=root / "omlx_home")
            settings._apply_cli_overrides(cli_args)
            self.assertEqual(settings.cache.mongrel_kv_profiles, str(profiles_path))
            self.assertEqual(settings.validate(), [])
            dumped = settings.cache.to_dict()
            self.assertEqual(dumped["mongrel_kv_profiles"], str(profiles_path))
            self.assertEqual(
                type(settings.cache).from_dict(dumped).mongrel_kv_profiles,
                str(profiles_path),
            )
            # Fail closed if mongrel_kv_dir is missing when mongrel_kv_profiles is set.
            settings.cache.mongrel_kv_dir = None
            self.assertTrue(any("mongrel_kv_profiles" in e for e in settings.validate()))

            # 2. load_mongrel_kv_profiles fail-closed checks.
            loaded_profiles = omlx_mk.load_mongrel_kv_profiles(
                profiles_path, allowed_dir=page_dir, hmac_key=hmac_key
            )
            self.assertIn("gemma-video-agent", loaded_profiles)
            self.assertEqual(len(loaded_profiles["gemma-video-agent"].mongrel_kv.resolved_page_specs()), 2)

            with self.assertRaises(ValueError):
                omlx_mk.load_mongrel_kv_profiles(profiles_path, allowed_dir=None)
            with self.assertRaises(ValueError):
                omlx_mk.load_mongrel_kv_profiles(
                    profiles_path, allowed_dir=page_dir, hmac_key=b"wrong-hmac"
                )

            bad_profiles_cases = [
                {},  # empty
                {"a": {"model": "bolt", "page": "missing.mkkv"}},
                {"a": {"model": "bolt", "page": "corrupt.mkkv"}},
                {"a": {"model": "bolt", "page": "sym_rules.mkkv"}},
                {"a": {"model": "bolt", "page": "../outside.mkkv"}},
                {"a": {"model": "bolt", "page": "video_rules.mkkv", "unknown_field": 1}},
                {"a": {"model": "bolt", "page": "video_rules.mkkv", "disable_thinking": "yes"}},
                {
                    "a": {
                        "model": "bolt",
                        "pages": [
                            {"page": "video_rules.mkkv", "pos_offset": 0},
                            {"page": "project_bg.mkkv", "pos_offset": 1},
                        ],
                    }
                },
            ]
            for idx, bad_doc in enumerate(bad_profiles_cases):
                bp = root / f"bad_prof_{idx}.json"
                bp.write_text(json.dumps(bad_doc), encoding="utf-8")
                with self.assertRaises(ValueError, msg=f"Expected ValueError for case {idx}"):
                    omlx_mk.load_mongrel_kv_profiles(bp, allowed_dir=page_dir, hmac_key=hmac_key)

            dup_path = root / "dup_prof.json"
            dup_path.write_text(
                '{"a": {"model": "bolt", "page": "video_rules.mkkv"}, "a": {"model": "bolt", "page": "project_bg.mkkv"}}',
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                omlx_mk.load_mongrel_kv_profiles(dup_path, allowed_dir=page_dir, hmac_key=hmac_key)

            # 3. FastAPI route tests for aliases + X-Mongrel-KV-Page header + conflicts + fail-closed.
            engine = _RecordingEngine(model, model_dir)
            orig_get_engine = omlx_server.get_engine_for_model
            orig_pool = omlx_server._server_state.engine_pool
            orig_gs = omlx_server._server_state.global_settings
            orig_hmac = omlx_server._server_state.mongrel_kv_hmac_key
            orig_profiles = omlx_server._server_state.mongrel_kv_profiles
            orig_api_key = omlx_server._server_state.api_key
            orig_bind = omlx_server._server_state.bind_host

            async def _fake_get_engine(model_id, lease=None):
                resolved = omlx_server.resolve_model_id(model_id)
                if resolved != "bolt":
                    raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")
                if lease is not None:
                    lease._resolved_model_id = resolved
                return engine

            pool = EnginePool()
            pool._entries["bolt"] = EngineEntry(
                model_id="bolt",
                model_path=str(model_dir),
                model_type="llm",
                engine_type="batched",
                estimated_size=0,
                config_model_type="gemma4_text",
                engine=engine,
            )
            gs = GlobalSettings(base_path=root / "omlx_home2")
            gs.cache.mongrel_kv_dir = str(page_dir)
            gs.auth.allow_unauthenticated_inference = True

            omlx_server.get_engine_for_model = _fake_get_engine
            omlx_server._server_state.engine_pool = pool
            omlx_server._server_state.global_settings = gs
            omlx_server._server_state.mongrel_kv_hmac_key = hmac_key
            omlx_server._server_state.mongrel_kv_profiles = loaded_profiles
            omlx_server._server_state.api_key = None
            omlx_server._server_state.bind_host = "127.0.0.1"

            try:
                client = TestClient(omlx_server.app)

                # /v1/models exposes valid virtual aliases alongside physical models, skips ghost/collision.
                r_models = client.get("/v1/models")
                self.assertEqual(r_models.status_code, 200, r_models.text)
                model_ids = [m["id"] for m in r_models.json()["data"]]
                self.assertIn("bolt", model_ids)
                self.assertIn("gemma-video-agent", model_ids)
                self.assertIn("gemma-comp-agent", model_ids)
                self.assertNotIn("ghost-agent", model_ids)
                self.assertEqual(model_ids.count("bolt"), 1)

                r_single = client.get("/v1/models/gemma-video-agent")
                self.assertEqual(r_single.status_code, 200, r_single.text)
                self.assertEqual(r_single.json()["id"], "gemma-video-agent")

                r_caps = client.get("/v1/mongrelkv/capabilities")
                self.assertEqual(r_caps.status_code, 200, r_caps.text)
                self.assertIn("bolt", r_caps.json()["models"])
                caps_profiles = r_caps.json()["profiles"]
                self.assertIn("gemma-video-agent", caps_profiles)
                # Capabilities MUST filter hidden ghosts/collisions, honor ?model=, and NOT leak raw page filenames!
                self.assertNotIn("ghost-agent", caps_profiles)
                self.assertNotIn("bolt", caps_profiles)
                self.assertNotIn("pages", caps_profiles["gemma-video-agent"])
                self.assertEqual(caps_profiles["gemma-video-agent"]["page_count"], 2)

                r_caps_filtered = client.get("/v1/mongrelkv/capabilities?model=unrelated-model")
                self.assertEqual(r_caps_filtered.status_code, 200)
                self.assertEqual(r_caps_filtered.json()["profiles"], {})
                r_caps_match = client.get("/v1/mongrelkv/capabilities?model=gemma-video-agent")
                self.assertEqual(r_caps_match.status_code, 200)
                self.assertEqual(list(r_caps_match.json()["profiles"].keys()), ["gemma-video-agent"])

                # Loaded hidden models and hidden helpers MUST NOT leak in /v1/mongrelkv/capabilities
                # (neither unfiltered nor via ?model=).
                from omlx.model_settings import ModelSettings, ModelSettingsManager

                orig_sm = omlx_server._server_state.settings_manager
                orig_hide_helpers = gs.model.hide_helper_models
                orig_get_status = pool.get_status
                try:
                    sm_vis = ModelSettingsManager(base_path=Path(td) / "vis_settings")
                    sm_vis.set_settings("bolt-hidden", ModelSettings(is_hidden=True))
                    omlx_server._server_state.settings_manager = sm_vis
                    gs.model.hide_helper_models = True
                    pool._entries["bolt-hidden"] = SimpleNamespace(engine=engine)
                    pool._entries["draft-helper"] = SimpleNamespace(engine=engine)
                    pool.get_status = lambda: {
                        "models": [
                            {"id": "bolt", "model_type": "llm"},
                            {"id": "bolt-hidden", "model_type": "llm"},
                            {"id": "draft-helper", "model_type": "llm", "is_helper": True},
                        ]
                    }
                    r_caps_vis = client.get("/v1/mongrelkv/capabilities")
                    self.assertEqual(r_caps_vis.status_code, 200)
                    self.assertIn("bolt", r_caps_vis.json()["models"])
                    self.assertNotIn("bolt-hidden", r_caps_vis.json()["models"])
                    self.assertNotIn("draft-helper", r_caps_vis.json()["models"])
                    r_caps_hid = client.get("/v1/mongrelkv/capabilities?model=bolt-hidden")
                    self.assertEqual(r_caps_hid.status_code, 200)
                    self.assertEqual(r_caps_hid.json()["models"], {})
                    r_caps_hlp = client.get("/v1/mongrelkv/capabilities?model=draft-helper")
                    self.assertEqual(r_caps_hlp.status_code, 200)
                    self.assertEqual(r_caps_hlp.json()["models"], {})
                finally:
                    pool._entries.pop("bolt-hidden", None)
                    pool._entries.pop("draft-helper", None)
                    pool.get_status = orig_get_status
                    gs.model.hide_helper_models = orig_hide_helpers
                    omlx_server._server_state.settings_manager = orig_sm

                # Ghost alias MUST NOT resolve via _resolve_mongrel_kv_profile, and MUST fail closed
                # (HTTP 404, NEVER falling back via model_fallback=True without page injection)!
                self.assertIsNone(omlx_server._resolve_mongrel_kv_profile("ghost-agent"))
                self.assertIsNotNone(omlx_server._get_unavailable_mongrel_kv_profile("ghost-agent"))
                gs.model.model_fallback = True
                orig_default_model = omlx_server._server_state.default_model
                omlx_server._server_state.default_model = "bolt"
                try:
                    import asyncio as _asyncio

                    with self.assertRaises(HTTPException) as cm_ghost:
                        _asyncio.run(orig_get_engine("ghost-agent"))
                    self.assertEqual(cm_ghost.exception.status_code, 404)
                finally:
                    gs.model.model_fallback = False
                    omlx_server._server_state.default_model = orig_default_model
                # Case-insensitive physical model collision MUST NOT shadow physical model!
                omlx_server._server_state.mongrel_kv_profiles["BOLT"] = loaded_profiles["gemma-comp-agent"]
                try:
                    self.assertIsNone(omlx_server._resolve_mongrel_kv_profile("BOLT"))
                finally:
                    omlx_server._server_state.mongrel_kv_profiles.pop("BOLT", None)

                # Physical "bolt" is NOT shadowed by colliding profile key "bolt".
                r_phys = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [{"role": "user", "content": "plain request"}],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_phys.status_code, 200, r_phys.text)
                self.assertNotIn("mongrel_kv", engine.calls[-1]["kwargs"])
                self.assertFalse(engine.calls[-1]["kwargs"].get("bypass_prefix_cache", False))

                # Virtual alias on /v1/chat/completions injects multi-page composition AND disables thinking
                # even when engine._enable_thinking=True!
                engine._enable_thinking = True
                try:
                    r_alias = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gemma-video-agent",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "analyze scene"},
                            ],
                            "max_tokens": 4,
                        },
                    )
                    self.assertEqual(r_alias.status_code, 200, r_alias.text)
                    last_mk = engine.calls[-1]["kwargs"].get("mongrel_kv")
                    self.assertIsNotNone(last_mk)
                    self.assertTrue(last_mk.is_multi_page)
                    self.assertEqual(last_mk.total_page_tokens, 7)
                    self.assertEqual(
                        engine.calls[-1]["kwargs"].get("chat_template_kwargs", {}).get("enable_thinking"),
                        False,
                    )

                    # Explicit reasoning_effort="none" on disable_thinking=True profile MUST still force enable_thinking=False!
                    r_eff_none = client.post(
                        "/v1/chat/completions",
                        json={
                            "model": "gemma-video-agent",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "analyze scene"},
                            ],
                            "reasoning_effort": "none",
                            "max_tokens": 4,
                        },
                    )
                    self.assertEqual(r_eff_none.status_code, 200, r_eff_none.text)
                    self.assertEqual(
                        engine.calls[-1]["kwargs"].get("chat_template_kwargs", {}).get("enable_thinking"),
                        False,
                    )

                    # Explicit client thinking request STILL fails closed (HTTP 400) on profile alias!
                    for bad_think in (
                        {"enable_thinking": True},
                        {"preserve_thinking": True},
                        {"reasoning_effort": "high"},
                        {"chat_template_kwargs": {"enable_thinking": True}},
                    ):
                        r_bt = client.post(
                            "/v1/chat/completions",
                            json={
                                "model": "gemma-video-agent",
                                "messages": [
                                    {"role": "system", "content": sys_prompt},
                                    {"role": "user", "content": "analyze scene"},
                                ],
                                "max_tokens": 4,
                                **bad_think,
                            },
                        )
                        self.assertEqual(r_bt.status_code, 400, f"Expected 400 for {bad_think}")

                    # Anthropic /v1/messages with virtual alias works and enforces thinking guard!
                    r_anth_alias = client.post(
                        "/v1/messages",
                        json={
                            "model": "gemma-video-agent",
                            "max_tokens": 4,
                            "system": sys_prompt,
                            "messages": [{"role": "user", "content": "analyze scene"}],
                        },
                    )
                    self.assertEqual(r_anth_alias.status_code, 200, r_anth_alias.text)
                    self.assertEqual(engine.calls[-1]["kwargs"]["mongrel_kv"].total_page_tokens, 7)

                    r_anth_bt = client.post(
                        "/v1/messages",
                        json={
                            "model": "gemma-video-agent",
                            "max_tokens": 4,
                            "system": sys_prompt,
                            "thinking": {"type": "enabled", "budget_tokens": 64},
                            "messages": [{"role": "user", "content": "analyze scene"}],
                        },
                    )
                    self.assertEqual(r_anth_bt.status_code, 400)
                finally:
                    engine._enable_thinking = None

                # Virtual alias on /v1/completions.
                r_comp_alias = client.post(
                    "/v1/completions",
                    json={
                        "model": "gemma-comp-agent",
                        "prompt": "complete this",
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_comp_alias.status_code, 200, r_comp_alias.text)
                self.assertEqual(engine.calls[-1]["kwargs"]["mongrel_kv"].total_page_tokens, 3)

                # X-Mongrel-KV-Page header: single-page and comma-separated multi-page!
                r_hdr1 = client.post(
                    "/v1/chat/completions",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv"},
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "hi"},
                        ],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_hdr1.status_code, 200, r_hdr1.text)
                self.assertEqual(engine.calls[-1]["kwargs"]["mongrel_kv"].total_page_tokens, 3)

                r_hdr2 = client.post(
                    "/v1/chat/completions",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv, project_bg.mkkv"},
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "hi"},
                        ],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_hdr2.status_code, 200, r_hdr2.text)
                self.assertTrue(engine.calls[-1]["kwargs"]["mongrel_kv"].is_multi_page)
                self.assertEqual(engine.calls[-1]["kwargs"]["mongrel_kv"].total_page_tokens, 7)

                r_hdr_comp = client.post(
                    "/v1/completions",
                    headers={"X-Mongrel-KV-Page": "comp_rules.mkkv"},
                    json={"model": "bolt", "prompt": "hi there", "max_tokens": 4},
                )
                self.assertEqual(r_hdr_comp.status_code, 200, r_hdr_comp.text)

                r_hdr_anth = client.post(
                    "/v1/messages",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv, project_bg.mkkv"},
                    json={
                        "model": "bolt",
                        "max_tokens": 4,
                        "system": sys_prompt,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                self.assertEqual(r_hdr_anth.status_code, 200, r_hdr_anth.text)
                self.assertEqual(engine.calls[-1]["kwargs"]["mongrel_kv"].total_page_tokens, 7)

                # Conflict rejections (HTTP 400): header+body, profile+body, profile+header.
                r_c1 = client.post(
                    "/v1/chat/completions",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv"},
                    json={
                        "model": "bolt",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "hi"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "video_rules.mkkv"},
                    },
                )
                self.assertEqual(r_c1.status_code, 400)

                r_c2 = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "gemma-video-agent",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "hi"},
                        ],
                        "max_tokens": 4,
                        "mongrel_kv": {"page": "video_rules.mkkv"},
                    },
                )
                self.assertEqual(r_c2.status_code, 400)

                r_c3 = client.post(
                    "/v1/chat/completions",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv"},
                    json={
                        "model": "gemma-video-agent",
                        "messages": [
                            {"role": "system", "content": sys_prompt},
                            {"role": "user", "content": "hi"},
                        ],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_c3.status_code, 400)

                # Header path traversal, symlink, bad base_fingerprint, empty, >8 pages -> HTTP 400!
                for bad_hdr in (
                    "../outside.mkkv",
                    "/etc/passwd",
                    "sym_rules.mkkv",
                    "bad_vo.mkkv",
                    "",
                    "video_rules.mkkv,,project_bg.mkkv",
                    ",".join(["video_rules.mkkv"] * 9),
                ):
                    r_bh = client.post(
                        "/v1/chat/completions",
                        headers={"X-Mongrel-KV-Page": bad_hdr},
                        json={
                            "model": "bolt",
                            "messages": [
                                {"role": "system", "content": sys_prompt},
                                {"role": "user", "content": "hi"},
                            ],
                            "max_tokens": 4,
                        },
                    )
                    self.assertEqual(
                        r_bh.status_code, 400, f"Expected 400 for header {bad_hdr!r}"
                    )

                # /v1/responses rejects BOTH X-Mongrel-KV-Page and virtual profile alias -> HTTP 400!
                r_resp_hdr = client.post(
                    "/v1/responses",
                    headers={"X-Mongrel-KV-Page": "comp_rules.mkkv"},
                    json={"model": "bolt", "input": "hello"},
                )
                self.assertEqual(r_resp_hdr.status_code, 400)

                r_resp_alias = client.post(
                    "/v1/responses",
                    json={"model": "gemma-video-agent", "input": "hello"},
                )
                self.assertEqual(r_resp_alias.status_code, 400)

                # Unconfigured (mongrel_kv_dir=None, profiles={}) leaves standard traffic untouched
                # and rejects X-Mongrel-KV-Page with HTTP 400.
                gs.cache.mongrel_kv_dir = None
                omlx_server._server_state.mongrel_kv_profiles = {}
                r_plain = client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "bolt",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_plain.status_code, 200)
                self.assertNotIn("mongrel_kv", engine.calls[-1]["kwargs"])

                r_hdr_off = client.post(
                    "/v1/chat/completions",
                    headers={"X-Mongrel-KV-Page": "video_rules.mkkv"},
                    json={
                        "model": "bolt",
                        "messages": [{"role": "user", "content": "hello"}],
                        "max_tokens": 4,
                    },
                )
                self.assertEqual(r_hdr_off.status_code, 400)
            finally:
                omlx_server.get_engine_for_model = orig_get_engine
                omlx_server._server_state.engine_pool = orig_pool
                omlx_server._server_state.global_settings = orig_gs
                omlx_server._server_state.mongrel_kv_hmac_key = orig_hmac
                omlx_server._server_state.mongrel_kv_profiles = orig_profiles
                omlx_server._server_state.api_key = orig_api_key
                omlx_server._server_state.bind_host = orig_bind

    def test_feature3_deepseek_mla_scope9_extract_hydrate_fwht_multipage_and_cli(
        self,
    ) -> None:
        """Feature 3: DeepSeek MLA scope_id=9 (512+64=576d) extract, hydrate, FWHT, RoPE, multi-page."""
        import importlib.util

        from mlx_lm.models import deepseek_v3
        from mlx_lm.models.cache import make_prompt_cache

        from omlx.api.shared_models import MongrelKVPageSpec

        mx.random.seed(909)
        mla_args = deepseek_v3.ModelArgs(
            model_type="deepseek_v3",
            vocab_size=128,
            hidden_size=128,
            intermediate_size=128,
            moe_intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            n_shared_experts=1,
            n_routed_experts=4,
            routed_scaling_factor=1.0,
            kv_lora_rank=512,
            q_lora_rank=64,
            qk_rope_head_dim=64,
            v_head_dim=64,
            qk_nope_head_dim=64,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
            norm_topk_prob=True,
            n_group=1,
            topk_group=1,
            num_experts_per_tok=2,
            first_k_dense_replace=2,
            max_position_embeddings=256,
            rms_norm_eps=1e-6,
            rope_theta=10000.0,
            rope_scaling=None,
            attention_bias=False,
        )
        mla_model = deepseek_v3.Model(mla_args)

        # 1. Dynamic capability discovery.
        caps = omlx_mk.describe_omlx_mongrelkv_capabilities(mla_model)
        self.assertEqual(caps.arch_family, "deepseek_mla")
        self.assertTrue(caps.supports_mkkv)
        self.assertTrue(caps.supports_inject)
        self.assertTrue(caps.supports_extract)
        self.assertEqual(caps.mla_layers, (0, 1))
        self.assertEqual(caps.supported_mkkv_scopes, ("generic_mla",))

        doc_a = [2, 5, 6, 7, 8, 9, 10, 11]  # N1 = 8
        doc_b = [2, 20, 21, 22, 23, 24]  # N2 = 6
        query = [2, 30, 31, 32, 33, 34]

        ref_cache_a = make_prompt_cache(mla_model)
        _ = mla_model(mx.array([doc_a], dtype=mx.int32), cache=ref_cache_a)
        mx.eval([c.state for c in ref_cache_a])
        ref_a_ckv = [np.asarray(c.keys[:, :, : len(doc_a), :], dtype=np.float32) for c in ref_cache_a]
        ref_a_kpe = [np.asarray(c.values[:, :, : len(doc_a), :], dtype=np.float32) for c in ref_cache_a]
        ref_cont_logits = mla_model(mx.array([query], dtype=mx.int32), cache=ref_cache_a)
        mx.eval(ref_cont_logits)
        ref_cont_np = np.asarray(ref_cont_logits, dtype=np.float32)

        # Re-capture fresh doc_a and doc_b caches for extraction.
        cap_a = make_prompt_cache(mla_model)
        _ = mla_model(mx.array([doc_a], dtype=mx.int32), cache=cap_a)
        mx.eval([c.state for c in cap_a])
        cap_b = make_prompt_cache(mla_model)
        _ = mla_model(mx.array([doc_b], dtype=mx.int32), cache=cap_b)
        mx.eval([c.state for c in cap_b])

        # Load examples/create_mongrelkv_page.py helper for canonical manifest + CLI check.
        script_path = Path(__file__).resolve().parents[1] / "examples" / "create_mongrelkv_page.py"
        spec = importlib.util.spec_from_file_location("create_mongrelkv_page", script_path)
        assert spec is not None and spec.loader is not None
        page_cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(page_cli)
        cli_parsed = page_cli.build_arg_parser().parse_args(
            [
                "--model",
                "/tmp/m",
                "--out-dir",
                "/tmp/o",
                "--text",
                "hi",
                "--scope",
                "generic_mla",
                "--quant",
                "mla_int4_g32_fwht_b512",
            ]
        )
        self.assertEqual(cli_parsed.scope, "generic_mla")
        self.assertEqual(cli_parsed.quant, "mla_int4_g32_fwht_b512")

        # 2. Extract -> save .mkkv/.raw/.manifest.json -> reload -> hydrate at pos_offset=0 & pos_offset=4.
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            pcache = omlx_mk.MongrelKVPageCache()
            quant_cases = [
                ("bf16", 2, KvQuantKind.BF16, False, 0.999999),
                ("int8", 2, KvQuantKind.INT8_G32, False, 0.999),
                ("int4", 2, KvQuantKind.INT4_G32, False, 0.98),
                ("fwht_b512", 2, KvQuantKind.MLA_INT4_G32_FWHT_B512, False, 0.985),
                ("fwht_b512_q8last", 2, KvQuantKind.MLA_INT4_G32_FWHT_B512, True, 0.985),
            ]
            # Full power-of-2 MLA_INT4_G32_FWHT (6) MUST fail closed on 576d (non-pow2).
            with self.assertRaises(omlx_mk.MongrelKVValidationError):
                omlx_mk.extract_omlx_mkkv_page(
                    mla_model,
                    cap_a,
                    version=2,
                    scope="generic_mla",
                    quant=KvQuantKind.MLA_INT4_G32_FWHT,
                    last_layer_q8=False,
                )
            for tag, ver, qkind, last_q8, min_cos in quant_cases:
                blob = omlx_mk.extract_omlx_mkkv_page(
                    mla_model,
                    cap_a,
                    version=ver,
                    scope="generic_mla",
                    quant=qkind,
                    last_layer_q8=last_q8,
                )
                parsed_meta = parse_mkkv(blob, decode_tensors=False)
                self.assertEqual(parsed_meta.scope, "generic_mla")
                self.assertTrue(parsed_meta.is_mla)
                self.assertEqual(parsed_meta.n_kv_heads, 1)
                self.assertEqual([lv.head_dim for lv in parsed_meta.layers], [576, 576])
                self.assertTrue(
                    all(
                        (lv.v_data is None or len(lv.v_data) == 0) and lv.v is None
                        for lv in parsed_meta.layers
                    )
                )
                self.assertFalse(omlx_mk.is_complete_pure_gqa_mongrelkv(mla_model, parsed_meta))

                raw_b = f"mla-{tag}".encode()
                (pdir / f"{tag}.raw").write_bytes(raw_b)
                (pdir / f"{tag}.mkkv").write_bytes(blob)
                man = page_cli.build_canonical_manifest(
                    raw_bytes=raw_b,
                    mkkv_bytes=blob,
                    payload_reference=f"{tag}.mkkv",
                    token_ids=doc_a,
                    mla_split=(512, 64),
                )
                self.assertEqual(man["position_contract"], "engine_post_rope:mla_512_64")
                (pdir / f"{tag}.manifest.json").write_text(json.dumps(man), encoding="utf-8")

                # 2a. pos_offset = 0
                prep0 = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=f"{tag}.mkkv", pos_offset=0),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-mla-test",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
                self.assertFalse(prep0.is_pure_gqa)
                hc0, rem0, cached0, sum0 = hydrate_omlx_prompt_cache(
                    mla_model, query, prep0, page_cache=pcache
                )
                self.assertEqual(rem0, query)
                self.assertEqual(cached0, len(doc_a))
                self.assertEqual(sum0.populated_layers, (0, 1))
                for lid in (0, 1):
                    got_ckv = np.asarray(hc0[lid].keys[:, :, : len(doc_a), :], dtype=np.float32)
                    got_kpe = np.asarray(hc0[lid].values[:, :, : len(doc_a), :], dtype=np.float32)
                    if qkind == KvQuantKind.BF16:
                        ref_bf16_c = np.asarray(
                            mx.array(ref_a_ckv[lid], dtype=mx.bfloat16).astype(mx.float32),
                            dtype=np.float32,
                        )
                        ref_bf16_p = np.asarray(
                            mx.array(ref_a_kpe[lid], dtype=mx.bfloat16).astype(mx.float32),
                            dtype=np.float32,
                        )
                        np.testing.assert_array_equal(got_ckv, ref_bf16_c)
                        np.testing.assert_array_equal(got_kpe, ref_bf16_p)
                    else:
                        self.assertGreater(_cosine(got_ckv, ref_a_ckv[lid]), min_cos, f"{tag} L{lid} c_kv")
                        self.assertGreater(_cosine(got_kpe, ref_a_kpe[lid]), min_cos, f"{tag} L{lid} k_pe")

                cont_lg = mla_model(mx.array([query], dtype=mx.int32), cache=hc0)
                mx.eval(cont_lg)
                self.assertGreater(
                    _cosine(np.asarray(cont_lg, dtype=np.float32), ref_cont_np),
                    min_cos,
                    f"{tag} continuation logits",
                )

                # 2b. pos_offset = 4: c_kv stays UNROTATED, ONLY 64d k_pe tail is RoPE-rebased by +4!
                prep4 = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page=f"{tag}.mkkv", pos_offset=4),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-mla-test",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
                hc4, rem4, cached4, _ = hydrate_omlx_prompt_cache(
                    mla_model, query, prep4, page_cache=pcache
                )
                self.assertEqual(rem4, query[4:])
                self.assertEqual(cached4, 4 + len(doc_a))
                for lid in (0, 1):
                    got_ckv4 = np.asarray(
                        hc4[lid].keys[:, :, 4 : 4 + len(doc_a), :], dtype=np.float32
                    )
                    got_kpe4 = np.asarray(
                        hc4[lid].values[:, :, 4 : 4 + len(doc_a), :], dtype=np.float32
                    )
                    rope_mod = mla_model.model.layers[lid].self_attn.rope
                    exp_kpe4 = np.concatenate(
                        [
                            np.asarray(
                                rope_mod(mx.array(ref_a_kpe[lid][:, :, t : t + 1, :]), offset=4),
                                dtype=np.float32,
                            )
                            for t in range(len(doc_a))
                        ],
                        axis=2,
                    )
                    if qkind == KvQuantKind.BF16:
                        ref_bf16_c = np.asarray(
                            mx.array(ref_a_ckv[lid], dtype=mx.bfloat16).astype(mx.float32),
                            dtype=np.float32,
                        )
                        np.testing.assert_array_equal(got_ckv4, ref_bf16_c)
                        self.assertLess(float(np.max(np.abs(got_kpe4 - exp_kpe4))), 5e-2)
                        self.assertGreater(_cosine(got_kpe4, exp_kpe4), 0.9999)
                    else:
                        self.assertGreater(_cosine(got_ckv4, ref_a_ckv[lid]), min_cos)
                        self.assertGreater(_cosine(got_kpe4, exp_kpe4), min_cos)

            # 3. Multi-page MLA composition (bf16 + fwht_b512 auto-chained at 0 and N1).
            blob_b = omlx_mk.extract_omlx_mkkv_page(
                mla_model,
                cap_b,
                version=2,
                scope="generic_mla",
                quant=KvQuantKind.MLA_INT4_G32_FWHT_B512,
                last_layer_q8=False,
            )
            raw_doc_b = b"doc-b-fwht-raw"
            (pdir / "doc_b_fwht.mkkv").write_bytes(blob_b)
            (pdir / "doc_b_fwht.raw").write_bytes(raw_doc_b)
            man_b = page_cli.build_canonical_manifest(
                raw_bytes=raw_doc_b,
                mkkv_bytes=blob_b,
                payload_reference="doc_b_fwht.mkkv",
                token_ids=doc_b,
                mla_split=(512, 64),
            )
            (pdir / "doc_b_fwht.manifest.json").write_text(json.dumps(man_b), encoding="utf-8")
            # Mixing a manifested scoped page with an unmanifested page MUST fail closed!
            (pdir / "doc_b_unscoped.mkkv").write_bytes(blob_b)
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="bf16.mkkv"),
                            MongrelKVPageSpec(page="doc_b_unscoped.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-mla-test",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
            prep_mla_multi = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="bf16.mkkv"),
                        MongrelKVPageSpec(page="doc_b_fwht.mkkv"),
                    ]
                ),
                allowed_dir=pdir,
                model=mla_model,
                model_key="deepseek-mla-test",
                num_prompt_tokens=len(query),
                page_cache=pcache,
            )
            self.assertEqual(prep_mla_multi.total_page_tokens, len(doc_a) + len(doc_b))
            hcm, rem_m, cached_m, sum_m = hydrate_omlx_prompt_cache(
                mla_model, query, prep_mla_multi, page_cache=pcache
            )
            self.assertEqual(rem_m, query)
            self.assertEqual(cached_m, len(doc_a) + len(doc_b))
            self.assertEqual(sum_m.extra_metadata["page_deltas"], [0, len(doc_a)])
            self.assertEqual(hcm[0].offset, len(doc_a) + len(doc_b))
            self.assertEqual(hcm[1].offset, len(doc_a) + len(doc_b))
            lg_m = mla_model(mx.array([query], dtype=mx.int32), cache=hcm)
            mx.eval(lg_m)
            self.assertTrue(bool(mx.all(mx.isfinite(lg_m)).item()))

            # 3b. Power-of-2 MLA (448+64=512d) exercises full MLA_INT4_G32_FWHT (6) end-to-end.
            mla_512_args = deepseek_v3.ModelArgs(
                model_type="deepseek_v3",
                vocab_size=128,
                hidden_size=128,
                intermediate_size=128,
                moe_intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=4,
                n_shared_experts=1,
                n_routed_experts=4,
                routed_scaling_factor=1.0,
                kv_lora_rank=448,
                q_lora_rank=64,
                qk_rope_head_dim=64,
                v_head_dim=64,
                qk_nope_head_dim=64,
                topk_method="noaux_tc",
                scoring_func="sigmoid",
                norm_topk_prob=True,
                n_group=1,
                topk_group=1,
                num_experts_per_tok=2,
                first_k_dense_replace=1,
                max_position_embeddings=256,
                rms_norm_eps=1e-6,
                rope_theta=10000.0,
                rope_scaling=None,
                attention_bias=False,
            )
            mla_512 = deepseek_v3.Model(mla_512_args)
            c512 = make_prompt_cache(mla_512)
            _ = mla_512(mx.array([doc_a], dtype=mx.int32), cache=c512)
            mx.eval([c.state for c in c512])
            ref512_c = np.asarray(c512[0].keys[:, :, : len(doc_a), :], dtype=np.float32)
            ref512_p = np.asarray(c512[0].values[:, :, : len(doc_a), :], dtype=np.float32)
            b512 = omlx_mk.extract_omlx_mkkv_page(
                mla_512,
                c512,
                version=2,
                scope="generic_mla",
                quant=KvQuantKind.MLA_INT4_G32_FWHT,
                last_layer_q8=False,
            )
            (pdir / "mla512_fwht.mkkv").write_bytes(b512)
            raw512 = b"mla512-raw"
            (pdir / "mla512_fwht.raw").write_bytes(raw512)
            man512 = page_cli.build_canonical_manifest(
                raw_bytes=raw512,
                mkkv_bytes=b512,
                payload_reference="mla512_fwht.mkkv",
                token_ids=doc_a,
                mla_split=(448, 64),
            )
            self.assertEqual(man512["position_contract"], "engine_post_rope:mla_448_64")
            (pdir / "mla512_fwht.manifest.json").write_text(json.dumps(man512), encoding="utf-8")
            prep512 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="mla512_fwht.mkkv", pos_offset=0),
                allowed_dir=pdir,
                model=mla_512,
                model_key="deepseek-mla-512",
                num_prompt_tokens=len(query),
                page_cache=pcache,
            )
            h512, _, cached512, _ = hydrate_omlx_prompt_cache(
                mla_512, query, prep512, page_cache=pcache
            )
            self.assertEqual(cached512, len(doc_a))
            self.assertGreater(
                _cosine(
                    np.asarray(h512[0].keys[:, :, : len(doc_a), :], dtype=np.float32),
                    ref512_c,
                ),
                0.985,
            )
            self.assertGreater(
                _cosine(
                    np.asarray(h512[0].values[:, :, : len(doc_a), :], dtype=np.float32),
                    ref512_p,
                ),
                0.985,
            )

            # 3c. Cross-split 512+64 vs 448+128 AND untagged 576d BF16 AND malformed mla_* MUST fail closed!
            mla_448_128 = deepseek_v3.Model(
                deepseek_v3.ModelArgs(
                    model_type="deepseek_v3",
                    vocab_size=128,
                    hidden_size=128,
                    intermediate_size=128,
                    moe_intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=4,
                    n_shared_experts=1,
                    n_routed_experts=4,
                    routed_scaling_factor=1.0,
                    kv_lora_rank=448,
                    q_lora_rank=64,
                    qk_rope_head_dim=128,
                    v_head_dim=64,
                    qk_nope_head_dim=64,
                    topk_method="noaux_tc",
                    scoring_func="sigmoid",
                    norm_topk_prob=True,
                    n_group=1,
                    topk_group=1,
                    num_experts_per_tok=2,
                    first_k_dense_replace=2,
                    max_position_embeddings=256,
                    rms_norm_eps=1e-6,
                    rope_theta=10000.0,
                    rope_scaling=None,
                    attention_bias=False,
                )
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bf16.mkkv", pos_offset=0),
                    allowed_dir=pdir,
                    model=mla_448_128,
                    model_key="deepseek-448-128",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
            c448 = make_prompt_cache(mla_448_128)
            _ = mla_448_128(mx.array([doc_a], dtype=mx.int32), cache=c448)
            mx.eval([c.state for c in c448])
            # Untagged 576d BF16 from 448+128 MUST fail closed on 512+64 model!
            untagged_448_blob = omlx_mk.extract_omlx_mkkv_page(
                mla_448_128,
                c448,
                version=2,
                scope="generic_mla",
                quant=KvQuantKind.BF16,
                last_layer_q8=False,
            )
            (pdir / "untagged_448.mkkv").write_bytes(untagged_448_blob)
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="untagged_448.mkkv", pos_offset=0),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-reject-untagged",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
            # Hybrid MLA + GDN model MUST fail closed on generic_mla page!
            hybrid_mla = SimpleNamespace(
                model_type="hybrid_mla_gdn",
                layers=[
                    mla_model.model.layers[0],
                    SimpleNamespace(layer_type="linear_attention", linear_attn=object()),
                ],
                args=SimpleNamespace(model_type="hybrid_mla_gdn"),
            )
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bf16.mkkv", pos_offset=0),
                    allowed_dir=pdir,
                    model=hybrid_mla,
                    model_key="hybrid-mla-reject",
                    num_prompt_tokens=len(query),
                    page_cache=pcache,
                )
            # Single-page peak estimate accounts for staged/LRU copy + 256-token KVCache block rounding;
            # multi-page adds 2x staged+concat copy + 256-token KVCache block rounding; raw_blob cap bounds idx=0!
            prep_single_est = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="bf16.mkkv", pos_offset=0),
                allowed_dir=pdir,
                model=mla_model,
                model_key="deepseek-mla-est",
                num_prompt_tokens=len(query),
                page_cache=pcache,
            )
            single_est = omlx_mk.estimate_mongrelkv_resident_bytes(
                prep_single_est, mla_model
            )
            multi_est = omlx_mk.estimate_mongrelkv_resident_bytes(prep_mla_multi, mla_model)
            per_tok_mla = 2 * 1 * 576 * 4  # 2 layers, 1 kv head, 576d, float32 model
            self.assertGreaterEqual(single_est, (len(doc_a) + 256) * per_tok_mla)
            self.assertGreaterEqual(
                multi_est, (2 * (len(doc_a) + len(doc_b)) + 256) * per_tok_mla
            )
            self.assertGreater(multi_est, single_est)
            orig_raw_cap = omlx_mk.MAX_INLINE_PREPARED_RAW_BYTES
            omlx_mk.MAX_INLINE_PREPARED_RAW_BYTES = 16
            try:
                prep_capped = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bf16.mkkv", pos_offset=0),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-raw-cap",
                    num_prompt_tokens=len(query),
                    page_cache=omlx_mk.MongrelKVPageCache(),
                )
                self.assertIsNone(prep_capped.raw_blob)
                self.assertIsNotNone(prep_capped.raw_blob_loader)
                # Metadata-only page in digest cache MUST strip memoryview references to raw_blob!
                self.assertIsNone(prep_capped.page.layers[0].k_data)
            finally:
                omlx_mk.MAX_INLINE_PREPARED_RAW_BYTES = orig_raw_cap
            # Conflicting & oversized MLA split declarations MUST raise MongrelKVCompatibilityError!
            for bad_pc in (
                "engine_post_rope:mla_480_96:mla_512_64",
                f"engine_post_rope:mla_{'9' * 4301}_64",
            ):
                with self.assertRaises(MongrelKVCompatibilityError):
                    omlx_mk._parse_manifest_mla_split({"position_contract": bad_pc})
            # DeepSeek-V4.1 non-compressor attention (no n_kv_heads) MUST NOT advertise CHSP!
            v41_stub = SimpleNamespace(
                model_type="deepseek_v41",
                layers=[SimpleNamespace(self_attn=SimpleNamespace(q_proj=object(), o_proj=object()))],
                args=SimpleNamespace(model_type="deepseek_v41"),
            )
            v41_caps = omlx_mk.describe_omlx_mongrelkv_capabilities(v41_stub)
            self.assertEqual(v41_caps.arch_family, "unsupported")
            self.assertFalse(v41_caps.supports_chsp)

            with self.assertRaises(MongrelKVCompatibilityError):
                omlx_mk.extract_omlx_mkkv_page(
                    mla_448_128,
                    c448,
                    version=2,
                    scope="generic_mla",
                    quant=KvQuantKind.MLA_INT4_G32_FWHT_B512,
                    last_layer_q8=False,
                )

            # 3d. gpt-oss attention with `sinks` stays classified as full_attention (no regression).
            oss_stub = SimpleNamespace(
                model_type="gpt_oss",
                layers=[
                    SimpleNamespace(
                        self_attn=SimpleNamespace(
                            n_kv_heads=2, head_dim=64, sinks=mx.zeros((4,))
                        )
                    )
                ],
                args=SimpleNamespace(model_type="gpt_oss"),
            )
            oss_caps = omlx_mk.describe_omlx_mongrelkv_capabilities(oss_stub)
            self.assertTrue(oss_caps.supports_mkkv)
            self.assertEqual(oss_caps.global_layers, (0,))

            # 4. Cross-architecture fail-closed guards.
            bolt_model = _make_bolt_gemma4_model()
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bf16.mkkv"),
                    allowed_dir=pdir,
                    model=bolt_model,
                    model_key="bolt-reject-mla",
                    num_prompt_tokens=4,
                    page_cache=pcache,
                )
            (pdir / "bolt_page.mkkv").write_bytes(_capture_bolt_mkkv_v2(bolt_model, [10, 11, 12]))
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="bolt_page.mkkv"),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="mla-reject-bolt",
                    num_prompt_tokens=4,
                    page_cache=pcache,
                )

            # 5. Round 4 regressions:
            # 5a. _strip_page_blob_views works on frozen MKKV, MHSP, and CHSP dataclasses without FrozenInstanceError.
            from mongrelkv.chsp import CascadeAttnLayer, CascadeMambaLayer, CascadeStatePage
            from mongrelkv.mhsp import Qwen4GdnState, Qwen4LayerRow, Qwen4LayerState, Qwen4StatePage

            raw_mkkv_meta = omlx_mk.parse_mongrelkv_page_metadata(
                (pdir / "bf16.mkkv").read_bytes(), strict_bolt_geometry=False
            )
            self.assertIsNotNone(raw_mkkv_meta.layers[0].k_data)
            stripped_mkkv = omlx_mk._strip_page_blob_views(raw_mkkv_meta)
            self.assertIsNone(stripped_mkkv.layers[0].k_data)
            self.assertIsNone(stripped_mkkv.layers[0].v_data)
            mhsp_stub = Qwen4StatePage(
                envelope=SimpleNamespace(),
                header=SimpleNamespace(),
                layers=(
                    Qwen4LayerState(
                        row=Qwen4LayerRow(0, 1, 0, 1, 0),
                        k_bytes=b"1234",
                        v_bytes=b"5678",
                        gdn=Qwen4GdnState(conv_state=None, state=None, raw_state_bytes=b"9999"),
                    ),
                ),
                ple_conv=np.empty((0,), dtype=np.float32),
                tok_hist=np.empty((0,), dtype=np.int32),
                last_h_nextn=np.empty((0,), dtype=np.float32),
                tensors_decoded=False,
            )
            stripped_mhsp = omlx_mk._strip_page_blob_views(mhsp_stub)
            self.assertIsNone(stripped_mhsp.layers[0].k_bytes)
            self.assertIsNone(stripped_mhsp.layers[0].v_bytes)
            self.assertIsNone(stripped_mhsp.layers[0].gdn.raw_state_bytes)
            chsp_stub = CascadeStatePage(
                envelope=SimpleNamespace(),
                header=SimpleNamespace(),
                mamba_layers=(
                    CascadeMambaLayer(
                        conv_state=np.empty((0,), dtype=np.float32),
                        ssm_state=None,
                        raw_state_bytes=b"abcd",
                    ),
                ),
                attn_layers=(CascadeAttnLayer(k_bytes=b"1234", v_bytes=b"5678"),),
                last_hidden=np.empty((0,), dtype=np.float32),
                tensors_decoded=False,
            )
            stripped_chsp = omlx_mk._strip_page_blob_views(chsp_stub)
            self.assertEqual(stripped_chsp.attn_layers[0].k_bytes, b"")
            self.assertEqual(stripped_chsp.attn_layers[0].v_bytes, b"")
            self.assertIsNone(stripped_chsp.mamba_layers[0].raw_state_bytes)

            # 5b. Multi-page meta_per_page_cap clamps safely to _MAX_CONFIGURABLE_BYTE_LIMIT
            #     when 16 * eff_max_blob exceeds the configurable hard ceiling.
            from mongrelkv import security as _mk_sec

            old_blob_env = os.environ.get("MONGRELKV_MAX_BLOB_BYTES")
            old_hard_cap = _mk_sec._MAX_CONFIGURABLE_BYTE_LIMIT
            os.environ["MONGRELKV_MAX_BLOB_BYTES"] = str(64 * 1024 * 1024)
            _mk_sec._MAX_CONFIGURABLE_BYTE_LIMIT = 512 * 1024 * 1024
            try:
                prep_huge_env = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="bf16.mkkv", pos_offset=0),
                            MongrelKVPageSpec(page="doc_b_fwht.mkkv"),
                        ]
                    ),
                    allowed_dir=pdir,
                    model=mla_model,
                    model_key="deepseek-huge-blob-env",
                    num_prompt_tokens=len(query),
                    page_cache=omlx_mk.MongrelKVPageCache(),
                    max_decoded_bytes=128 * 1024 * 1024,
                )
                self.assertEqual(prep_huge_env.total_page_tokens, len(doc_a) + len(doc_b))
            finally:
                _mk_sec._MAX_CONFIGURABLE_BYTE_LIMIT = old_hard_cap
                if old_blob_env is None:
                    os.environ.pop("MONGRELKV_MAX_BLOB_BYTES", None)
                else:
                    os.environ["MONGRELKV_MAX_BLOB_BYTES"] = old_blob_env

            # 5c. Round 5 P2: cross-tenant pages MUST fail closed during Pydantic schema validation
            #     and profile startup loading (even when top-level tenant_id is omitted).
            from pydantic import ValidationError as _PydanticValidationError

            with self.assertRaises(_PydanticValidationError):
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="bf16.mkkv", tenant_id="tenant-a"),
                        MongrelKVPageSpec(page="doc_b_fwht.mkkv", tenant_id="tenant-b"),
                    ]
                )
            bad_tenant_prof = pdir / "bad_tenant_profiles.json"
            bad_tenant_prof.write_text(
                json.dumps(
                    {
                        "cross-tenant-agent": {
                            "model": "deepseek-mla",
                            "pages": [
                                {"page": "bf16.mkkv", "tenant_id": "tenant-a"},
                                {"page": "doc_b_fwht.mkkv", "tenant_id": "tenant-b"},
                            ],
                        }
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                omlx_mk.load_mongrel_kv_profiles(bad_tenant_prof, allowed_dir=pdir)

            # 5d. Round 6 P2: hybrid INT8_G32 resident-memory estimator MUST account for
            #     >= 4x FP32 expansion (128/34 ~= 3.76x), never underestimating at 2x!
            c_est_model = _make_cascade_nemotron_model()
            chsp_q8_blob = _capture_cascade_chsp(
                c_est_model, [2, 3, 4], HybridRecurrentQuant.INT8_G32
            )
            (pdir / "c_est_q8.chsp").write_bytes(chsp_q8_blob)
            prep_chsp_q8 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="c_est_q8.chsp"),
                allowed_dir=pdir,
                model=c_est_model,
                model_key="cascade-est-q8",
                num_prompt_tokens=4,
                page_cache=omlx_mk.MongrelKVPageCache(),
            )
            est_chsp_bytes = omlx_mk.estimate_mongrelkv_resident_bytes(
                prep_chsp_q8, c_est_model
            )
            self.assertGreaterEqual(est_chsp_bytes, len(chsp_q8_blob) * 4)

    def test_stat_verified_hydrated_first_fast_path_toctou_and_invalidation(
        self,
    ) -> None:
        """Audit #3411 parity: TOCTOU-safe stat-verified hydrated-first fast path in oMLX.

        Verifies:
        - Cold load populates blob-free path_meta_cache; repeated prepare BEFORE hydration
          still reads/hashes (hydrated-first gating, zero premature fast-path skip)
        - After hydration, warm single-page AND multi-page prepare+hydrate perform ZERO
          full-file reads and ZERO SHA-256/CRC32 re-hashes
        - Same-size in-place overwrite + mtime restore (os.utime) caught via ctime_ns
        - Manifest and .raw sidecar mutation/removal/symlink caught fail-closed
        - strict_disk_reverify=True and MONGRELKV_STRICT_DISK_REVERIFY=1 force full re-read
        - invalidate_tenant / invalidate_path scope isolation + concurrent hydrated eviction
          falling back safely through load_pinned_blob
        """
        import time as _time
        from unittest import mock

        from mlx_lm.models import llama as llama_mod

        import omlx.mongrelkv as omlx_mk
        from omlx.api.shared_models import MongrelKVPageSpec

        mx.random.seed(909)
        cfg = llama_mod.ModelArgs(
            model_type="llama",
            hidden_size=64,
            num_hidden_layers=2,
            intermediate_size=128,
            num_attention_heads=4,
            rms_norm_eps=1e-5,
            vocab_size=128,
            head_dim=32,
            num_key_value_heads=2,
        )
        model = llama_mod.Model(cfg)
        mx.eval(model.parameters())

        rng = np.random.default_rng(909)

        def _make_blob(seed_scale: float) -> bytes:
            layers = {
                lid: (
                    rng.standard_normal((4, 2, 32)).astype(np.float32) * seed_scale,
                    rng.standard_normal((4, 2, 32)).astype(np.float32) * seed_scale,
                )
                for lid in (0, 1)
            }
            return encode_mkkv_v2(
                scope="generic_global",
                n_tokens=4,
                layers_kv=layers,
                layer_quants={0: KvQuantKind.INT8_G32, 1: KvQuantKind.INT8_G32},
                n_kv_heads=2,
            )

        blob1 = _make_blob(0.4)
        blob2 = _make_blob(0.7)
        sha1 = compute_sha256_hex(blob1)
        sha2 = compute_sha256_hex(blob2)
        raw1 = b"doc1-raw-sidecar"
        raw2 = b"doc2-raw-sidecar"
        man1 = _make_canonical_manifest(raw1, blob1, payload_reference="doc1.mkkv")
        man1["layer_set"] = [0, 1]
        man1["shape"] = [2, 4, 2]
        man2 = _make_canonical_manifest(raw2, blob2, payload_reference="doc2.mkkv")
        man2["layer_set"] = [0, 1]
        man2["shape"] = [2, 4, 2]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p1 = root / "doc1.mkkv"
            p1.write_bytes(blob1)
            (root / "doc1.raw").write_bytes(raw1)
            (root / "doc1.manifest.json").write_text(json.dumps(man1), encoding="utf-8")

            p2 = root / "doc2.mkkv"
            p2.write_bytes(blob2)
            (root / "doc2.raw").write_bytes(raw2)
            (root / "doc2.manifest.json").write_text(json.dumps(man2), encoding="utf-8")

            pc = omlx_mk.MongrelKVPageCache()
            self.assertFalse(pc.immutable_page_cache)
            self.assertFalse(pc.strict_disk_reverify)
            self.assertEqual(
                pc.path_meta_cache.max_entries,
                omlx_mk.DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
            )

            # 1. Cold load -> path_meta_cache populated (blob-free), NOT yet hydrated.
            prep_cold = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="doc1.mkkv", tenant_id="t1", expected_sha256=sha1
                ),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            self.assertIsNotNone(prep_cold.raw_blob)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 0)
            self.assertEqual(pc.stats["stat_fast_path_misses"], 1)
            self.assertEqual(len(pc.path_meta_cache), 1)
            self.assertIsNone(prep_cold.page.layers[0].k_data)

            # 2. Second prepare BEFORE hydration MUST still miss stat fast path (hydrated-first!).
            prep_unhyd = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="doc1.mkkv", tenant_id="t1", expected_sha256=sha1
                ),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            self.assertIsNotNone(prep_unhyd.raw_blob)
            self.assertEqual(pc.stats["stat_fast_path_hits"], 0)
            self.assertEqual(pc.stats["digest_hits"], 1)

            # 3. Hydrate both pages (multi-page composition) so both are in hydrated_cache.
            prep_multi_cold = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    pages=[
                        MongrelKVPageSpec(page="doc1.mkkv", expected_sha256=sha1),
                        MongrelKVPageSpec(page="doc2.mkkv", expected_sha256=sha2),
                    ],
                    tenant_id="t1",
                ),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            hc_cold, _, cached_cold, _ = hydrate_omlx_prompt_cache(
                model, [1, 2, 3], prep_multi_cold, page_cache=pc
            )
            self.assertEqual(cached_cold, 8)

            # 4. Warm multi-page prepare + hydrate MUST skip ALL full-file reads and SHA-256 hashes!
            read_calls = 0
            digest_calls = 0
            orig_read = omlx_mk.MongrelKVPageCache._read_page_bundle_with_id
            orig_vdig = omlx_mk.verify_blob_digests

            def _count_read(*args, **kwargs):
                nonlocal read_calls
                read_calls += 1
                return orig_read(*args, **kwargs)

            def _count_vdig(blob_arg, *args, **kwargs):
                nonlocal digest_calls
                if blob_arg:
                    digest_calls += 1
                return orig_vdig(blob_arg, *args, **kwargs)

            with (
                mock.patch.object(
                    omlx_mk.MongrelKVPageCache,
                    "_read_page_bundle_with_id",
                    side_effect=_count_read,
                ),
                mock.patch.object(
                    omlx_mk, "verify_blob_digests", side_effect=_count_vdig
                ),
            ):
                hits_before = pc.stats["stat_fast_path_hits"]
                hyd_before = pc.stats["hydrated_hits"]
                prep_multi_warm = prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        pages=[
                            MongrelKVPageSpec(page="doc1.mkkv", expected_sha256=sha1),
                            MongrelKVPageSpec(page="doc2.mkkv", expected_sha256=sha2),
                        ],
                        tenant_id="t1",
                    ),
                    allowed_dir=root,
                    model=model,
                    model_key="llama-stat",
                    page_cache=pc,
                )
                self.assertIsNone(prep_multi_warm.resolved_pages[0].raw_blob)
                self.assertIsNone(prep_multi_warm.resolved_pages[1].raw_blob)
                self.assertEqual(read_calls, 0)
                self.assertEqual(digest_calls, 0)
                self.assertEqual(pc.stats["stat_fast_path_hits"], hits_before + 2)

                hc_warm, _, cached_warm, _ = hydrate_omlx_prompt_cache(
                    model, [1, 2, 3], prep_multi_warm, page_cache=pc
                )
                self.assertEqual(cached_warm, 8)
                self.assertEqual(read_calls, 0)
                self.assertEqual(digest_calls, 0)
                self.assertEqual(pc.stats["hydrated_hits"], hyd_before + 2)

            for lid in (0, 1):
                np.testing.assert_array_equal(
                    np.asarray(hc_warm[lid].keys[:, :, :8, :].astype(mx.float32)),
                    np.asarray(hc_cold[lid].keys[:, :, :8, :].astype(mx.float32)),
                )

            # 5. Different pos_offset (delta_pos=4 when only delta_pos=0 is hydrated) MUST NOT
            #    produce a false stat_fast_path_hits!
            hits_before_delta = pc.stats["stat_fast_path_hits"]
            prep_delta4 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(
                    page="doc1.mkkv", pos_offset=4, tenant_id="t1", expected_sha256=sha1
                ),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                num_prompt_tokens=8,
                page_cache=pc,
            )
            self.assertEqual(pc.stats["stat_fast_path_hits"], hits_before_delta)
            self.assertIsNotNone(prep_delta4.raw_blob)

            # 5b. Concurrent hydrated eviction between prepare and hydrate safely falls back via load_pinned_blob.
            pc.invalidate_hydrated_cache()
            hc_fb, _, cached_fb, _ = hydrate_omlx_prompt_cache(
                model, [1, 2, 3], prep_multi_warm, page_cache=pc
            )
            self.assertEqual(cached_fb, 8)
            for lid in (0, 1):
                np.testing.assert_array_equal(
                    np.asarray(hc_fb[lid].keys[:, :, :8, :].astype(mx.float32)),
                    np.asarray(hc_cold[lid].keys[:, :, :8, :].astype(mx.float32)),
                )

            # 6. strict_disk_reverify=True (kwarg & env var) forces full disk read + digest check.
            read_calls = 0
            with mock.patch.object(
                omlx_mk.MongrelKVPageCache,
                "_read_page_bundle_with_id",
                side_effect=_count_read,
            ):
                s_strict, raw_strict, _ = pc.load_verified_summary(
                    "doc1.mkkv",
                    allowed_dir=root,
                    tenant_id="t1",
                    expected_sha256=sha1,
                    strict_disk_reverify=True,
                )
                self.assertIsNotNone(raw_strict)
                self.assertEqual(s_strict.sha256, sha1)
                self.assertEqual(read_calls, 1)

            with mock.patch.dict(os.environ, {"MONGRELKV_STRICT_DISK_REVERIFY": "1"}):
                pc_env = omlx_mk.MongrelKVPageCache()
                self.assertTrue(pc_env.strict_disk_reverify)
                _, raw_env, _ = pc_env.load_verified_summary(
                    "doc1.mkkv", allowed_dir=root, tenant_id="t1"
                )
                self.assertIsNotNone(raw_env)
                self.assertEqual(len(pc_env.path_meta_cache), 0)

            # 7. Tenant isolation: invalidate_tenant('t2') leaves 't1' stat fast path intact.
            prep_t2 = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="doc1.mkkv", tenant_id="t2"),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            hydrate_omlx_prompt_cache(model, [1, 2, 3], prep_t2, page_cache=pc)
            pc.invalidate_tenant("t2")
            hits_t1 = pc.stats["stat_fast_path_hits"]
            prep_t1_still = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="doc1.mkkv", tenant_id="t1"),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            self.assertIsNone(prep_t1_still.raw_blob)
            self.assertEqual(pc.stats["stat_fast_path_hits"], hits_t1 + 1)

            # 7b. invalidate_path("doc2.mkkv") WITHOUT allowed_dir cleanly evicts relative path-meta entry!
            self.assertTrue(
                pc.path_meta_cache.has_matching(
                    lambda k: isinstance(k, tuple) and len(k) >= 2 and str(k[1]).endswith("doc2.mkkv")
                )
            )
            pc.invalidate_path("doc2.mkkv")
            self.assertFalse(
                pc.path_meta_cache.has_matching(
                    lambda k: isinstance(k, tuple) and len(k) >= 2 and str(k[1]).endswith("doc2.mkkv")
                )
            )
            # Re-populate doc2.mkkv in path_meta_cache before testing .raw sidecar tamper eviction below.
            prep_doc2_re = prepare_mongrelkv_injection(
                MongrelKVRequestOptions(page="doc2.mkkv", tenant_id="t1"),
                allowed_dir=root,
                model=model,
                model_key="llama-stat",
                page_cache=pc,
            )
            self.assertIsNotNone(prep_doc2_re.raw_blob)
            self.assertTrue(
                pc.path_meta_cache.has_matching(
                    lambda k: isinstance(k, tuple) and len(k) >= 2 and str(k[1]).endswith("doc2.mkkv")
                )
            )

            # 8. Symlink rejection on stat path (follow_symlinks=False).
            os.symlink(p1, root / "sym_doc1.mkkv")
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="sym_doc1.mkkv", tenant_id="t1"),
                    allowed_dir=root,
                    model=model,
                    model_key="llama-stat",
                    page_cache=pc,
                )

            # 9. Same-size in-place overwrite + mtime restore (os.utime) caught via ctime_ns!
            st_orig = os.stat(p1)
            _time.sleep(0.02)
            corrupt = bytearray(blob1)
            corrupt[0:4] = b"XXXX"
            wfd = os.open(str(p1), os.O_WRONLY)
            try:
                os.write(wfd, bytes(corrupt))
            finally:
                os.close(wfd)
            os.utime(p1, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
            st_after = os.stat(p1)
            self.assertEqual(st_after.st_ino, st_orig.st_ino)
            self.assertEqual(st_after.st_size, st_orig.st_size)
            self.assertEqual(st_after.st_mtime_ns, st_orig.st_mtime_ns)
            self.assertNotEqual(st_after.st_ctime_ns, st_orig.st_ctime_ns)

            ev_before = pc.stats["stat_stale_evictions"]
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(
                        page="doc1.mkkv", tenant_id="t1", expected_sha256=sha1
                    ),
                    allowed_dir=root,
                    model=model,
                    model_key="llama-stat",
                    page_cache=pc,
                )
            self.assertEqual(pc.stats["stat_stale_evictions"], ev_before + 1)

            # 10. .raw sidecar mutation caught via bundle stat identity!
            _time.sleep(0.02)
            (root / "doc2.raw").write_bytes(b"TAMPERED-RAW-SIDECAR!!")
            ev_raw = pc.stats["stat_stale_evictions"]
            with self.assertRaises(InvalidRequestError):
                prepare_mongrelkv_injection(
                    MongrelKVRequestOptions(page="doc2.mkkv", tenant_id="t1"),
                    allowed_dir=root,
                    model=model,
                    model_key="llama-stat",
                    page_cache=pc,
                )
            self.assertEqual(pc.stats["stat_stale_evictions"], ev_raw + 1)
            stats_snap = pc.get_cache_stats()
            self.assertIn("path_meta_cache", stats_snap)
            self.assertIn("stat_fast_path", stats_snap)

            # 11. Atomic immutable_path_cache epoch guard rejects stale resurrection after invalidate_path/invalidate_tenant.
            pc_imm = omlx_mk.MongrelKVPageCache(immutable_page_cache=True)
            ep_before = pc_imm._immutable_epoch("t1")
            pc_imm.invalidate_path("doc2.mkkv")
            self.assertFalse(
                pc_imm._put_immutable_if_epoch_matches(
                    "t1", ep_before, ("root", "doc2.mkkv", "t1", "p", False), SimpleNamespace(), 64
                )
            )
            ep_t1 = pc_imm._immutable_epoch("t1")
            pc_imm.invalidate_tenant("t1")
            self.assertFalse(
                pc_imm._put_immutable_if_epoch_matches(
                    "t1", ep_t1, ("root", "doc2.mkkv", "t1", "p", False), SimpleNamespace(), 64
                )
            )
            self.assertEqual(len(pc_imm.immutable_path_cache), 0)

    def test_scheduler_join_growth_and_retry_rehydrate_mongrelkv(self):
        from collections import deque
        from unittest import mock
        from omlx.request import Request, RequestStatus, SamplingParams
        from omlx.scheduler import Scheduler

        sp = SamplingParams()
        sched = Scheduler.__new__(Scheduler)
        sched.model = SimpleNamespace()
        sched.running = {}
        sched.prefilling = []
        sched._prefill_states = {}
        sched._vlm_mtp_active = set()
        sched._prefix_cache_prepared = set()
        sched._specprefill_active_request_id = None
        sched.requests = {}
        sched.waiting = deque()
        sched._prefill_retry_counts = {}
        sched._memory_requeue_counts = {}

        mk_active = SimpleNamespace(
            total_tokens=100,
            page=SimpleNamespace(n_tokens=100),
            pages=(),
        )
        mk_prefill = SimpleNamespace(
            total_tokens=200,
            page=SimpleNamespace(n_tokens=200),
            pages=(),
        )

        req_banked = Request(
            request_id="r-banked",
            prompt="a",
            sampling_params=sp,
            prompt_token_ids=[1, 2, 3],
            num_prompt_tokens=3,
        )
        req_banked.batch_uid = 10
        req_banked.output_token_ids = [4]
        req_banked.mongrel_kv = mk_active

        req_unbanked = Request(
            request_id="r-unbanked",
            prompt="b",
            sampling_params=sp,
            prompt_token_ids=[1, 2],
            num_prompt_tokens=2,
        )
        req_unbanked.batch_uid = 11
        req_unbanked.mongrel_kv = mk_active

        req_prefill = Request(
            request_id="r-prefill",
            prompt="c",
            sampling_params=sp,
            prompt_token_ids=[1, 2, 3, 4],
            num_prompt_tokens=4,
        )
        req_prefill.mongrel_kv = mk_prefill

        sched.running = {10: req_banked, 11: req_unbanked}
        sched.prefilling = [req_prefill]
        sched._prefill_states["r-prefill"] = SimpleNamespace(
            cache=[], base_size=200, tokens_processed=2
        )
        sched.batch_generator = SimpleNamespace(
            _generation_batch=SimpleNamespace(uids=[10], prompt_cache=[])
        )
        sched.memory_monitor = SimpleNamespace(
            estimate_prompt_kv_bytes=lambda cells, chunk_tokens=1: int(cells)
        )

        captured = {}

        def _fake_join_growth_cells(caches, lengths, joining, *, banked_cells, pending_rows):
            captured["lengths"] = list(lengths)
            captured["joining"] = joining
            captured["banked_cells"] = banked_cells
            captured["pending_rows"] = list(pending_rows)
            return sum(lengths) + joining

        with (
            mock.patch("omlx.scheduler.make_prompt_cache", return_value=[]),
            mock.patch("omlx.scheduler.join_growth_cells", side_effect=_fake_join_growth_cells),
        ):
            out = sched._join_growth_bytes(50)

        # r-banked: 3+1+100=104, r-unbanked: 2+100=102, r-prefill: 4+200=204
        self.assertEqual(captured["lengths"], [104, 102, 204])
        self.assertEqual(captured["banked_cells"], 104)
        self.assertEqual(captured["pending_rows"], [(102, 101), (204, 202)])
        self.assertEqual(out, 104 + 102 + 204 + 50)

        # Retry/reprefill paths must discard _prefix_cache_prepared for MongrelKV requests
        # so the next schedule re-hydrates the pages, while leaving plain requests untouched.
        req_mk_retry = Request(
            request_id="mk-retry", prompt="hi", sampling_params=sp, prompt_token_ids=[1, 2]
        )
        req_mk_retry.mongrel_kv = mk_active
        req_mk_retry.prompt_cache = ["hydrated"]
        req_plain_retry = Request(
            request_id="plain-retry", prompt="hi", sampling_params=sp, prompt_token_ids=[1, 2]
        )
        req_plain_retry.prompt_cache = ["plain"]
        sched._prefix_cache_prepared.update({"mk-retry", "plain-retry"})

        sched._requeue_prefill_retry(req_mk_retry)
        sched._requeue_prefill_retry(req_plain_retry)
        self.assertNotIn("mk-retry", sched._prefix_cache_prepared)
        self.assertTrue(req_mk_retry.bypass_prefix_cache)
        self.assertIsNone(req_mk_retry.prompt_cache)
        self.assertIn("plain-retry", sched._prefix_cache_prepared)

        req_mk_reset = Request(
            request_id="mk-reset", prompt="hi", sampling_params=sp, prompt_token_ids=[1, 2]
        )
        req_mk_reset.mongrel_kv = mk_active
        req_mk_reset.prompt_cache = ["hydrated"]
        sched._prefix_cache_prepared.add("mk-reset")
        sched._reset_request_for_reprefill(req_mk_reset)
        self.assertNotIn("mk-reset", sched._prefix_cache_prepared)
        self.assertEqual(req_mk_reset.status, RequestStatus.WAITING)
        self.assertIsNone(req_mk_reset.prompt_cache)


if __name__ == "__main__":
    unittest.main()
