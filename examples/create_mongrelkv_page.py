#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an oMLX-ready MongrelKV page bundle from a local MLX LLM or VLM.

Writes three sibling files into ``--out-dir``:
  - ``<stem>.mkkv``          Canonical MongrelKV v1/v2 binary KV page
  - ``<stem>.raw``           UTF-8 source document bytes bound by ``content_hash``
  - ``<stem>.manifest.json`` Closed-schema manifest bound to the model's V/O basis
                             fingerprint, combined SHA-256 checksum, optional
                             ``system_prompt_sha256``, and optional HMAC-SHA256

Example:
    python3 examples/create_mongrelkv_page.py \\
        --model /path/to/mlx-gemma4-4bit \\
        --out-dir ./mongrelkv_pages \\
        --stem handbook \\
        --text-file ./handbook.txt \\
        --quant int4_g32 \\
        --last-layer-q8

Serve with oMLX:
    omlx serve --model-dir /path/to/models \\
        --enable-mongrel-kv-dir ./mongrelkv_pages \\
        --mongrel-kv-profiles ./profiles.json

DeepSeek MLA (scope_id=9, 512 c_KV + 64 k_pe = 576d, RoPE-rebase-safe FWHT):
    python3 examples/create_mongrelkv_page.py \\
        --model /path/to/mlx-deepseek \\
        --out-dir ./mongrelkv_pages \\
        --stem project_mem \\
        --text-file ./project_mem.txt \\
        --scope generic_mla \\
        --quant mla_int4_g32_fwht_b512

Clients may inject pages via request body (single ``mongrel_kv.page`` or
multi-page ``mongrel_kv.pages``), opt-in ``X-Mongrel-KV-Page`` HTTP header,
or virtual model aliases defined in ``--mongrel-kv-profiles``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _ensure_omlx_importable() -> None:
    """Allow running directly from an oMLX source checkout without editable install."""
    try:
        import omlx  # noqa: F401
    except ModuleNotFoundError:
        repo_root = Path(__file__).resolve().parents[1]
        if (repo_root / "omlx" / "__init__.py").is_file():
            sys.path.insert(0, str(repo_root))


def _validate_stem(stem: str) -> str:
    cleaned = stem.strip()
    if (
        not cleaned
        or cleaned in (".", "..")
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or Path(cleaned).name != cleaned
    ):
        raise ValueError(
            f"Invalid --stem {stem!r}: must be a single filename stem with no path separators"
        )
    return cleaned


def _write_atomic(path: Path, data: bytes) -> None:
    """Atomically write bytes to ``path`` using a same-directory temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _compute_tokenizer_fingerprint(model_dir: Path) -> str:
    """Compute a stable SHA-256 fingerprint for the local tokenizer files."""
    for candidate in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model"):
        path = model_dir / candidate
        if path.is_file() and not path.is_symlink():
            return hashlib.sha256(path.read_bytes()).hexdigest()
    return "0" * 64


def _resolve_model_base_fingerprint(model_dir: Path) -> tuple[str | None, bool | None]:
    """Resolve ``(vo_basis_sha256, is_oscar_rv_folded)`` matching oMLX verification."""
    from mongrelkv import (
        BASE_FINGERPRINT_FILENAME,
        compute_base_vo_fingerprint,
        read_base_fingerprint,
    )

    fp_file = model_dir / BASE_FINGERPRINT_FILENAME
    if fp_file.exists():
        obj = read_base_fingerprint(model_dir)
        if obj is not None:
            vo_sha = None
            for key in ("vo_basis_sha256", "base_fingerprint", "model_fingerprint"):
                val = obj.get(key)
                if isinstance(val, str) and val.strip():
                    vo_sha = val.strip().lower()
                    break
            is_folded = (
                bool(obj["is_oscar_rv_folded"])
                if obj.get("is_oscar_rv_folded") is not None
                else None
            )
            if vo_sha is None:
                vo_sha = compute_base_vo_fingerprint(model_dir)
            return vo_sha, is_folded
    return compute_base_vo_fingerprint(model_dir), None


def _load_model_and_tokenizer(
    model_dir: Path, *, trust_remote_code: bool = False
) -> tuple[Any, Any, str]:
    """Load an MLX LLM or VLM checkpoint using the same dispatch oMLX uses."""
    from omlx.engine_pool import detect_model_type

    kind = detect_model_type(model_dir)
    if kind == "vlm":
        import mlx_vlm
        from omlx.models.vlm import VLMModelAdapter

        vlm_model, processor = mlx_vlm.load(
            str(model_dir), trust_remote_code=trust_remote_code
        )
        tokenizer = getattr(processor, "tokenizer", processor)
        return VLMModelAdapter(vlm_model), tokenizer, kind

    if kind == "llm":
        from omlx.utils.model_loading import lm_load_compat

        model, tokenizer = lm_load_compat(
            str(model_dir), trust_remote_code=trust_remote_code
        )
        return model, tokenizer, kind

    raise ValueError(
        f"Model at {model_dir} detected as unsupported type {kind!r}; "
        "MongrelKV page creation supports 'llm' and 'vlm' checkpoints only"
    )


def _eval_prompt_cache(prompt_cache: Sequence[Any]) -> None:
    """Evaluate all populated MLX arrays inside a prompt cache in one sync."""
    import mlx.core as mx

    arrays: list[Any] = []

    def _collect(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, mx.array):
            arrays.append(item)
            return
        caches = getattr(item, "caches", None)
        if isinstance(caches, (list, tuple)):
            for child in caches:
                _collect(child)
            return
        state = getattr(item, "state", None)
        if state is not None:
            _collect(state)
            return
        if isinstance(item, (list, tuple)):
            for child in item:
                _collect(child)

    for entry in prompt_cache:
        _collect(entry)
    if arrays:
        mx.eval(*arrays)


def _prefill_prompt_cache(
    model: Any, token_ids: Sequence[int], *, chunk_size: int = 512
) -> list[Any]:
    """Prefill ``token_ids`` into a fresh MLX prompt cache in bounded chunks."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache

    if chunk_size <= 0:
        raise ValueError(f"--chunk-size must be positive, got {chunk_size}")
    if not token_ids:
        raise ValueError("Document tokenized to 0 tokens; cannot build an empty page")

    prompt_cache = (
        list(model.make_cache())
        if hasattr(model, "make_cache") and callable(model.make_cache)
        else list(make_prompt_cache(model))
    )
    for start in range(0, len(token_ids), chunk_size):
        chunk = list(token_ids[start : start + chunk_size])
        _ = model(mx.array([chunk], dtype=mx.int32), cache=prompt_cache)
        _eval_prompt_cache(prompt_cache)
    return prompt_cache


def build_canonical_manifest(
    *,
    raw_bytes: bytes,
    mkkv_bytes: bytes,
    payload_reference: str,
    token_ids: Sequence[int],
    model_dir: Path | None = None,
    vo_basis_sha256: str | None = None,
    is_oscar_rv_folded: bool | None = None,
    tokenizer_fingerprint: str = "0" * 64,
    system_prompt: str | None = None,
    hmac_key: bytes | None = None,
    mla_split: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Build a canonical closed-schema ``MemoryPageManifest`` matching oMLX verification."""
    from mongrelkv import (
        BASE_FINGERPRINT_SCHEMA_V2,
        KvQuantKind,
        compute_combined_page_checksum,
        compute_sha256_hex,
        compute_system_prompt_sha256,
        parse_mkkv,
        sign_manifest_hmac,
    )

    parsed = parse_mkkv(mkkv_bytes, decode_tensors=False)
    if parsed.is_mixed_v2:
        dtype_name = "mixed_v2"
        quant_name = "mixed_v2"
    elif parsed.page_quant == KvQuantKind.BF16:
        dtype_name = "bf16"
        quant_name = "bf16"
    elif parsed.page_quant == KvQuantKind.INT8_G32:
        dtype_name = "int8"
        quant_name = "int8_g32"
    else:
        dtype_name = "int4"
        quant_name = "int4_g32"

    position_contract = (
        f"engine_post_rope:mla_{mla_split[0]}_{mla_split[1]}"
        if parsed.is_mla and mla_split is not None
        else "engine_post_rope"
    )
    manifest: dict[str, Any] = {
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
        "tokenizer_fingerprint": tokenizer_fingerprint,
        "token_ids": [int(t) for t in token_ids],
        "byte_token_map": [[0, 0]],
        "embedder_fingerprint": "0" * 64,
        "representation_kind": "mongrel_kv",
        "model_fingerprint": vo_basis_sha256 or ("0" * 64),
        "adapter_fingerprint": None,
        "layer_set": list(parsed.layer_ids),
        "shape": [len(parsed.layers), parsed.n_tokens, parsed.n_kv_heads],
        "dtype": dtype_name,
        "quantization": quant_name,
        "position_contract": position_contract,
        "payload_reference": payload_reference,
        "checksum": compute_combined_page_checksum(raw_bytes, mkkv_bytes),
        "enable_thinking": False,
        "captured_token_origin": 0,
    }
    if system_prompt is not None:
        manifest["system_prompt_sha256"] = compute_system_prompt_sha256(system_prompt)
    if vo_basis_sha256 is not None:
        base_fp: dict[str, Any] = {
            "schema": BASE_FINGERPRINT_SCHEMA_V2,
            "vo_basis_sha256": vo_basis_sha256,
        }
        if model_dir is not None:
            base_fp["base_model_name_or_path"] = str(model_dir.resolve())
        if is_oscar_rv_folded is not None:
            base_fp["is_oscar_rv_folded"] = is_oscar_rv_folded
        manifest["base_fingerprint"] = base_fp
    if hmac_key is not None:
        manifest["manifest_hmac_hex"] = sign_manifest_hmac(manifest, hmac_key)
    return manifest


def create_mongrelkv_page_bundle(
    *,
    model_dir: Path,
    out_dir: Path,
    stem: str,
    text: str,
    scope: str | None = None,
    quant: str = "int4_g32",
    version: int = 2,
    last_layer_q8: bool = True,
    system_prompt: str | None = None,
    hmac_key: bytes | None = None,
    chunk_size: int = 512,
    trust_remote_code: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Prefill ``text`` with ``model_dir`` and write an oMLX-ready MongrelKV bundle."""
    _ensure_omlx_importable()

    from mongrelkv import (
        KvQuantKind,
        compute_crc32,
        compute_sha256_hex,
        load_mongrelkv_page,
        verify_local_model_base_fingerprint,
    )
    from omlx.mongrelkv import (
        describe_omlx_mongrelkv_capabilities,
        extract_omlx_mkkv_page,
    )

    clean_stem = _validate_stem(stem)
    model_root = model_dir.expanduser().resolve()
    if not model_root.is_dir():
        raise FileNotFoundError(f"Model directory does not exist: {model_root}")

    raw_bytes = text.encode("utf-8")
    if not raw_bytes:
        raise ValueError("Input document text must not be empty")

    model, tokenizer, model_kind = _load_model_and_tokenizer(
        model_root, trust_remote_code=trust_remote_code
    )
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise ValueError(
            f"Model {model_root} (arch={caps.arch_family!r}, model_type={caps.model_type!r}) "
            "does not support MKKV extraction"
        )

    eff_scope = scope or caps.supported_mkkv_scopes[0]
    quant_kind = KvQuantKind.from_str(quant)

    encoded = tokenizer.encode(text)
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    token_ids = [int(t) for t in encoded]
    if not token_ids:
        raise ValueError("Tokenizer produced zero tokens for the supplied text")

    prompt_cache = _prefill_prompt_cache(model, token_ids, chunk_size=chunk_size)
    mkkv_bytes = extract_omlx_mkkv_page(
        model,
        prompt_cache,
        version=version,
        scope=eff_scope,
        quant=quant_kind,
        last_layer_q8=last_layer_q8,
    )

    vo_sha, is_folded = _resolve_model_base_fingerprint(model_root)
    tok_fp = _compute_tokenizer_fingerprint(model_root)

    mkkv_name = f"{clean_stem}.mkkv"
    raw_name = f"{clean_stem}.raw"
    manifest_name = f"{clean_stem}.manifest.json"

    mla_split: tuple[int, int] | None = None
    if eff_scope == "generic_mla" and caps.mla_layers:
        from omlx.mongrelkv import _get_mla_layer_dims, _get_model_layers

        m_layers = _get_model_layers(model)
        if m_layers:
            mla_split = _get_mla_layer_dims(
                getattr(m_layers[caps.mla_layers[0]], "self_attn", None)
            )

    manifest = build_canonical_manifest(
        raw_bytes=raw_bytes,
        mkkv_bytes=mkkv_bytes,
        payload_reference=mkkv_name,
        token_ids=token_ids,
        model_dir=model_root,
        vo_basis_sha256=vo_sha,
        is_oscar_rv_folded=is_folded,
        tokenizer_fingerprint=tok_fp,
        system_prompt=system_prompt,
        hmac_key=hmac_key,
        mla_split=mla_split,
    )

    out_root = out_dir.expanduser().resolve()
    raw_path = out_root / raw_name
    mkkv_path = out_root / mkkv_name
    manifest_path = out_root / manifest_name

    _write_atomic(raw_path, raw_bytes)
    _write_atomic(mkkv_path, mkkv_bytes)
    _write_atomic(
        manifest_path,
        (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8"),
    )

    if verify:
        loaded = load_mongrelkv_page(
            mkkv_name,
            allowed_dir=out_root,
            hmac_key=hmac_key,
            require_manifest=True,
            require_checksum=True,
            require_base_fingerprint=vo_sha is not None,
            expected_system_prompt_sha256=manifest.get("system_prompt_sha256"),
            decode_tensors=False,
        )
        verify_local_model_base_fingerprint(loaded, model_root)

    return {
        "model": str(model_root),
        "model_kind": model_kind,
        "arch_family": caps.arch_family,
        "scope": eff_scope,
        "version": version,
        "quant": manifest["quantization"],
        "layer_set": manifest["layer_set"],
        "n_tokens": len(token_ids),
        "mkkv_path": str(mkkv_path),
        "mkkv_bytes": len(mkkv_bytes),
        "mkkv_sha256": compute_sha256_hex(mkkv_bytes),
        "mkkv_crc32": f"{compute_crc32(mkkv_bytes):08x}",
        "raw_path": str(raw_path),
        "raw_bytes": len(raw_bytes),
        "manifest_path": str(manifest_path),
        "vo_basis_sha256": vo_sha,
        "system_prompt_sha256": manifest.get("system_prompt_sha256"),
        "hmac_signed": "manifest_hmac_hex" in manifest,
        "verified": verify,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build an oMLX-ready MongrelKV page bundle (<stem>.mkkv, <stem>.raw, "
            "and canonical <stem>.manifest.json)."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        required=True,
        help="Path to the local MLX LLM or VLM model directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for the generated .mkkv, .raw, and .manifest.json files.",
    )
    parser.add_argument(
        "--stem",
        default="page",
        help="Output filename stem (default: page).",
    )

    text_group = parser.add_mutually_exclusive_group(required=True)
    text_group.add_argument(
        "--text",
        type=str,
        help="Inline UTF-8 document text to encode into the MongrelKV page.",
    )
    text_group.add_argument(
        "--text-file",
        type=Path,
        help="Path to a UTF-8 document text file to encode into the MongrelKV page.",
    )

    parser.add_argument(
        "--scope",
        type=str,
        default=None,
        help=(
            "MKKV layer scope (e.g. generic_global, generic_mla, fa_5_11_17_23, fa_plus_22, full_0_23). "
            "Defaults to the model's preferred scope."
        ),
    )
    parser.add_argument(
        "--quant",
        choices=(
            "bf16",
            "int8_g32",
            "int4_g32",
            "k_int8_v_int4_g32_fwht",
            "k_int4_v_int4_g32_fwht",
            "mla_int4_g32_fwht",
            "mla_int4_g32_fwht_b512",
        ),
        default="int4_g32",
        help="Base KV/MLA tensor quantization format (default: int4_g32).",
    )
    parser.add_argument(
        "--version",
        type=int,
        choices=(1, 2),
        default=2,
        help="MKKV wire format version: 1=uniform quant, 2=mixed per-layer quant (default: 2).",
    )
    parser.add_argument(
        "--last-layer-q8",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "For MKKV v2, encode the final global layer at int8_g32 while quantizing "
            "earlier layers with --quant (default: --last-layer-q8; pass --no-last-layer-q8 "
            "to keep all layers at --quant)."
        ),
    )
    parser.add_argument(
        "--system-prompt",
        type=str,
        default=None,
        help=(
            "Optional canonical system prompt text to bind into manifest.system_prompt_sha256."
        ),
    )

    hmac_group = parser.add_mutually_exclusive_group(required=False)
    hmac_group.add_argument(
        "--hmac-key",
        type=str,
        default=None,
        help="Optional HMAC-SHA256 signing key string for manifest_hmac_hex.",
    )
    hmac_group.add_argument(
        "--hmac-key-file",
        type=Path,
        default=None,
        help="Optional path to an owner-only (0600) HMAC-SHA256 key file.",
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=512,
        help="Prefill chunk size in tokens (default: 512).",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Allow remote model/tokenizer code when loading the checkpoint.",
    )
    parser.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip post-write round-trip verification via load_mongrelkv_page.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.text_file is not None:
        text = args.text_file.read_text(encoding="utf-8")
    else:
        text = args.text

    hmac_key: bytes | None = None
    if args.hmac_key is not None or args.hmac_key_file is not None:
        _ensure_omlx_importable()
        from omlx.mongrelkv import resolve_mongrel_kv_hmac_key

        hmac_key = resolve_mongrel_kv_hmac_key(
            key_str=args.hmac_key, key_file=args.hmac_key_file
        )

    summary = create_mongrelkv_page_bundle(
        model_dir=args.model,
        out_dir=args.out_dir,
        stem=args.stem,
        text=text,
        scope=args.scope,
        quant=args.quant,
        version=args.version,
        last_layer_q8=bool(args.last_layer_q8),
        system_prompt=args.system_prompt,
        hmac_key=hmac_key,
        chunk_size=args.chunk_size,
        trust_remote_code=bool(args.trust_remote_code),
        verify=not bool(args.no_verify),
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
