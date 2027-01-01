# SPDX-License-Identifier: Apache-2.0
"""Fail-closed MongrelKV integration for oMLX.

Consumes the canonical ``mongrelkv`` wire/security/RoPE package directly
(zero duplicated wire codec code) and hydrates verified ``.mkkv`` v1/v2,
``MHSP`` v1/v2 (Qwen4), and ``CHSP`` v1/v2 (Cascade 3 / Nemotron-H) pages
into oMLX's MLX prompt caches while strictly isolating paged RAM/SSD prefix
caches and leaving discarded sliding-window layers unpolluted.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import math
import os
import stat
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import (
    ArraysCache,
    CacheList,
    KVCache,
    RotatingKVCache,
    make_prompt_cache,
)
from pydantic import ValidationError as PydanticValidationError

try:
    from mlx_vlm.models import cache as _vlm_cache
except ImportError:
    _vlm_cache = None

_KV_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        KVCache,
        getattr(_vlm_cache, "KVCache", None) if _vlm_cache is not None else None,
    )
    if t is not None
)
_ROTATING_KV_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        RotatingKVCache,
        getattr(_vlm_cache, "RotatingKVCache", None)
        if _vlm_cache is not None
        else None,
    )
    if t is not None
)
_ARRAYS_CACHE_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        ArraysCache,
        getattr(_vlm_cache, "ArraysCache", None) if _vlm_cache is not None else None,
    )
    if t is not None
)
_CACHE_LIST_TYPES: tuple[type, ...] = tuple(
    t
    for t in (
        CacheList,
        getattr(_vlm_cache, "CacheList", None) if _vlm_cache is not None else None,
    )
    if t is not None
)


def _is_rotating_kv_cache(entry: Any) -> bool:
    return isinstance(entry, _ROTATING_KV_CACHE_TYPES)


def _is_plain_kv_cache(entry: Any) -> bool:
    return isinstance(entry, _KV_CACHE_TYPES) and not _is_rotating_kv_cache(entry)


def _is_any_kv_cache(entry: Any) -> bool:
    return isinstance(entry, _KV_CACHE_TYPES) or _is_rotating_kv_cache(entry)


def _is_arrays_cache(entry: Any) -> bool:
    return isinstance(entry, _ARRAYS_CACHE_TYPES)


def _is_cache_list(entry: Any) -> bool:
    return isinstance(entry, _CACHE_LIST_TYPES)


from .api.shared_models import (
    MAX_PAGES_PER_REQUEST,
    MongrelKVPageSpec,
    MongrelKVRequestOptions,
)
from .exceptions import InvalidRequestError

try:
    from mongrelkv import (
        CHSP_MAGIC,
        HYBRID_ENVELOPE_BYTES,
        HYBRID_FLAG_RECURRENT_QUANT_BF16,
        HYBRID_FLAG_RECURRENT_QUANT_INT8_G32,
        HYBRID_STATE_PAGE_VERSION_V1,
        HYBRID_STATE_PAGE_VERSION_V2,
        MHSP_INDEXER_RING_ENTRIES,
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_MAGIC,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        SCOPE_LAYERS,
        CascadeAttnLayer,
        CascadeHeader,
        CascadeKvType,
        CascadeMambaLayer,
        CascadeStatePage,
        HybridEnvelope,
        HybridRecurrentQuant,
        KvQuantKind,
        LoadedMongrelKVPage,
        MongrelKVCompatibilityError,
        MongrelKVError,
        MongrelKVPage,
        MongrelKVSecurityError,
        MongrelKVValidationError,
        Qwen4GdnState,
        Qwen4Header,
        Qwen4IndexerState,
        Qwen4KvType,
        Qwen4LayerRow,
        Qwen4LayerState,
        Qwen4StatePage,
        compute_mongrelkv_cache_key,
        encode_chsp,
        encode_hybrid_kv_tensor,
        encode_mhsp,
        encode_mkkv_v1,
        encode_mkkv_v2,
        estimate_parsed_page_expanded_bytes,
        extract_chat_system_prompt,
        load_mongrelkv_page,
        parse_mongrelkv_page,
        parse_mongrelkv_page_metadata,
        parse_strict_json_object,
        rebase_partial_rope_keys,
        resolve_max_decoded_bytes,
        resolve_mongrelkv_page_path,
        validate_hybrid_kv_bytes,
        validate_mkkv_tensor_bytes,
        validate_recurrent_state_bytes,
        verify_blob_digests,
        verify_effective_system_prompt,
        verify_local_model_base_fingerprint,
        verify_page_security,
    )

    HAS_MONGRELKV = True
except ImportError:
    HAS_MONGRELKV = False
    CHSP_MAGIC = b"CHSP"
    HYBRID_ENVELOPE_BYTES = 152
    HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004
    HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
    HYBRID_STATE_PAGE_VERSION_V1 = 1
    HYBRID_STATE_PAGE_VERSION_V2 = 2
    MHSP_INDEXER_RING_ENTRIES = 64
    MHSP_LAYER_TYPE_GDN = 1
    MHSP_LAYER_TYPE_QSA = 2
    MHSP_LAYER_TYPE_MTP = 3
    MHSP_MAGIC = b"MHSP"
    MHSP_PRESENCE_KV = 0x01
    MHSP_PRESENCE_INDEXER = 0x02
    MHSP_PRESENCE_GDN = 0x04
    MHSP_PRESENCE_CONV = 0x08
    SCOPE_LAYERS = {}
    CascadeAttnLayer = None
    CascadeHeader = None
    CascadeKvType = None
    CascadeMambaLayer = None
    CascadeStatePage = None
    HybridEnvelope = None
    HybridRecurrentQuant = None
    KvQuantKind = None
    LoadedMongrelKVPage = None
    MongrelKVCompatibilityError = ValueError
    MongrelKVError = ValueError
    MongrelKVPage = None
    MongrelKVSecurityError = ValueError
    MongrelKVValidationError = ValueError
    Qwen4GdnState = None
    Qwen4Header = None
    Qwen4IndexerState = None
    Qwen4KvType = None
    Qwen4LayerRow = None
    Qwen4LayerState = None
    Qwen4StatePage = None
    compute_mongrelkv_cache_key = None
    encode_chsp = None
    encode_hybrid_kv_tensor = None
    encode_mhsp = None
    encode_mkkv_v1 = None
    encode_mkkv_v2 = None
    estimate_parsed_page_expanded_bytes = None
    extract_chat_system_prompt = None
    load_mongrelkv_page = None
    parse_mongrelkv_page = None
    parse_mongrelkv_page_metadata = None
    parse_strict_json_object = None
    rebase_partial_rope_keys = None
    resolve_max_decoded_bytes = None
    resolve_mongrelkv_page_path = None
    validate_hybrid_kv_bytes = None
    validate_mkkv_tensor_bytes = None
    validate_recurrent_state_bytes = None
    verify_blob_digests = None
    verify_effective_system_prompt = None
    verify_local_model_base_fingerprint = None
    verify_page_security = None

logger = logging.getLogger(__name__)

DEFAULT_DIGEST_CACHE_MAX_ENTRIES = 64
DEFAULT_DIGEST_CACHE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024
DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES = 16
DEFAULT_IMMUTABLE_CACHE_MAX_BYTES = 64 * 1024 * 1024
DEFAULT_HYDRATED_CACHE_MAX_ENTRIES = 16
DEFAULT_HYDRATED_CACHE_MAX_BYTES = 2 * 1024 * 1024 * 1024

MONGRELKV_SALT_PREFIX = "mongrelkv:"
STANDARD_SALT_PREFIX = "standard:"
MAX_HMAC_KEY_BYTES = 4096
MAX_PROFILES_FILE_BYTES = 1 * 1024 * 1024
MONGREL_KV_PAGE_HEADER = "X-Mongrel-KV-Page"
GENERIC_GLOBAL_SCOPE = "generic_global"
GENERIC_MLA_SCOPE = "generic_mla"
MAX_GENERIC_GLOBAL_LAYERS = 64
MAX_INLINE_PREPARED_RAW_BYTES = 64 * 1024 * 1024
_MLA_B512_ROT_DIM = 512
_MLA_B512_HEAD_DIM = 576
_DISABLED_EFFORTS = frozenset({"none", "off"})
_DISABLED_THINKING_MODES = frozenset({"disabled", "off", "none"})
_BUDGET_KEYS = (
    "reasoning_max_tokens",
    "reasoning_budget",
    "reasoning_budget_tokens",
    "thinking_budget",
    "thinking_token_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "budget_tokens",
)


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC key from a regular owner-only (0600) file <= 4096 bytes (fail closed)."""
    p = Path(path)
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked HMAC key file: {p}") from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise ValueError(f"HMAC key file is not a regular file: {p}") from exc
        raise ValueError(f"Cannot open HMAC key file {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"HMAC key file is not a regular file: {p}")
        if hasattr(os, "getuid") and st.st_uid != os.getuid():
            raise ValueError(f"HMAC key file must be owned by the current user: {p}")
        if (st.st_mode & 0o077) != 0:
            raise ValueError(
                f"HMAC key file must have owner-only permissions (0600): {p}"
            )
        if st.st_size > MAX_HMAC_KEY_BYTES:
            raise ValueError(
                f"HMAC key file size {st.st_size} exceeds {MAX_HMAC_KEY_BYTES}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(MAX_HMAC_KEY_BYTES + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > MAX_HMAC_KEY_BYTES:
        raise ValueError(
            f"HMAC key file exceeded {MAX_HMAC_KEY_BYTES}-byte limit during read"
        )
    key = data.strip(b" \t\r\n")
    if not key:
        raise ValueError(f"HMAC key file is empty: {p}")
    return key


def resolve_mongrel_kv_hmac_key(
    *, key_str: str | None = None, key_file: str | Path | None = None
) -> bytes | None:
    """Resolve optional CLI HMAC key from `--mongrel-kv-hmac-key-file` (preferred) or `--mongrel-kv-hmac-key`."""
    has_str = isinstance(key_str, str) and bool(key_str)
    has_file = key_file is not None and bool(str(key_file).strip())
    if has_str and has_file:
        raise ValueError(
            "Specify at most one of --mongrel-kv-hmac-key-file or --mongrel-kv-hmac-key"
        )
    if has_file:
        assert key_file is not None
        return load_hmac_key_file(key_file)
    if has_str:
        assert key_str is not None
        return key_str.encode("utf-8")
    return None


@dataclass(frozen=True)
class MongrelKVProfile:
    """Server-side virtual model alias bound to an underlying model and default MongrelKV spec."""

    alias: str
    model: str
    mongrel_kv: MongrelKVRequestOptions
    disable_thinking: bool = True

    def to_summary_dict(self) -> dict[str, Any]:
        specs = self.mongrel_kv.resolved_page_specs()
        return {
            "alias": self.alias,
            "model": self.model,
            "page_count": len(specs),
            "disable_thinking": self.disable_thinking,
        }


_PROFILE_ALLOWED_KEYS = frozenset(
    {
        "model",
        "page",
        "pages",
        "pos_offset",
        "disable_thinking",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "expected_base_fingerprint",
        "expected_tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "strict_bolt_geometry",
        "tenant_id",
    }
)


def _read_bounded_regular_config(path: str | Path, max_bytes: int, label: str) -> bytes:
    """Read a non-symlinked regular config file up to `max_bytes` (fail closed)."""
    p = Path(path).expanduser()
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(str(p), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(f"Refusing symlinked {label}: {p}") from exc
        if exc.errno in (errno.ENXIO, errno.EISDIR):
            raise ValueError(f"{label} is not a regular file: {p}") from exc
        raise ValueError(f"Cannot open {label} {p}: {exc}") from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"{label} is not a regular file: {p}")
        if st.st_size > max_bytes:
            raise ValueError(
                f"{label} size {st.st_size} exceeds {max_bytes}-byte limit"
            )
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        raise ValueError(f"{label} exceeded {max_bytes}-byte limit during read")
    return data


def _validate_relative_page_token(raw: str, *, field_name: str) -> str:
    """Reject empty, control-char, absolute, or path-traversing page filenames early."""
    if not isinstance(raw, str):
        raise InvalidRequestError(f"{field_name} entry must be a string", field=field_name)
    cleaned = raw.strip()
    if not cleaned:
        raise InvalidRequestError(f"{field_name} contains an empty page name", field=field_name)
    if "\x00" in cleaned or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in cleaned):
        raise InvalidRequestError(
            f"{field_name} contains invalid control characters", field=field_name
        )
    if cleaned.startswith("/") or cleaned.startswith("\\") or "\\" in cleaned:
        raise InvalidRequestError(
            f"{field_name} must be a relative path confined to mongrel_kv_dir: {cleaned!r}",
            field=field_name,
        )
    parts = cleaned.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise InvalidRequestError(
            f"{field_name} path traversal or empty segment rejected: {cleaned!r}",
            field=field_name,
        )
    return cleaned


def load_mongrel_kv_profiles(
    path: str | Path,
    *,
    allowed_dir: str | Path | None = None,
    hmac_key: bytes | str | None = None,
) -> dict[str, MongrelKVProfile]:
    """Load and fail-closed validate `--mongrel-kv-profiles <JSON_PATH>` alias bindings."""
    if not HAS_MONGRELKV:
        raise ValueError(
            "MongrelKV profiles require the 'mongrelkv' package to be installed"
        )
    if allowed_dir is None or not str(allowed_dir).strip():
        raise ValueError(
            "--mongrel-kv-profiles requires --enable-mongrel-kv-dir to be configured"
        )
    allowed_root = Path(allowed_dir).expanduser()
    if not allowed_root.is_dir():
        raise ValueError(
            f"mongrel_kv_dir does not exist or is not a directory: {allowed_dir}"
        )

    raw_bytes = _read_bounded_regular_config(
        path, MAX_PROFILES_FILE_BYTES, "MongrelKV profiles file"
    )
    try:
        parsed = parse_strict_json_object(raw_bytes, "MongrelKV profiles JSON")
    except Exception as exc:
        raise ValueError(f"Invalid MongrelKV profiles JSON ({path}): {exc}") from exc
    if not parsed:
        raise ValueError(f"MongrelKV profiles file {path} must define at least one alias")

    profiles: dict[str, MongrelKVProfile] = {}
    for raw_alias, raw_cfg in parsed.items():
        if not isinstance(raw_alias, str) or not raw_alias.strip() or raw_alias != raw_alias.strip():
            raise ValueError(
                f"Invalid MongrelKV profile alias name {raw_alias!r}: must be a non-empty trimmed string"
            )
        if not isinstance(raw_cfg, Mapping):
            raise ValueError(
                f"MongrelKV profile {raw_alias!r} must be a JSON object"
            )
        unknown = sorted(set(raw_cfg.keys()) - _PROFILE_ALLOWED_KEYS)
        if unknown:
            raise ValueError(
                f"MongrelKV profile {raw_alias!r} has unknown field(s): {unknown}"
            )
        target_model = raw_cfg.get("model")
        if not isinstance(target_model, str) or not target_model.strip():
            raise ValueError(
                f"MongrelKV profile {raw_alias!r} requires a non-empty string 'model'"
            )
        disable_thinking = raw_cfg.get("disable_thinking", True)
        if not isinstance(disable_thinking, bool):
            raise ValueError(
                f"MongrelKV profile {raw_alias!r} field 'disable_thinking' must be a boolean"
            )
        mk_payload = {
            k: v
            for k, v in raw_cfg.items()
            if k not in ("model", "disable_thinking")
        }
        try:
            mk_opts = MongrelKVRequestOptions.model_validate(mk_payload)
        except PydanticValidationError as exc:
            raise ValueError(
                f"Invalid MongrelKV page spec in profile {raw_alias!r}: {exc}"
            ) from exc

        loaded_pages: list[Any] = []
        specs = mk_opts.resolved_page_specs()
        for spec in specs:
            try:
                _validate_relative_page_token(spec.page, field_name="mongrel_kv_profiles")
                resolve_mongrelkv_page_path(spec.page, allowed_root)
                loaded = load_mongrelkv_page(
                    spec.page,
                    allowed_dir=allowed_root,
                    expected_crc32=spec.expected_crc32,
                    expected_sha256=spec.expected_sha256,
                    expected_system_prompt_sha256=spec.expected_system_prompt_sha256,
                    expected_base_fingerprint=spec.expected_base_fingerprint,
                    expected_tokenizer_fingerprint=spec.expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=spec.expected_adapter_fingerprint,
                    hmac_key=hmac_key,
                    strict_bolt_geometry=bool(spec.strict_bolt_geometry),
                    decode_tensors=False,
                    decode_recurrent_states=False,
                    validate_numeric=False,
                )
            except (InvalidRequestError, MongrelKVError) as exc:
                raise ValueError(
                    f"MongrelKV profile {raw_alias!r} references invalid or missing page "
                    f"{spec.page!r}: {exc}"
                ) from exc
            loaded_pages.append(loaded)

        if len(loaded_pages) > 1:
            try:
                _validate_composed_pages_compatibility(loaded_pages)
                prev_end: int | None = None
                for idx, (spec, ld) in enumerate(zip(specs, loaded_pages)):
                    n_tok = (
                        int(ld.page.n_tokens)
                        if hasattr(ld.page, "n_tokens")
                        else int(ld.page.envelope.n_pos)
                    )
                    if idx == 0:
                        off = 0 if spec.pos_offset is None else int(spec.pos_offset)
                    else:
                        assert prev_end is not None
                        off = prev_end if spec.pos_offset is None else int(spec.pos_offset)
                        if off < prev_end:
                            raise MongrelKVCompatibilityError(
                                f"Overlapping or non-monotonic pos_offset for pages[{idx}] "
                                f"({spec.page!r}): got {off}, minimum allowed is {prev_end}"
                            )
                        if off > prev_end:
                            raise MongrelKVCompatibilityError(
                                f"Non-contiguous gapped pos_offset for pages[{idx}] "
                                f"({spec.page!r}): got {off}, expected exact contiguous offset {prev_end} "
                                "(or omit pos_offset to auto-chain sequentially)"
                            )
                    prev_end = off + n_tok
            except MongrelKVError as exc:
                raise ValueError(
                    f"MongrelKV profile {raw_alias!r} has invalid multi-page composition: {exc}"
                ) from exc

        profiles[raw_alias] = MongrelKVProfile(
            alias=raw_alias,
            model=target_model.strip(),
            mongrel_kv=mk_opts,
            disable_thinking=disable_thinking,
        )
    return profiles


def parse_mongrel_kv_page_header(
    header_values: str | Sequence[str] | None,
) -> MongrelKVRequestOptions | None:
    """Parse opt-in `X-Mongrel-KV-Page` HTTP header (single or comma-separated filenames)."""
    if header_values is None:
        return None
    if isinstance(header_values, str):
        raw_items = [header_values]
    else:
        raw_items = list(header_values)
        if not raw_items:
            return None

    pages: list[str] = []
    for raw_val in raw_items:
        if not isinstance(raw_val, str) or not raw_val.strip():
            raise InvalidRequestError(
                f"{MONGREL_KV_PAGE_HEADER} header must not be empty",
                field=MONGREL_KV_PAGE_HEADER,
            )
        for seg in raw_val.split(","):
            pages.append(
                _validate_relative_page_token(seg, field_name=MONGREL_KV_PAGE_HEADER)
            )
    if not pages:
        raise InvalidRequestError(
            f"{MONGREL_KV_PAGE_HEADER} header must contain at least one page",
            field=MONGREL_KV_PAGE_HEADER,
        )
    if len(pages) > MAX_PAGES_PER_REQUEST:
        raise InvalidRequestError(
            f"{MONGREL_KV_PAGE_HEADER} specifies {len(pages)} pages, exceeding "
            f"MAX_PAGES_PER_REQUEST ({MAX_PAGES_PER_REQUEST})",
            field=MONGREL_KV_PAGE_HEADER,
        )
    if len(pages) == 1:
        return MongrelKVRequestOptions(page=pages[0], pos_offset=0)
    return MongrelKVRequestOptions(
        pages=[MongrelKVPageSpec(page=p) for p in pages]
    )


def resolve_effective_mongrel_kv_options(
    *,
    body_options: MongrelKVRequestOptions | None,
    header_options: MongrelKVRequestOptions | None,
    profile: MongrelKVProfile | None,
    profile_alias: str | None = None,
) -> MongrelKVRequestOptions | None:
    """Resolve effective MongrelKV options from body, header, or profile; fail closed on conflicts."""
    if body_options is not None and header_options is not None:
        raise InvalidRequestError(
            f"{MONGREL_KV_PAGE_HEADER} header conflicts with explicit mongrel_kv request body fields",
            field="mongrel_kv",
        )
    if profile is not None and body_options is not None:
        alias_label = profile_alias or profile.alias
        raise InvalidRequestError(
            f"Explicit mongrel_kv request fields conflict with MongrelKV profile alias {alias_label!r}",
            field="mongrel_kv",
        )
    if profile is not None and header_options is not None:
        alias_label = profile_alias or profile.alias
        raise InvalidRequestError(
            f"{MONGREL_KV_PAGE_HEADER} header conflicts with MongrelKV profile alias {alias_label!r}",
            field="mongrel_kv",
        )
    if body_options is not None:
        return body_options
    if header_options is not None:
        return header_options
    if profile is not None:
        return profile.mongrel_kv
    return None


@dataclass(frozen=True)
class MongrelKVCapabilities:
    """Dynamic MongrelKV + Hybrid capability summary for a loaded MLX model."""

    arch_family: str
    model_type: str
    supports_mkkv: bool
    supports_mhsp: bool
    supports_chsp: bool
    supports_inject: bool
    supports_extract: bool
    is_looped: bool
    concrete_layers: int
    global_layers: tuple[int, ...] = ()
    swa_layers: tuple[int, ...] = ()
    gdn_layers: tuple[int, ...] = ()
    mamba2_layers: tuple[int, ...] = ()
    mla_layers: tuple[int, ...] = ()
    ple_layer_index: int | None = None
    supported_mkkv_scopes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "arch_family": self.arch_family,
            "model_type": self.model_type,
            "supports_mkkv": self.supports_mkkv,
            "supports_mhsp": self.supports_mhsp,
            "supports_chsp": self.supports_chsp,
            "supports_inject": self.supports_inject,
            "supports_extract": self.supports_extract,
            "is_looped": self.is_looped,
            "concrete_layers": self.concrete_layers,
            "global_layers": list(self.global_layers),
            "swa_layers": list(self.swa_layers),
            "gdn_layers": list(self.gdn_layers),
            "mamba2_layers": list(self.mamba2_layers),
            "mla_layers": list(self.mla_layers),
            "ple_layer_index": self.ple_layer_index,
            "supported_mkkv_scopes": list(self.supported_mkkv_scopes),
        }


@dataclass(frozen=True)
class MongrelKVHydrationSummary:
    """Summary returned after hydrating a MongrelKV page (or composition) into MLX caches."""

    format: str
    n_tokens: int
    pos_offset: int
    populated_layers: tuple[int, ...]
    untouched_swa_layers: tuple[int, ...] = ()
    recurrent_layers: tuple[int, ...] = ()
    mtp_kv_present: bool = False
    last_hidden: mx.array | None = None
    last_h_nextn: mx.array | None = None
    extra_metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PreparedMongrelKVPage:
    """One verified, immutable page entry inside a PreparedMongrelKVInjection."""

    loaded: Any
    pos_offset: int
    page_ref: str
    raw_blob: bytes | None = None
    raw_blob_loader: Callable[[], bytes] | None = None
    policy_digest: str = ""

    @property
    def page(self) -> Any:
        return self.loaded.page

    @property
    def page_sha256(self) -> str:
        return str(self.loaded.sha256)

    @property
    def n_tokens(self) -> int:
        p = self.loaded.page
        return int(p.n_tokens) if hasattr(p, "n_tokens") else int(p.envelope.n_pos)


@dataclass(frozen=True)
class PreparedMongrelKVInjection:
    """Verified, immutable MongrelKV injection payload (single or multi-page) attached to a Request."""

    loaded: Any
    pos_offset: int
    cache_salt: str
    page_ref: str
    tenant_id: str | None = None
    is_pure_gqa: bool = False
    raw_blob: bytes | None = None
    raw_blob_loader: Callable[[], bytes] | None = None
    policy_digest: str = ""
    model_key: Any = None
    page_cache: Any = None
    pages: tuple[PreparedMongrelKVPage, ...] = ()
    max_decoded_bytes: int | None = None

    @property
    def page(self) -> Any:
        return self.loaded.page

    @property
    def page_sha256(self) -> str:
        return str(self.loaded.sha256)

    @property
    def resolved_pages(self) -> tuple[PreparedMongrelKVPage, ...]:
        if self.pages:
            return self.pages
        return (
            PreparedMongrelKVPage(
                loaded=self.loaded,
                pos_offset=self.pos_offset,
                page_ref=self.page_ref,
                raw_blob=self.raw_blob,
                raw_blob_loader=self.raw_blob_loader,
                policy_digest=self.policy_digest,
            ),
        )

    @property
    def is_multi_page(self) -> bool:
        return len(self.resolved_pages) > 1

    @property
    def total_page_tokens(self) -> int:
        return sum(p.n_tokens for p in self.resolved_pages)


def escape_untrusted_cache_salt(cache_salt: str | None) -> str | None:
    """Escape caller-supplied cache salts starting with the MongrelKV namespace prefix."""
    if cache_salt is None:
        return None
    if cache_salt.startswith(MONGRELKV_SALT_PREFIX):
        return f"{STANDARD_SALT_PREFIX}{cache_salt}"
    return cache_salt


def normalize_mongrel_kv_request(
    mongrel_kv: MongrelKVRequestOptions | Mapping[str, Any] | None,
    mongrel_kv_page: str | None = None,
    mongrel_kv_pos_offset: int | None = None,
) -> MongrelKVRequestOptions | None:
    """Normalize structured (single or multi-page) and flat request fields, failing closed on contradictions."""
    if mongrel_kv is None and mongrel_kv_page is None and mongrel_kv_pos_offset is None:
        return None

    if mongrel_kv is not None:
        try:
            opts = (
                mongrel_kv
                if isinstance(mongrel_kv, MongrelKVRequestOptions)
                else MongrelKVRequestOptions.model_validate(mongrel_kv)
            )
        except PydanticValidationError as exc:
            raise InvalidRequestError(str(exc), field="mongrel_kv") from exc
        if opts.pages is not None:
            if mongrel_kv_page is not None or mongrel_kv_pos_offset is not None:
                raise InvalidRequestError(
                    "mongrel_kv_page and mongrel_kv_pos_offset cannot be combined with mongrel_kv.pages",
                    field="mongrel_kv",
                )
            return opts
        if mongrel_kv_page is not None and mongrel_kv_page != opts.page:
            raise InvalidRequestError(
                "mongrel_kv_page conflicts with mongrel_kv.page",
                field="mongrel_kv",
            )
        if (
            mongrel_kv_pos_offset is not None
            and mongrel_kv_pos_offset != opts.pos_offset
        ):
            raise InvalidRequestError(
                "mongrel_kv_pos_offset conflicts with mongrel_kv.pos_offset",
                field="mongrel_kv",
            )
        return opts

    if mongrel_kv_page is None:
        raise InvalidRequestError(
            "mongrel_kv_pos_offset requires mongrel_kv or mongrel_kv_page",
            field="mongrel_kv",
        )
    try:
        return MongrelKVRequestOptions(
            page=mongrel_kv_page,
            pos_offset=0 if mongrel_kv_pos_offset is None else mongrel_kv_pos_offset,
        )
    except PydanticValidationError as exc:
        raise InvalidRequestError(str(exc), field="mongrel_kv") from exc


def extract_anthropic_system_prompt(system: Any) -> str | None:
    """Extract canonical plain-text system prompt from Anthropic Messages API ``system``.

    Fails closed on any non-text or malformed block so non-text content cannot
    smuggle past ``system_prompt_sha256`` verification.
    """
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: list[str] = []
        for item in system:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                block_type = item.get("type")
                text = item.get("text")
                if block_type != "text" or not isinstance(text, str):
                    raise InvalidRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification",
                        field="system",
                    )
                parts.append(text)
            else:
                block_type = getattr(item, "type", None)
                text = getattr(item, "text", None)
                if block_type != "text" or not isinstance(text, str):
                    raise InvalidRequestError(
                        "Unsupported non-text or malformed Anthropic system block "
                        "for MongrelKV verification",
                        field="system",
                    )
                parts.append(text)
        return "\n".join(parts)
    raise InvalidRequestError(
        "Unsupported Anthropic system prompt shape for MongrelKV verification",
        field="system",
    )


_MEDIA_BLOCK_TYPES = frozenset(
    {
        "image",
        "image_url",
        "input_image",
        "video",
        "video_url",
        "input_video",
        "audio",
        "audio_url",
        "input_audio",
        "document",
        "file",
    }
)


def _content_contains_media(content: Any) -> bool:
    if content is None or isinstance(content, str):
        return False
    if isinstance(content, Mapping):
        block_type = content.get("type")
        if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
            return True
        for media_key in (
            "image_url",
            "video_url",
            "input_audio",
            "image",
            "video",
            "audio",
        ):
            if content.get(media_key) is not None:
                return True
        nested = content.get("content")
        return _content_contains_media(nested) if nested is not None else False
    if isinstance(content, (list, tuple)):
        return any(_content_contains_media(item) for item in content)
    block_type = getattr(content, "type", None)
    if isinstance(block_type, str) and block_type.lower() in _MEDIA_BLOCK_TYPES:
        return True
    for media_attr in (
        "image_url",
        "video_url",
        "input_audio",
        "image",
        "video",
        "audio",
    ):
        if getattr(content, media_attr, None) is not None:
            return True
    nested = getattr(content, "content", None)
    return _content_contains_media(nested) if nested is not None else False


def messages_contain_multimodal_media(messages: Sequence[Any] | None) -> bool:
    """Return True if any OpenAI or Anthropic message carries multimodal media."""
    if not messages:
        return False
    for msg in messages:
        if isinstance(msg, Mapping):
            for key in ("images", "videos", "audios"):
                if msg.get(key):
                    return True
            if _content_contains_media(msg.get("content")):
                return True
        else:
            for attr in ("images", "videos", "audios"):
                if getattr(msg, attr, None):
                    return True
            if _content_contains_media(getattr(msg, "content", None)):
                return True
    return False


def validate_chat_system_messages(messages: Sequence[Any] | None) -> None:
    """Fail closed if any OpenAI system/developer message contains non-text parts."""
    if not messages:
        return
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None or isinstance(content, str):
            continue
        if isinstance(content, list):
            for part in content:
                if isinstance(part, str):
                    continue
                if isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
        else:
            raise InvalidRequestError(
                "Unsupported system message content shape for MongrelKV verification",
                field="messages",
            )


def extract_effective_chat_system_prompt(messages: Sequence[Any] | None) -> str:
    """Extract canonical chat system+developer prompt text (fail closed on non-text blocks)."""
    if not messages:
        return ""
    parts: list[str] = []
    for msg in messages:
        role = (
            msg.get("role") if isinstance(msg, Mapping) else getattr(msg, "role", None)
        )
        if role not in ("system", "developer"):
            continue
        content = (
            msg.get("content")
            if isinstance(msg, Mapping)
            else getattr(msg, "content", None)
        )
        if content is None:
            parts.append("")
        elif isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            frags: list[str] = []
            for part in content:
                if isinstance(part, str):
                    frags.append(part)
                elif isinstance(part, Mapping):
                    if part.get("type") not in ("text", "input_text") or not isinstance(
                        part.get("text"), str
                    ):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                    frags.append(part["text"])
                else:
                    if getattr(part, "type", None) not in (
                        "text",
                        "input_text",
                    ) or not isinstance(getattr(part, "text", None), str):
                        raise InvalidRequestError(
                            "Unsupported non-text system message content block "
                            "for MongrelKV verification",
                            field="messages",
                        )
                    frags.append(part.text)
            parts.append("".join(frags))
        else:
            raise InvalidRequestError(
                "Unsupported system message content shape for MongrelKV verification",
                field="messages",
            )
    return "\n".join(parts)


def reject_unsupported_mongrel_kv_fields(
    request: Any, *, endpoint: str = "/v1/responses"
) -> None:
    """Fail closed when MongrelKV fields are passed to an unsupported endpoint."""
    extra = getattr(request, "model_extra", None)
    for key in (
        "mongrel_kv",
        "mongrel_kv_page",
        "mongrel_kv_pages",
        "mongrel_kv_pos_offset",
    ):
        val = getattr(request, key, None)
        if val is None and isinstance(extra, Mapping):
            val = extra.get(key)
        if val is not None:
            raise InvalidRequestError(
                f"MongrelKV injection is not supported on {endpoint}; "
                "use /v1/chat/completions, /v1/completions, or /v1/messages",
                field="mongrel_kv",
            )


def enforce_mongrel_kv_thinking_disabled(
    request: Any,
    *,
    enable_thinking: bool | None = None,
    chat_template_kwargs: Any = None,
    thinking_type: str | None = None,
    engine_enable_thinking: bool | None = None,
    is_completions: bool = False,
) -> None:
    """Fail closed on ANY client or server thinking/reasoning/effort/budget control."""

    def _get(obj: Any, key: str) -> Any:
        if obj is None:
            return None
        if isinstance(obj, Mapping):
            return obj.get(key)
        val = getattr(obj, key, None)
        if val is None:
            extra = getattr(obj, "model_extra", None)
            if isinstance(extra, Mapping):
                val = extra.get(key)
        return val

    for et_val in (_get(request, "enable_thinking"), enable_thinking):
        if et_val is not None and et_val is not False:
            raise InvalidRequestError(
                "MongrelKV pages require enable_thinking=false",
                field="enable_thinking",
            )
    if _get(request, "preserve_thinking") not in (None, False):
        raise InvalidRequestError(
            "MongrelKV pages require preserve_thinking=false",
            field="preserve_thinking",
        )

    for eff_key in ("reasoning_effort", "effort", "effort_name"):
        eff_val = _get(request, eff_key)
        if eff_val is not None:
            if not isinstance(eff_val, str) or eff_val.strip().lower() not in _DISABLED_EFFORTS:
                raise InvalidRequestError(
                    f"MongrelKV pages require reasoning/thinking disabled (got {eff_key}={eff_val!r})",
                    field=eff_key,
                )

    tm_val = _get(request, "thinking_mode")
    if tm_val is not None and tm_val is not False:
        if (
            not isinstance(tm_val, str)
            or tm_val.strip().lower() not in _DISABLED_THINKING_MODES
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require thinking_mode disabled (got {tm_val!r})",
                field="thinking_mode",
            )

    for bkey in _BUDGET_KEYS:
        if _get(request, bkey) is not None:
            raise InvalidRequestError(
                f"MongrelKV pages cannot be combined with {bkey}",
                field=bkey,
            )

    ct_explicit_false = False
    for ctk_src in (_get(request, "chat_template_kwargs"), chat_template_kwargs):
        if ctk_src is None:
            continue
        if not isinstance(ctk_src, Mapping):
            raise InvalidRequestError(
                "chat_template_kwargs must be a JSON object when using MongrelKV",
                field="chat_template_kwargs",
            )
        if "enable_thinking" in ctk_src:
            ct_val = ctk_src.get("enable_thinking")
            if ct_val is False:
                ct_explicit_false = True
            elif ct_val is not None:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.enable_thinking=false",
                    field="chat_template_kwargs",
                )
        if ctk_src.get("preserve_thinking") not in (None, False):
            raise InvalidRequestError(
                "MongrelKV pages require chat_template_kwargs.preserve_thinking=false",
                field="chat_template_kwargs",
            )
        ct_tm = ctk_src.get("thinking_mode")
        if ct_tm is not None and ct_tm is not False:
            if (
                not isinstance(ct_tm, str)
                or ct_tm.strip().lower() not in _DISABLED_THINKING_MODES
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.thinking_mode disabled",
                    field="chat_template_kwargs",
                )
        for eff_key in ("reasoning_effort", "effort", "effort_name"):
            ct_eff = ctk_src.get(eff_key)
            if ct_eff is not None and (
                not isinstance(ct_eff, str)
                or ct_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    f"MongrelKV pages require chat_template_kwargs.{eff_key} disabled",
                    field="chat_template_kwargs",
                )
        for bkey in _BUDGET_KEYS:
            if ctk_src.get(bkey) is not None:
                raise InvalidRequestError(
                    f"MongrelKV pages cannot be combined with chat_template_kwargs.{bkey}",
                    field="chat_template_kwargs",
                )
        ct_thinking = ctk_src.get("thinking")
        if ct_thinking is not None and ct_thinking is not False:
            if isinstance(ct_thinking, Mapping):
                tt = ct_thinking.get("type")
                if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.thinking disabled",
                        field="chat_template_kwargs",
                    )
                if ct_thinking.get("budget_tokens") is not None:
                    raise InvalidRequestError(
                        "MongrelKV pages cannot be combined with chat_template_kwargs.thinking.budget_tokens",
                        field="chat_template_kwargs",
                    )
            else:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.thinking disabled",
                    field="chat_template_kwargs",
                )
        ct_reasoning = ctk_src.get("reasoning")
        if ct_reasoning is not None and ct_reasoning is not False:
            if isinstance(ct_reasoning, Mapping):
                if (
                    not ct_reasoning
                    or ct_reasoning.get("enabled") not in (None, False)
                    or ct_reasoning.get("max_tokens") is not None
                    or ct_reasoning.get("budget_tokens") is not None
                    or (
                        ct_reasoning.get("effort") is not None
                        and (
                            not isinstance(ct_reasoning.get("effort"), str)
                            or ct_reasoning.get("effort").strip().lower()
                            not in _DISABLED_EFFORTS
                        )
                    )
                ):
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.reasoning disabled",
                        field="chat_template_kwargs",
                    )
            else:
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.reasoning disabled",
                    field="chat_template_kwargs",
                )
        ct_oc = ctk_src.get("output_config")
        if isinstance(ct_oc, Mapping):
            oc_eff = ct_oc.get("effort")
            if oc_eff is not None and (
                not isinstance(oc_eff, str)
                or oc_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require chat_template_kwargs.output_config.effort disabled",
                    field="chat_template_kwargs",
                )
            if ct_oc.get("budget_tokens") is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with chat_template_kwargs.output_config.budget_tokens",
                    field="chat_template_kwargs",
                )
            oc_th = ct_oc.get("thinking")
            if oc_th is not None and oc_th is not False:
                if not isinstance(oc_th, Mapping) or str(oc_th.get("type", "")).strip().lower() != "disabled" or oc_th.get("budget_tokens") is not None:
                    raise InvalidRequestError(
                        "MongrelKV pages require chat_template_kwargs.output_config.thinking disabled",
                        field="chat_template_kwargs",
                    )

    if engine_enable_thinking is True and not ct_explicit_false and not is_completions:
        raise InvalidRequestError(
            "MongrelKV pages require enable_thinking=false",
            field="enable_thinking",
        )

    req_thinking = _get(request, "thinking")
    if req_thinking is not None and req_thinking is not False:
        if isinstance(req_thinking, Mapping):
            tt = req_thinking.get("type")
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise InvalidRequestError(
                    f"MongrelKV pages require thinking disabled (got thinking={req_thinking!r})",
                    field="thinking",
                )
            if req_thinking.get("budget_tokens") is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with thinking.budget_tokens",
                    field="thinking",
                )
        else:
            tt = getattr(req_thinking, "type", None)
            if not isinstance(tt, str) or tt.strip().lower() != "disabled":
                raise InvalidRequestError(
                    f"MongrelKV pages require thinking disabled (got thinking.type={tt!r})",
                    field="thinking",
                )
            if getattr(req_thinking, "budget_tokens", None) is not None:
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with thinking.budget_tokens",
                    field="thinking",
                )
    if thinking_type is not None and str(thinking_type).strip().lower() != "disabled":
        raise InvalidRequestError(
            f"MongrelKV pages require thinking disabled (got thinking.type={thinking_type!r})",
            field="thinking",
        )

    req_reasoning = _get(request, "reasoning")
    if req_reasoning is not None and req_reasoning is not False:
        if isinstance(req_reasoning, Mapping):
            if not req_reasoning:
                raise InvalidRequestError(
                    "Empty reasoning object is forbidden with MongrelKV pages",
                    field="reasoning",
                )
            if req_reasoning.get("enabled") not in (None, False):
                raise InvalidRequestError(
                    "MongrelKV pages require reasoning.enabled=false",
                    field="reasoning",
                )
            r_eff = req_reasoning.get("effort")
            if r_eff is not None and (
                not isinstance(r_eff, str)
                or r_eff.strip().lower() not in _DISABLED_EFFORTS
            ):
                raise InvalidRequestError(
                    f"MongrelKV pages require reasoning disabled (got reasoning.effort={r_eff!r})",
                    field="reasoning",
                )
            if (
                req_reasoning.get("max_tokens") is not None
                or req_reasoning.get("budget_tokens") is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages cannot be combined with reasoning token budgets",
                    field="reasoning",
                )
        else:
            raise InvalidRequestError(
                "MongrelKV pages require reasoning disabled",
                field="reasoning",
            )

    output_cfg = _get(request, "output_config")
    if isinstance(output_cfg, Mapping):
        oc_eff = output_cfg.get("effort")
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
                field="output_config",
            )
        if output_cfg.get("budget_tokens") is not None:
            raise InvalidRequestError(
                "MongrelKV pages cannot be combined with output_config.budget_tokens",
                field="output_config",
            )
        oc_th = output_cfg.get("thinking")
        if oc_th is not None and oc_th is not False:
            if (
                not isinstance(oc_th, Mapping)
                or str(oc_th.get("type", "")).strip().lower() != "disabled"
                or oc_th.get("budget_tokens") is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require output_config.thinking disabled",
                    field="output_config",
                )
    elif output_cfg is not None:
        oc_eff = getattr(output_cfg, "effort", None)
        if oc_eff is not None and (
            not isinstance(oc_eff, str)
            or oc_eff.strip().lower() not in _DISABLED_EFFORTS
        ):
            raise InvalidRequestError(
                f"MongrelKV pages require output_config.effort disabled (got {oc_eff!r})",
                field="output_config",
            )
        if getattr(output_cfg, "budget_tokens", None) is not None:
            raise InvalidRequestError(
                "MongrelKV pages cannot be combined with output_config.budget_tokens",
                field="output_config",
            )
        oc_th = getattr(output_cfg, "thinking", None)
        if oc_th is not None and oc_th is not False:
            oc_th_type = (
                oc_th.get("type")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "type", None)
            )
            oc_th_budget = (
                oc_th.get("budget_tokens")
                if isinstance(oc_th, Mapping)
                else getattr(oc_th, "budget_tokens", None)
            )
            if (
                not isinstance(oc_th_type, str)
                or oc_th_type.strip().lower() != "disabled"
                or oc_th_budget is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages require output_config.thinking disabled",
                    field="output_config",
                )


def _is_looped_model(model: Any) -> bool:
    """Return True if the model or its config declares looped/recurrent-depth execution."""
    candidates = [model]
    lm = getattr(model, "_language_model", None) or getattr(model, "language_model", None)
    if lm is not None:
        candidates.append(lm)
    for root in (model, lm):
        if root is None:
            continue
        for attr in ("args", "config"):
            cfg = getattr(root, attr, None)
            if cfg is not None:
                candidates.append(cfg)
                for sub in ("text", "text_config"):
                    nested = getattr(cfg, sub, None)
                    if nested is not None:
                        candidates.append(nested)
    for obj in candidates:
        for attr in ("is_looped", "looped"):
            if getattr(obj, attr, False) is True:
                return True
        for attr in ("loop_count", "num_loops", "recurrent_depth", "num_recurrent_steps"):
            val = getattr(obj, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 1:
                return True
        loop_obj = getattr(obj, "loop", None)
        if loop_obj is not None and getattr(loop_obj, "active", False) is True:
            return True
    return False


def _concrete_layer_count(model: Any, model_layers: Sequence[Any]) -> int:
    total = len(model_layers)
    lm = getattr(model, "_language_model", None) or getattr(model, "language_model", None)
    args = (
        getattr(lm, "args", None)
        or getattr(lm, "config", None)
        or getattr(model, "args", None)
        or getattr(model, "config", None)
    )
    text_args = (
        (args.get("text") or args.get("text_config") or args)
        if isinstance(args, Mapping)
        else (getattr(args, "text", None) or getattr(args, "text_config", None) or args)
    )
    shared = (
        text_args.get("num_kv_shared_layers", 0)
        if isinstance(text_args, Mapping)
        else (getattr(text_args, "num_kv_shared_layers", 0) if text_args is not None else 0)
    )
    if isinstance(shared, int) and 0 < shared < total:
        return total - shared
    return total


def _is_mla_latent_attention(attn: Any) -> bool:
    """Return True for compressed-latent MLA attention modules caching `(c_kv, k_pe)` in KVCache."""
    if attn is None:
        return False
    kv_lora_rank = getattr(attn, "kv_lora_rank", None)
    qk_rope_head_dim = getattr(attn, "qk_rope_head_dim", None)
    if (
        isinstance(kv_lora_rank, bool)
        or not isinstance(kv_lora_rank, int)
        or kv_lora_rank <= 0
    ):
        return False
    if (
        isinstance(qk_rope_head_dim, bool)
        or not isinstance(qk_rope_head_dim, int)
        or qk_rope_head_dim < 0
    ):
        return False
    if getattr(attn, "indexer", None) is not None:
        return False
    has_latent_proj = (
        getattr(attn, "embed_q", None) is not None
        and getattr(attn, "unembed_out", None) is not None
    )
    return has_latent_proj or getattr(attn, "is_mla_latent_cache", False) is True


def _get_mla_layer_dims(attn: Any) -> tuple[int, int]:
    """Return `(kv_lora_rank, qk_rope_head_dim)` for a validated MLA attention module."""
    if not _is_mla_latent_attention(attn):
        raise MongrelKVCompatibilityError(
            f"Attention module {type(attn).__name__} is not a supported compressed-latent MLA layer"
        )
    return int(attn.kv_lora_rank), int(attn.qk_rope_head_dim)


def _classify_model_layer(ml: Any) -> str:
    bt = getattr(ml, "block_type", None)
    if isinstance(bt, str):
        bt = bt.strip().lower()
    if bt == "m":
        return "mamba2"
    if bt in ("*", "a"):
        return "full_attention"
    if bt in ("e", "-"):
        return "other"
    ltype = getattr(ml, "layer_type", None)
    if ltype == "linear_attention" or getattr(ml, "linear_attn", None) is not None:
        return "gdn"
    if getattr(ml, "mamba", None) is not None:
        return "mamba2"
    if ltype == "sliding_attention":
        return "sliding_attention"
    if ltype == "full_attention":
        return "full_attention"
    attn = getattr(ml, "self_attn", None) or getattr(ml, "mixer", None)
    if attn is None:
        return "other"
    if getattr(attn, "kv_lora_rank", None) is not None:
        return "mla_attention" if _is_mla_latent_attention(attn) else "other"
    if getattr(attn, "compressor", None) is not None:
        return "other"
    if not hasattr(attn, "n_kv_heads") and not hasattr(attn, "num_key_value_heads"):
        if any(
            hasattr(attn, attr)
            for attr in ("conv1d", "ssm_state_size", "A_log", "dt_bias")
        ):
            return "mamba2"
        return "other"
    if getattr(attn, "is_sliding", False):
        return "sliding_attention"
    return "full_attention"


def _iter_dtype_candidate_modules(model: Any) -> list[Any]:
    """Return candidate submodules (supporting raw mlx-lm models and VLMModelAdapter)."""
    candidates: list[Any] = []
    seen: set[int] = set()

    def _add(obj: Any) -> None:
        if obj is not None and id(obj) not in seen:
            seen.add(id(obj))
            candidates.append(obj)

    for root in (
        getattr(model, "_language_model", None),
        getattr(model, "language_model", None),
        model,
        getattr(model, "_vlm_model", None),
    ):
        if root is None:
            continue
        for attr in ("model", "backbone"):
            sub = getattr(root, attr, None)
            if sub is not None:
                _add(sub)
                _add(getattr(sub, "language_model", None))
                _add(getattr(getattr(sub, "language_model", None), "model", None))
        _add(root)
    return candidates


def _infer_model_dtype_name_pure(model: Any) -> str:
    """Inspect model dtype without running any MLX/Metal evaluation."""
    if model is None:
        return "float32"
    for obj in _iter_dtype_candidate_modules(model):
        for attr_name in ("embed_tokens", "embeddings", "norm", "norm_f"):
            mod = getattr(obj, attr_name, None)
            if mod is None:
                continue
            # QuantizedEmbedding packs weights as uint32; scales carries compute dtype.
            for param_name in ("scales", "weight"):
                w = getattr(mod, param_name, None)
                dt = getattr(w, "dtype", None)
                if dt is not None:
                    s = str(dt)
                    if "float16" in s and "bfloat16" not in s:
                        return "float16"
                    if "bfloat16" in s:
                        return "bfloat16"
                    if "float32" in s:
                        return "float32"
    try:
        layers = _get_model_layers(model)
        if layers:
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                w = getattr(getattr(layers[0], norm_attr, None), "weight", None)
                dt = getattr(w, "dtype", None)
                if dt is not None:
                    s = str(dt)
                    if "float16" in s and "bfloat16" not in s:
                        return "float16"
                    if "bfloat16" in s:
                        return "bfloat16"
                    if "float32" in s:
                        return "float32"
    except MongrelKVCompatibilityError:
        pass
    return "float32"


def _check_finite_numpy(arr: np.ndarray, *, target_dtype: str = "float32") -> None:
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKVCompatibilityError("MongrelKV tensor contains non-finite value")
    if arr.size == 0:
        return
    if target_dtype == "float16" and float(np.max(np.abs(arr))) > 65504.0:
        raise MongrelKVCompatibilityError(
            "Casting MongrelKV tensor to float16 would overflow to inf"
        )
    if target_dtype == "bfloat16" and float(np.max(np.abs(arr))) > 3.38953139e38:
        raise MongrelKVCompatibilityError(
            "Casting MongrelKV tensor to bfloat16 would overflow to inf"
        )


def describe_omlx_mongrelkv_capabilities(model: Any) -> MongrelKVCapabilities:
    """Dynamically inspect a loaded MLX model's MongrelKV + Hybrid capabilities (zero MLX ops)."""
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(getattr(model, "args", None), "model_type", "")
        or ""
    )
    if model is None:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )
    try:
        layers = _get_model_layers(model)
    except MongrelKVCompatibilityError:
        return MongrelKVCapabilities(
            arch_family="unsupported",
            model_type=model_type,
            supports_mkkv=False,
            supports_mhsp=False,
            supports_chsp=False,
            supports_inject=False,
            supports_extract=False,
            is_looped=False,
            concrete_layers=0,
        )

    looped = _is_looped_model(model)
    concrete = _concrete_layer_count(model, layers)
    global_ids: list[int] = []
    swa_ids: list[int] = []
    gdn_ids: list[int] = []
    mamba_ids: list[int] = []
    mla_ids: list[int] = []
    ple_idx: int | None = None
    for i in range(concrete):
        ml = layers[i]
        kind = _classify_model_layer(ml)
        if kind == "full_attention":
            global_ids.append(i)
        elif kind == "sliding_attention":
            swa_ids.append(i)
        elif kind == "gdn":
            gdn_ids.append(i)
        elif kind == "mamba2":
            mamba_ids.append(i)
        elif kind == "mla_attention":
            mla_ids.append(i)
        if getattr(ml, "ple", None) is not None and ple_idx is None:
            ple_idx = i

    g_tuple = tuple(global_ids)
    s_tuple = tuple(swa_ids)
    mla_tuple = tuple(mla_ids)
    all_attn = tuple(sorted(global_ids + swa_ids))
    matched_scopes: list[str] = []
    if (
        not looped
        and mla_ids
        and not global_ids
        and not swa_ids
        and not gdn_ids
        and not mamba_ids
    ):
        g_tuple = mla_tuple
        if 1 <= len(mla_ids) <= MAX_GENERIC_GLOBAL_LAYERS:
            matched_scopes.append(GENERIC_MLA_SCOPE)
    elif not looped and not gdn_ids and not mamba_ids and not mla_ids and global_ids:
        # Prefer global-only sparse scopes (e.g. fa_5_11_17_23) before dense all-layer scopes.
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            if tuple(scope_layers) == g_tuple:
                matched_scopes.append(scope_name)
        for scope_name, scope_layers in SCOPE_LAYERS.items():
            st = tuple(scope_layers)
            if all_attn and st == all_attn and scope_name not in matched_scopes:
                matched_scopes.append(scope_name)
        if 1 <= len(global_ids) <= MAX_GENERIC_GLOBAL_LAYERS:
            matched_scopes.append(GENERIC_GLOBAL_SCOPE)

    if looped:
        arch = "looped_unsupported"
    elif mla_ids and not global_ids and not swa_ids and not gdn_ids and not mamba_ids:
        arch = "deepseek_mla"
    elif gdn_ids and not mamba_ids and not swa_ids and not mla_ids:
        arch = "qwen4_hybrid"
    elif mamba_ids and not gdn_ids and not swa_ids and not mla_ids:
        arch = "nemotron_h_cascade"
    elif swa_ids and global_ids and not gdn_ids and not mamba_ids and not mla_ids:
        arch = "gemma4"
    elif global_ids and not swa_ids and not gdn_ids and not mamba_ids and not mla_ids:
        arch = "standard_transformer"
    else:
        arch = "unsupported"

    supports_mkkv = bool(not looped and matched_scopes)
    supports_mhsp = bool(not looped and arch == "qwen4_hybrid")
    supports_chsp = bool(not looped and arch == "nemotron_h_cascade")
    any_sup = supports_mkkv or supports_mhsp or supports_chsp

    return MongrelKVCapabilities(
        arch_family=arch,
        model_type=model_type,
        supports_mkkv=supports_mkkv,
        supports_mhsp=supports_mhsp,
        supports_chsp=supports_chsp,
        supports_inject=any_sup,
        supports_extract=any_sup,
        is_looped=looped,
        concrete_layers=concrete,
        global_layers=g_tuple,
        swa_layers=s_tuple,
        gdn_layers=tuple(gdn_ids),
        mamba2_layers=tuple(mamba_ids),
        mla_layers=mla_tuple,
        ple_layer_index=ple_idx,
        supported_mkkv_scopes=tuple(matched_scopes),
    )


def _infer_model_dtype(model: Any) -> mx.Dtype:
    if model is None:
        return mx.float32
    float_dtypes = (mx.float32, mx.float16, mx.bfloat16)
    for obj in _iter_dtype_candidate_modules(model):
        for emb_name in ("embed_tokens", "embeddings"):
            emb = getattr(obj, emb_name, None)
            if emb is None:
                continue
            for param_name in ("scales", "weight"):
                weight = getattr(emb, param_name, None)
                if isinstance(weight, mx.array) and weight.dtype in float_dtypes:
                    return weight.dtype
        norm = getattr(obj, "norm", None) or getattr(obj, "norm_f", None)
        weight = getattr(norm, "weight", None)
        if isinstance(weight, mx.array) and weight.dtype in float_dtypes:
            return weight.dtype
    try:
        layers = _get_model_layers(model)
        if layers:
            for norm_attr in ("input_layernorm", "post_attention_layernorm"):
                weight = getattr(getattr(layers[0], norm_attr, None), "weight", None)
                if isinstance(weight, mx.array) and weight.dtype in float_dtypes:
                    return weight.dtype
    except MongrelKVCompatibilityError:
        pass
    return mx.float32


def _get_model_layers(model: Any) -> Sequence[Any]:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return layers
    inner = getattr(model, "model", None) or getattr(model, "backbone", None)
    if inner is not None and getattr(inner, "layers", None) is not None:
        return inner.layers
    raise MongrelKVCompatibilityError("Target model does not expose decoder layers")


def _extract_captured_token_origin(page_or_loaded: Any) -> int:
    if not isinstance(page_or_loaded, LoadedMongrelKVPage):
        return 0
    manifest = page_or_loaded.manifest
    if (
        not isinstance(manifest, Mapping)
        or manifest.get("captured_token_origin") is None
    ):
        return 0
    origin = manifest["captured_token_origin"]
    if isinstance(origin, bool) or not isinstance(origin, int) or origin < 0:
        raise MongrelKVCompatibilityError(
            f"manifest.captured_token_origin must be a non-negative integer, got {origin!r}"
        )
    return origin


def _infer_layer_rope_params(
    model: Any, layer_idx: int, head_dim: int
) -> tuple[int, float, str, float]:
    layers = _get_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Cannot resolve RoPE parameters for layer {layer_idx}"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} has no attention module for RoPE rebasing"
        )
    lm = getattr(model, "_language_model", None) or getattr(model, "language_model", None)
    cfg = (
        getattr(attn, "config", None)
        or getattr(attn, "args", None)
        or getattr(lm, "config", None)
        or getattr(lm, "args", None)
        or getattr(getattr(model, "args", None), "text_config", None)
        or getattr(model, "args", None)
    )
    model_type = str(
        getattr(model, "model_type", "")
        or getattr(cfg, "model_type", "")
        or ""
    ).lower()
    if model_type in ("nemotron_h", "nemotron_h_puzzle", "nemotron_h_omni"):
        return 0, 10000.0, "none", 1.0
    rope = getattr(attn, "rope", None)
    if rope is None:
        return 0, 10000.0, "none", 1.0
    if (
        getattr(attn, "k_norm_after_rope", False)
        or getattr(attn, "has_k_norm_after_rope", False)
        or (cfg is not None and getattr(cfg, "has_k_norm_after_rope", False))
    ):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} applies K-norm after RoPE; non-zero RoPE delta is unsupported"
        )
    is_sliding = getattr(attn, "is_sliding", False)
    if cfg is not None:
        key = "sliding_attention" if is_sliding else "full_attention"
        for attr_name in ("rope_parameters", "rope_scaling"):
            raw_rp = getattr(cfg, attr_name, None)
            if not isinstance(raw_rp, dict):
                continue
            rp = raw_rp.get(key) if isinstance(raw_rp.get(key), dict) else None
            if rp is None and (
                "type" in raw_rp
                or "rope_type" in raw_rp
                or "rope_theta" in raw_rp
                or "partial_rotary_factor" in raw_rp
                or "factor" in raw_rp
            ):
                rp = raw_rp
            if isinstance(rp, dict):
                rtype = str(rp.get("type") or rp.get("rope_type", "default")).lower()
                if (
                    float(rp.get("ext_factor", 0.0)) != 0.0
                    or float(rp.get("mscale", 1.0)) != 1.0
                    or float(rp.get("mscale_all_dim", 1.0)) != 1.0
                    or rp.get("beta_fast") is not None
                    or rp.get("beta_slow") is not None
                ):
                    raise MongrelKVCompatibilityError(
                        f"Non-zero pos_offset is unsupported for YaRN/mscale RoPE on layer {layer_idx}"
                    )
                base = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 10000.0)))
                prf = float(
                    rp.get(
                        "partial_rotary_factor",
                        getattr(cfg, "partial_rotary_factor", 1.0),
                    )
                )
                factor = float(rp.get("factor", 1.0))
                if not np.isfinite(factor) or factor <= 0.0:
                    raise MongrelKVCompatibilityError(
                        f"Invalid non-positive RoPE factor {factor!r} on layer {layer_idx}"
                    )
                if rtype == "proportional":
                    return int(round(head_dim * prf)), base, "proportional", factor
                if rtype in ("default", "linear"):
                    if rtype == "default" and factor != 1.0:
                        raise MongrelKVCompatibilityError(
                            f"Unsupported RoPE factor {factor!r} for rope_type='default' on layer {layer_idx}"
                        )
                    traditional = bool(
                        getattr(
                            rope, "traditional", getattr(cfg, "rope_traditional", False)
                        )
                    )
                    return (
                        int(round(head_dim * prf)),
                        base,
                        "traditional" if traditional else "neox",
                        factor if rtype == "linear" else 1.0,
                    )
                raise MongrelKVCompatibilityError(
                    f"Non-zero pos_offset is unsupported for RoPE type {rtype!r}"
                )

    rope_cls = type(rope).__name__
    if rope_cls == "ProportionalRoPE":
        freqs = np.asarray(rope._freqs)
        finite_count = int(np.sum(np.isfinite(freqs)))
        if finite_count == 0:
            return 0, 10000.0, "proportional", 1.0
        factor = float(freqs[0])
        if finite_count > 1:
            ratio = float(freqs[1]) / factor
            base = ratio ** (float(rope.dims) / 2.0)
        else:
            base = 1_000_000.0
        return finite_count * 2, base, "proportional", factor
    if rope_cls == "RoPE":
        traditional = bool(getattr(rope, "traditional", False))
        base = float(getattr(rope, "base", 10000.0))
        scale = float(getattr(rope, "scale", 1.0))
        return (
            int(rope.dims),
            base,
            "traditional" if traditional else "neox",
            1.0 / scale if scale > 0 else 1.0,
        )
    raise MongrelKVCompatibilityError(
        f"Non-zero pos_offset is unsupported for RoPE class {rope_cls!r}"
    )


def _validate_hybrid_kv_wire(
    raw: bytes,
    kv_type: Any,
    shape: tuple[int, int, int],
    *,
    target_dtype: str = "float32",
) -> None:
    """Validate MHSP/CHSP wire KV framing & scales without materializing full FP32 arrays."""
    validate_hybrid_kv_bytes(raw, kv_type, shape)
    if target_dtype == "float16" and int(kv_type) == 1:
        n_pos, n_kv_heads, head_dim = shape
        n_blocks = n_pos * n_kv_heads * (head_dim // 32)
        buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
        scales_f32 = (
            np.ascontiguousarray(buf[:, :2])
            .view("<f2")
            .reshape(-1)
            .astype(np.float32)
        )
        risky = np.abs(scales_f32) > (65504.0 / 128.0)
        if np.any(risky):
            q_risky = buf[risky, 2:].view(np.int8).astype(np.float32)
            if float(np.max(np.abs(q_risky) * np.abs(scales_f32[risky, None]))) > 65504.0:
                raise MongrelKVCompatibilityError(
                    "Casting MongrelKV tensor to float16 would overflow to inf"
                )


def _mx_dequant_int8_g32_impl(q: mx.array, s_u16: mx.array, s_f16: mx.array) -> tuple[mx.array, mx.array]:
    m_sign = mx.array(0x8000, dtype=mx.uint16)
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    zero_u16 = mx.array(0, dtype=mx.uint16)
    zero_i8 = mx.array(0, dtype=mx.int8)
    min_i8 = mx.array(-128, dtype=mx.int8)
    bad_scale = mx.any(((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp))
    bad_q = mx.any(q == min_i8)
    bad_z = mx.any((s_u16 == zero_u16) & (q != zero_i8))
    ok = ~(bad_scale | bad_q | bad_z)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ok


def _mx_dequant_int4_g32_impl(
    packed: mx.array, s_u16: mx.array, s_f16: mx.array
) -> tuple[mx.array, mx.array]:
    m_sign = mx.array(0x8000, dtype=mx.uint16)
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    zero_u16 = mx.array(0, dtype=mx.uint16)
    zero_u8 = mx.array(0, dtype=mx.uint8)
    m_lo = mx.array(0x0F, dtype=mx.uint8)
    s_hi = mx.array(4, dtype=mx.uint8)
    eight_i8 = mx.array(8, dtype=mx.int8)
    sixteen_i8 = mx.array(16, dtype=mx.int8)
    bad_scale = mx.any(((s_u16 & m_sign) != zero_u16) | ((s_u16 & m_exp) == m_exp))
    bad_z = mx.any((s_u16 == zero_u16) & (packed != zero_u8))
    lo = (packed & m_lo).astype(mx.int8)
    hi = ((packed >> s_hi) & m_lo).astype(mx.int8)
    lo = mx.where(lo >= eight_i8, lo - sixteen_i8, lo)
    hi = mx.where(hi >= eight_i8, hi - sixteen_i8, hi)
    q = mx.stack([lo, hi], axis=-1).reshape(-1, 32)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ~(bad_scale | bad_z)


def _mx_dequant_q8_0_impl(q: mx.array, s_u16: mx.array, s_f16: mx.array) -> tuple[mx.array, mx.array]:
    m_exp = mx.array(0x7C00, dtype=mx.uint16)
    bad_scale = mx.any((s_u16 & m_exp) == m_exp)
    out = q.astype(mx.float32) * s_f16.astype(mx.float32)
    return out, ~bad_scale


def _mx_dequant_bf16_impl(u16: mx.array, bf16: mx.array) -> tuple[mx.array, mx.array]:
    m_exp = mx.array(0x7F80, dtype=mx.uint16)
    bad = mx.any((u16 & m_exp) == m_exp)
    return bf16.astype(mx.float32), ~bad


_mx_dequant_int8_g32 = mx.compile(_mx_dequant_int8_g32_impl, shapeless=True)
_mx_dequant_int4_g32 = mx.compile(_mx_dequant_int4_g32_impl, shapeless=True)
_mx_dequant_q8_0 = mx.compile(_mx_dequant_q8_0_impl, shapeless=True)
_mx_dequant_bf16 = mx.compile(_mx_dequant_bf16_impl, shapeless=True)

_WARMUP_LOCK = threading.Lock()
_WARMED_DTYPES: set[str] = set()


def warmup_mongrelkv_mlx(
    *,
    dtypes: Sequence[mx.Dtype] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Warm up compiled MLX dequant kernels on tiny synthetic shapes at startup (Issue 11)."""
    target_dtypes = (
        tuple(dtypes)
        if dtypes is not None
        else (mx.bfloat16, mx.float16, mx.float32)
    )
    dtype_labels = [str(dt) for dt in target_dtypes]
    kernels = [
        "int8_g32",
        "int4_g32",
        "q8_0",
        "bf16",
        "recurrent_int8_g32_tail",
    ]
    with _WARMUP_LOCK:
        if not force and all(lbl in _WARMED_DTYPES for lbl in dtype_labels):
            return {
                "mlx_available": True,
                "warmed": False,
                "already_warmed": True,
                "dtypes": dtype_labels,
                "kernels": kernels,
            }
        q_full = mx.zeros((1, 32), dtype=mx.int8)
        q_tail = mx.zeros((1, 5), dtype=mx.int8)
        p_full = mx.zeros((1, 16), dtype=mx.uint8)
        s_u16 = mx.full((1, 1), 0x3C00, dtype=mx.uint16)
        s_f16 = s_u16.view(mx.float16)
        bf_u16 = mx.full((1, 32), 0x3F80, dtype=mx.uint16)
        bf_arr = bf_u16.view(mx.bfloat16)
        o_i8, ok_i8 = _mx_dequant_int8_g32(q_full, s_u16, s_f16)
        o_i8t, ok_i8t = _mx_dequant_int8_g32(q_tail, s_u16, s_f16)
        o_i4, ok_i4 = _mx_dequant_int4_g32(p_full, s_u16, s_f16)
        o_q8, ok_q8 = _mx_dequant_q8_0(q_full, s_u16, s_f16)
        o_bf, ok_bf = _mx_dequant_bf16(bf_u16, bf_arr)
        evals: list[mx.array] = [
            o_i8,
            ok_i8,
            o_i8t,
            ok_i8t,
            o_i4,
            ok_i4,
            o_q8,
            ok_q8,
            o_bf,
            ok_bf,
        ]
        for dt in target_dtypes:
            evals.append(o_i8.astype(dt))
            evals.append(o_i4.astype(dt))
            evals.append(o_q8.astype(dt))
            evals.append(o_bf.astype(dt))
        mx.eval(*evals)
        _WARMED_DTYPES.update(dtype_labels)
        return {
            "mlx_available": True,
            "warmed": True,
            "already_warmed": False,
            "dtypes": dtype_labels,
            "kernels": kernels,
        }


def _stage_mx_array(arr: np.ndarray, dtype: mx.Dtype) -> mx.array:
    """Upload a NumPy tensor directly in the compact target MLX dtype without a sync barrier."""
    return mx.array(arr, dtype=dtype)


def _stage_kv_thd_mx(arr_thd: np.ndarray, dtype: mx.Dtype) -> mx.array:
    """Upload contiguous `[T, H_kv, D]` KV in compact target dtype and transpose in MLX."""
    return mx.transpose(mx.array(arr_thd, dtype=dtype), (1, 0, 2))[None, ...]


def _stage_mkkv_tensor_wire_mx(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    quant: Any,
    shape: tuple[int, int, int],
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Dequantize MKKV BF16/INT8_G32/INT4_G32 wire bytes on MLX GPU to `[1, H, T, D]`."""
    n_tok, n_kv_heads, head_dim = shape
    if quant == KvQuantKind.BF16:
        u16_np = np.ascontiguousarray(np.frombuffer(data, dtype="<u2")).reshape(shape)
        u16_mx = mx.array(u16_np, dtype=mx.uint16)
        bf16_mx = u16_mx.view(mx.bfloat16)
        f32_mx, ok = _mx_dequant_bf16(u16_mx, bf16_mx)
        out = mx.transpose(bf16_mx if dtype == mx.bfloat16 else f32_mx.astype(dtype), (1, 0, 2))[None, ...]
        return out, ok
    s_u16_np = np.ascontiguousarray(np.frombuffer(scales_f16, dtype="<u2")).reshape(-1, 1)
    s_u16_mx = mx.array(s_u16_np, dtype=mx.uint16)
    s_f16_mx = s_u16_mx.view(mx.float16)
    if quant == KvQuantKind.INT8_G32:
        q_np = np.ascontiguousarray(np.frombuffer(data, dtype=np.int8)).reshape(-1, 32)
        f32_mx, ok = _mx_dequant_int8_g32(mx.array(q_np, dtype=mx.int8), s_u16_mx, s_f16_mx)
    elif quant == KvQuantKind.INT4_G32:
        p_np = np.ascontiguousarray(np.frombuffer(data, dtype=np.uint8)).reshape(-1, 16)
        f32_mx, ok = _mx_dequant_int4_g32(mx.array(p_np, dtype=mx.uint8), s_u16_mx, s_f16_mx)
    else:
        raise MongrelKVValidationError(f"Unsupported MKKV quant kind {quant!r}")
    out = mx.transpose(f32_mx.reshape(n_tok, n_kv_heads, head_dim), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out = out.astype(dtype)
    return out, ok


def _stage_recurrent_state_mx(
    raw_bytes: bytes | bytearray | memoryview,
    quant: Any,
    shape: tuple[int, ...],
) -> tuple[mx.array, mx.array]:
    """Dequantize MHSP/CHSP recurrent state (FP32/BF16/INT8_G32) on MLX GPU to FP32 `[1, *shape]`."""
    n_el = math.prod(shape)
    if quant == HybridRecurrentQuant.FP32:
        arr_np = np.ascontiguousarray(np.frombuffer(raw_bytes, dtype="<f4")).reshape(shape)
        out = mx.array(arr_np, dtype=mx.float32)[None, ...]
        return out, mx.all(mx.isfinite(out))
    if quant == HybridRecurrentQuant.BF16:
        u16_np = np.ascontiguousarray(np.frombuffer(raw_bytes, dtype="<u2")).reshape(shape)
        u16_mx = mx.array(u16_np, dtype=mx.uint16)
        f32_mx, ok = _mx_dequant_bf16(u16_mx, u16_mx.view(mx.bfloat16))
        return f32_mx[None, ...], ok
    if quant == HybridRecurrentQuant.INT8_G32:
        n_full = n_el // 32
        rem = n_el % 32
        parts: list[mx.array] = []
        oks: list[mx.array] = []
        cursor = 0
        if n_full > 0:
            full_bytes = n_full * 34
            buf = np.frombuffer(
                raw_bytes, dtype=np.uint8, count=full_bytes, offset=0
            ).reshape(n_full, 34)
            s_full_u16 = mx.array(
                np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_full, 1),
                dtype=mx.uint16,
            )
            q_full = mx.array(
                np.ascontiguousarray(buf[:, 2:]).view(np.int8),
                dtype=mx.int8,
            )
            o_full, ok_full = _mx_dequant_int8_g32(
                q_full, s_full_u16, s_full_u16.view(mx.float16)
            )
            parts.append(o_full.reshape(-1))
            oks.append(ok_full)
            cursor = full_bytes
        if rem > 0:
            s_tail_u16 = mx.array(
                np.ascontiguousarray(
                    np.frombuffer(raw_bytes, dtype=np.uint8, count=2, offset=cursor)
                )
                .view("<u2")
                .reshape(1, 1),
                dtype=mx.uint16,
            )
            q_tail = mx.array(
                np.ascontiguousarray(
                    np.frombuffer(raw_bytes, dtype=np.int8, count=rem, offset=cursor + 2)
                ).reshape(1, rem),
                dtype=mx.int8,
            )
            o_tail, ok_tail = _mx_dequant_int8_g32(
                q_tail, s_tail_u16, s_tail_u16.view(mx.float16)
            )
            parts.append(o_tail.reshape(-1))
            oks.append(ok_tail)
        flat = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
        ok_all = oks[0] if len(oks) == 1 else mx.all(mx.stack(oks))
        return flat.reshape(shape)[None, ...], ok_all
    raise MongrelKVValidationError(f"Unsupported recurrent quant kind {quant!r}")


def _stage_hybrid_kv_wire_mx(
    raw: bytes,
    kv_type: Any,
    shape: tuple[int, int, int],
    dtype: mx.Dtype,
) -> tuple[mx.array, mx.array]:
    """Stage MHSP/CHSP F16 or Q8_0 wire KV bytes directly into MLX `[1, H_kv, T, D]` on GPU."""
    n_pos, n_kv_heads, head_dim = shape
    if n_pos <= 0 or n_kv_heads <= 0 or head_dim <= 0:
        raise MongrelKVValidationError(f"Invalid hybrid KV shape {shape}")
    if isinstance(kv_type, bool) or int(kv_type) not in (0, 1):
        raise MongrelKVValidationError(f"Unsupported hybrid kv_type {kv_type}")
    if int(kv_type) == 0:
        exp_bytes = n_pos * n_kv_heads * head_dim * 2
        if len(raw) != exp_bytes:
            raise MongrelKVValidationError(
                f"Hybrid F16 KV length {len(raw)} != expected {exp_bytes}"
            )
        f16_np = (
            np.frombuffer(raw, dtype="<f2")
            .reshape(n_pos, n_kv_heads, head_dim)
            .astype(np.float16, copy=False)
        )
        raw_mx = mx.array(f16_np)
        out = mx.transpose(raw_mx, (1, 0, 2))[None, ...]
        if dtype != mx.float16:
            out = out.astype(dtype)
        return out, mx.all(mx.isfinite(out))
    if head_dim % 32 != 0:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV head_dim ({head_dim}) must be a multiple of 32"
        )
    n_blocks = n_pos * n_kv_heads * (head_dim // 32)
    exp_bytes = n_blocks * 34
    if len(raw) != exp_bytes:
        raise MongrelKVValidationError(
            f"Hybrid Q8_0 KV length {len(raw)} != expected {exp_bytes}"
        )
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    s_u16_np = np.ascontiguousarray(buf[:, :2]).view("<u2").reshape(n_blocks, 1)
    q_i8_np = np.ascontiguousarray(buf[:, 2:]).view(np.int8)
    s_u16_mx = mx.array(s_u16_np, dtype=mx.uint16)
    deq_mx, ok = _mx_dequant_q8_0(
        mx.array(q_i8_np, dtype=mx.int8), s_u16_mx, s_u16_mx.view(mx.float16)
    )
    out = mx.transpose(deq_mx.reshape(n_pos, n_kv_heads, head_dim), (1, 0, 2))[None, ...]
    if dtype != mx.float32:
        out = out.astype(dtype)
    return out, ok


def _eval_and_assert_all_finite_mx(
    arrays: Sequence[mx.array],
    *,
    extra_ok: Sequence[mx.array] = (),
    label: str = "MongrelKV",
) -> None:
    """Evaluate all staged MLX arrays and verify finiteness + wire validity in a single sync."""
    if not arrays and not extra_ok:
        return
    checks = [mx.all(mx.isfinite(a)) for a in arrays]
    checks.extend(extra_ok)
    all_ok = checks[0] if len(checks) == 1 else mx.all(mx.stack(checks))
    mx.eval(all_ok, *arrays)
    if not bool(all_ok.item()):
        raise MongrelKVCompatibilityError(
            f"Overflow or non-finite/invalid wire value produced when staging {label} tensors"
        )


def _rollback_kv_entries(
    saved: Sequence[tuple[Any, Any, Any, int, Any]],
) -> None:
    """Defensive per-entry rollback (F2): a failure on one entry still scrubs remaining entries."""
    for c_obj, old_k, old_v, old_off, old_idx in saved:
        try:
            c_obj.keys = old_k
            c_obj.values = old_v
            c_obj.offset = old_off
            if old_idx is not None and hasattr(c_obj, "_idx"):
                c_obj._idx = old_idx
        except Exception as rb_exc:  # pragma: no cover - defensive F2 rollback
            logger.warning("MongrelKV KVCache rollback error: %s", rb_exc)


def _rollback_array_entries(
    saved: Sequence[tuple[Any, list[Any]]],
) -> None:
    """Defensive per-entry rollback (F2) for ArraysCache entries."""
    for target, old_slots in saved:
        try:
            for slot_i, slot_v in enumerate(old_slots):
                target[slot_i] = slot_v
        except Exception as rb_exc:  # pragma: no cover - defensive F2 rollback
            logger.warning("MongrelKV ArraysCache rollback error: %s", rb_exc)


class _BoundedLruCache:
    """Thread-safe entry- and byte-bounded LRU cache."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self.max_entries = max(0, int(max_entries))
        self.max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._items: OrderedDict[Any, tuple[Any, int]] = OrderedDict()
        self._total_bytes = 0

    def get(self, key: Any) -> Any | None:
        with self._lock:
            hit = self._items.get(key)
            if hit is None:
                return None
            self._items.move_to_end(key)
            return hit[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        cost = max(1, int(nbytes))
        if self.max_entries <= 0 or self.max_bytes <= 0 or cost > self.max_bytes:
            return False
        with self._lock:
            prev = self._items.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            while self._items and (
                len(self._items) >= self.max_entries
                or self._total_bytes + cost > self.max_bytes
            ):
                _, (_, ev_cost) = self._items.popitem(last=False)
                self._total_bytes -= ev_cost
            self._items[key] = (value, cost)
            self._total_bytes += cost
            return True

    def delete(self, key: Any) -> bool:
        with self._lock:
            prev = self._items.pop(key, None)
            if prev is None:
                return False
            self._total_bytes -= prev[1]
            return True

    def delete_matching(self, predicate: Callable[[Any], bool]) -> int:
        with self._lock:
            to_del = [k for k in self._items if predicate(k)]
            for k in to_del:
                _, cost = self._items.pop(k)
                self._total_bytes -= cost
            return len(to_del)

    def contains(self, key: Any) -> bool:
        with self._lock:
            return key in self._items

    def has_matching(self, predicate: Callable[[Any], bool]) -> bool:
        with self._lock:
            return any(predicate(k) for k in self._items)

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._items),
                "bytes": self._total_bytes,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
            }

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self._total_bytes = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._total_bytes


@dataclass(frozen=True)
class _VerifiedPageSummary:
    page_metadata: Any
    sha256: str
    crc32: int
    nbytes: int
    manifest: dict[str, Any] | None
    source_path: Path
    manifest_sha256: str
    raw_sidecar_sha256: str
    strict_bolt_geometry: bool
    hmac_verified: bool
    est_bytes: int

    def to_loaded_page(self) -> Any:
        return LoadedMongrelKVPage(
            page=self.page_metadata,
            sha256=self.sha256,
            crc32=self.crc32,
            nbytes=self.nbytes,
            manifest=self.manifest,
            source_path=self.source_path,
        )


@dataclass(frozen=True)
class _HydratedMlxPage:
    format_tag: str
    n_tokens: int
    mkkv_layers: tuple[tuple[int, mx.array, mx.array], ...] = ()
    mhsp_qsa: tuple[tuple[int, mx.array, mx.array, tuple[mx.array, mx.array] | None], ...] = ()
    mhsp_gdn: tuple[tuple[int, mx.array, mx.array, mx.array | None, mx.array | None], ...] = ()
    mhsp_last_h_nextn: mx.array | None = None
    mhsp_mtp_present: bool = False
    chsp_mamba: tuple[tuple[mx.array, mx.array], ...] = ()
    chsp_attn: tuple[tuple[mx.array, mx.array], ...] = ()
    chsp_last_hidden: mx.array | None = None
    nbytes: int = 0


def _estimate_hydrated_bytes(arrays: Sequence[mx.array | None]) -> int:
    total = 0
    for arr in arrays:
        if isinstance(arr, mx.array):
            total += int(arr.nbytes)
    return max(1, total)


def _compute_policy_digest(
    *,
    hmac_key: bytes | str | None,
    expected_system_prompt_sha256: str | None = None,
    expected_base_fingerprint: str | bytes | None = None,
    expected_model_fingerprint: str | bytes | None = None,
    expected_tokenizer_fingerprint: str | bytes | None = None,
    expected_adapter_fingerprint: str | bytes | None = None,
    expected_prefix_token_sha256: str | bytes | None = None,
    require_manifest: bool = False,
    require_checksum: bool = False,
    strict_bolt_geometry: bool = False,
) -> str:
    h = hashlib.sha256()
    if hmac_key is not None:
        hk = hmac_key.encode("utf-8") if isinstance(hmac_key, str) else bytes(hmac_key)
        h.update(b"hmac:" + hashlib.sha256(hk).digest())
    else:
        h.update(b"hmac:none")
    for k, v in (
        ("sys", expected_system_prompt_sha256),
        ("base", expected_base_fingerprint),
        ("model", expected_model_fingerprint),
        ("tok", expected_tokenizer_fingerprint),
        ("adp", expected_adapter_fingerprint),
        ("pfx", expected_prefix_token_sha256),
        ("rm", require_manifest),
        ("rc", require_checksum),
        ("sbg", strict_bolt_geometry),
    ):
        h.update(f"|{k}={v!r}".encode())
    return h.hexdigest()


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


@dataclass(frozen=True)
class _FileStatIdentity:
    """POSIX stat identity capturing dev, ino, size, mtime_ns, and ctime_ns."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _BundleStatIdentity:
    """Stat identity across the page blob and optional manifest / .raw sidecars."""

    page: _FileStatIdentity
    manifest: _FileStatIdentity | None = None
    raw_sidecar: _FileStatIdentity | None = None


@dataclass(frozen=True)
class _PathMetaEntry:
    """Lightweight stat-verified metadata cache entry (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    summary: _VerifiedPageSummary
    canonical_path: str


def _stat_identity_from_stat_result(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


def _stat_confined_leaf_fd(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    override_hint: str | None = None,
) -> _FileStatIdentity | None:
    """Stat a regular file inside pinned `parent_fd` with `follow_symlinks=False` (fail closed)."""
    from mongrelkv import security as _mk_sec

    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    try:
        st = os.stat(leaf, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot stat {label}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKVSecurityError(f"Refusing to open symlinked file: {label}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKVSecurityError(f"Path is not a regular file: {label}")
    if st.st_size > max_bytes:
        blob_hint_const = getattr(_mk_sec, "_BLOB_LIMIT_OVERRIDE_HINT", None)
        blob_hint_fn = getattr(_mk_sec, "_blob_limit_override_hint", None)
        fmt_fn = getattr(_mk_sec, "_format_ceiling_error", None)
        hint = (
            blob_hint_fn(st.st_size)
            if (override_hint == blob_hint_const and callable(blob_hint_fn))
            else override_hint
        )
        msg = f"File {label} size {st.st_size} exceeds {max_bytes}-byte ceiling"
        if callable(fmt_fn):
            msg = fmt_fn(msg, hint, required_bytes=st.st_size)
        elif hint:
            msg = f"{msg} ({hint})"
        raise MongrelKVValidationError(msg)
    return _stat_identity_from_stat_result(st)


def _read_confined_leaf_fd_with_id(
    parent_fd: int,
    leaf: str,
    max_bytes: int,
    label: str,
    *,
    optional: bool = False,
    override_hint: str | None = None,
) -> tuple[bytes | None, _FileStatIdentity | None]:
    """Read a regular file inside pinned `parent_fd` with `O_NOFOLLOW` and pre/post `fstat`."""
    from mongrelkv import security as _mk_sec

    if not leaf or "/" in leaf or "\\" in leaf or "\x00" in leaf or leaf in (".", ".."):
        raise MongrelKVSecurityError(f"Invalid leaf filename: {leaf!r}")
    leaf_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and optional:
            return None, None
        if exc.errno == errno.ENOENT:
            raise MongrelKVSecurityError(f"MongrelKV file not found: {label}") from None
        if exc.errno == errno.ELOOP:
            raise MongrelKVSecurityError(
                f"Refusing to open symlinked file: {label}"
            ) from exc
        if exc.errno == errno.ENXIO:
            raise MongrelKVSecurityError(
                f"Refusing to open non-regular file (FIFO/device): {label}"
            ) from exc
        raise MongrelKVValidationError(f"Cannot open {label}: {exc}") from exc
    file_id: _FileStatIdentity | None = None
    blob_hint_const = getattr(_mk_sec, "_BLOB_LIMIT_OVERRIDE_HINT", None)
    blob_hint_fn = getattr(_mk_sec, "_blob_limit_override_hint", None)
    fmt_fn = getattr(_mk_sec, "_format_ceiling_error", None)
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVSecurityError(f"Path is not a regular file: {label}")
        if st_pre.st_size > max_bytes:
            hint = (
                blob_hint_fn(st_pre.st_size)
                if (override_hint == blob_hint_const and callable(blob_hint_fn))
                else override_hint
            )
            msg = f"File {label} size {st_pre.st_size} exceeds {max_bytes}-byte ceiling"
            if callable(fmt_fn):
                msg = fmt_fn(msg, hint, required_bytes=st_pre.st_size)
            elif hint:
                msg = f"{msg} ({hint})"
            raise MongrelKVValidationError(msg)
        id_pre = _stat_identity_from_stat_result(st_pre)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read(max_bytes + 1)
            st_post = os.fstat(f.fileno())
            if stat.S_ISREG(st_post.st_mode):
                id_post = _stat_identity_from_stat_result(st_post)
                if id_pre == id_post and len(data) == id_post.size:
                    file_id = id_post
    finally:
        if fd >= 0:
            os.close(fd)
    if len(data) > max_bytes:
        msg = f"File {label} exceeded {max_bytes}-byte ceiling during read"
        if callable(fmt_fn):
            msg = fmt_fn(msg, override_hint)
        elif override_hint:
            msg = f"{msg} ({override_hint})"
        raise MongrelKVValidationError(msg)
    return data, file_id


class MongrelKVPageCache:
    """Bounded TOCTOU-safe digest cache, stat-verified path-meta cache, opt-in immutable path cache, and tenant-isolated MLX cache."""

    def __init__(
        self,
        *,
        immutable_page_cache: bool = False,
        strict_disk_reverify: bool | None = None,
        digest_cache_max_entries: int = DEFAULT_DIGEST_CACHE_MAX_ENTRIES,
        digest_cache_max_bytes: int = DEFAULT_DIGEST_CACHE_MAX_BYTES,
        path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
        immutable_cache_max_entries: int = DEFAULT_IMMUTABLE_CACHE_MAX_ENTRIES,
        immutable_cache_max_bytes: int = DEFAULT_IMMUTABLE_CACHE_MAX_BYTES,
        hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
        hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
    ) -> None:
        if not isinstance(immutable_page_cache, bool):
            raise MongrelKVValidationError("immutable_page_cache must be a bool")
        if strict_disk_reverify is None:
            resolved_strict = _parse_bool_env(
                (
                    "MONGRELKV_STRICT_DISK_REVERIFY",
                    "OMLX_MONGRELKV_STRICT_DISK_REVERIFY",
                ),
                False,
            )
        elif isinstance(strict_disk_reverify, bool):
            resolved_strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")
        self.immutable_page_cache = immutable_page_cache
        self.strict_disk_reverify = resolved_strict
        self.digest_cache = _BoundedLruCache(
            digest_cache_max_entries, digest_cache_max_bytes
        )
        self.path_meta_cache = _BoundedLruCache(
            path_meta_cache_max_entries, path_meta_cache_max_bytes
        )
        self.immutable_path_cache = _BoundedLruCache(
            immutable_cache_max_entries, immutable_cache_max_bytes
        )
        self.hydrated_cache = _BoundedLruCache(
            hydrated_cache_max_entries, hydrated_cache_max_bytes
        )
        self._gen_lock = threading.Lock()
        self._path_meta_generation = 0
        self._tenant_path_meta_generations: dict[str, int] = {}
        self._immutable_generation = 0
        self._immutable_path_epoch = 0
        self._tenant_immutable_generations: dict[str, int] = {}
        self._hydrated_generation = 0
        self.stats: dict[str, int] = {
            "digest_hits": 0,
            "digest_misses": 0,
            "immutable_hits": 0,
            "immutable_misses": 0,
            "hydrated_hits": 0,
            "hydrated_misses": 0,
            "stat_fast_path_hits": 0,
            "stat_fast_path_misses": 0,
            "stat_stale_evictions": 0,
        }

    @property
    def path_meta_generation(self) -> int:
        with self._gen_lock:
            return self._path_meta_generation

    def invalidate_path_meta_cache(self) -> int:
        with self._gen_lock:
            self._path_meta_generation += 1
            gen = self._path_meta_generation
            self.path_meta_cache.clear()
        return gen

    def invalidate_immutable_page_cache(self) -> int:
        with self._gen_lock:
            self._immutable_generation += 1
            gen = self._immutable_generation
            self.immutable_path_cache.clear()
        return gen

    def invalidate_hydrated_cache(self) -> int:
        with self._gen_lock:
            self._hydrated_generation += 1
            gen = self._hydrated_generation
            self.hydrated_cache.clear()
        return gen

    def _path_meta_epoch(self, tenant_id: str) -> tuple[int, int]:
        with self._gen_lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    def _immutable_epoch(self, tenant_id: str) -> tuple[int, int, int]:
        with self._gen_lock:
            return (
                self._immutable_generation,
                self._immutable_path_epoch,
                self._tenant_immutable_generations.get(tenant_id, 0),
            )

    def _put_path_meta_if_epoch_matches(
        self,
        tenant_id: str,
        expected_epoch: tuple[int, int],
        key: Any,
        entry: _PathMetaEntry,
        est_bytes: int,
    ) -> bool:
        """Atomically insert into `path_meta_cache` iff no concurrent invalidation bumped the epoch."""
        with self._gen_lock:
            cur_epoch = (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )
            if cur_epoch != expected_epoch:
                return False
            return self.path_meta_cache.put(key, entry, est_bytes)

    def _put_immutable_if_epoch_matches(
        self,
        tenant_id: str,
        expected_epoch: tuple[int, int, int],
        key: Any,
        summary: _VerifiedPageSummary,
        est_bytes: int,
    ) -> bool:
        """Atomically insert into `immutable_path_cache` iff no concurrent invalidation bumped the epoch."""
        with self._gen_lock:
            cur_epoch = (
                self._immutable_generation,
                self._immutable_path_epoch,
                self._tenant_immutable_generations.get(tenant_id, 0),
            )
            if cur_epoch != expected_epoch:
                return False
            return self.immutable_path_cache.put(key, summary, est_bytes)

    def invalidate_tenant(self, tenant_id: str) -> None:
        """Atomically invalidate path-meta, immutable-path, and hydrated caches for `tenant_id`."""
        with self._gen_lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
            self._tenant_immutable_generations[tenant_id] = (
                self._tenant_immutable_generations.get(tenant_id, 0) + 1
            )
            self.path_meta_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )
            self.immutable_path_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) >= 3 and k[2] == tenant_id
            )
            self.hydrated_cache.delete_matching(
                lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
            )

    def invalidate_path(
        self,
        path: str | Path,
        *,
        tenant_id: str | None = None,
        allowed_dir: str | Path | None = None,
    ) -> None:
        """Atomically invalidate cached path-meta and immutable-path entries matching `path`."""
        path_str = str(path)
        norm_rel = os.path.normpath(path_str)
        is_abs = os.path.isabs(path_str)
        canon_candidates = {path_str, norm_rel}
        if allowed_dir is not None:
            try:
                resolved_root = str(Path(allowed_dir).resolve(strict=True))
                canon_candidates.add(os.path.normpath(os.path.join(resolved_root, norm_rel)))
            except OSError:
                resolved_root = str(Path(allowed_dir).resolve(strict=False))
                canon_candidates.add(os.path.normpath(os.path.join(resolved_root, norm_rel)))
        with self._gen_lock:
            if tenant_id is None:
                self._path_meta_generation += 1
                self._immutable_path_epoch += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
                self._tenant_immutable_generations[tenant_id] = (
                    self._tenant_immutable_generations.get(tenant_id, 0) + 1
                )
            self.path_meta_cache.delete_matching(
                lambda k: (
                    isinstance(k, tuple)
                    and len(k) >= 3
                    and (tenant_id is None or k[0] == tenant_id)
                    and (
                        k[1] in canon_candidates
                        or (
                            allowed_dir is None
                            and not is_abs
                            and isinstance(k[2], str)
                            and os.path.normpath(os.path.join(k[2], norm_rel)) == k[1]
                        )
                    )
                )
            )
            self.immutable_path_cache.delete_matching(
                lambda k: (
                    isinstance(k, tuple)
                    and len(k) >= 3
                    and (tenant_id is None or k[2] == tenant_id)
                    and (
                        k[1] in canon_candidates
                        or (
                            isinstance(k[1], str)
                            and os.path.normpath(k[1]) in canon_candidates
                        )
                        or (
                            isinstance(k[0], str)
                            and isinstance(k[1], str)
                            and os.path.normpath(os.path.join(k[0], k[1]))
                            in canon_candidates
                        )
                    )
                )
            )

    def clear(self) -> None:
        self.digest_cache.clear()
        self.invalidate_path_meta_cache()
        self.invalidate_immutable_page_cache()
        self.invalidate_hydrated_cache()

    def get_cache_stats(self) -> dict[str, dict[str, int]]:
        """Return bounded LRU hit/miss/eviction/byte telemetry for all caches."""
        return {
            "digest_cache": self.digest_cache.stats(),
            "path_meta_cache": self.path_meta_cache.stats(),
            "immutable_path_cache": self.immutable_path_cache.stats(),
            "hydrated_cache": self.hydrated_cache.stats(),
            "stat_fast_path": {
                "hits": self.stats["stat_fast_path_hits"],
                "misses": self.stats["stat_fast_path_misses"],
                "stale_evictions": self.stats["stat_stale_evictions"],
            },
        }

    def _has_hydrated_for_summary(
        self,
        summary: _VerifiedPageSummary,
        *,
        tenant_id: str,
        policy_digest: str,
        model_key: str | None = None,
        kv_dtype: str | None = None,
        delta_pos: int | None = None,
    ) -> bool:
        if self.hydrated_cache.max_entries <= 0 or self.hydrated_cache.max_bytes <= 0:
            return False
        return self.hydrated_cache.has_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 6
                and k[0] == tenant_id
                and k[1] == policy_digest
                and (model_key is None or k[2] == model_key)
                and k[3] == summary.sha256
                and (kv_dtype is None or k[4] == kv_dtype)
                and (delta_pos is None or k[5] == delta_pos)
            )
        )

    @staticmethod
    def _stat_page_bundle(
        path: str | Path,
        *,
        allowed_dir: str | Path,
        max_blob_bytes: int | None = None,
    ) -> tuple[_BundleStatIdentity, str, Path]:
        from mongrelkv import security as _mk_sec

        parent_fd, leaf, resolved = _mk_sec._open_confined_parent_dirfd(
            allowed_dir, str(path)
        )
        try:
            resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
            max_blob = (
                int(resolve_blob(max_blob_bytes))
                if callable(resolve_blob)
                else int(
                    max_blob_bytes
                    if max_blob_bytes is not None
                    else _mk_sec.MAX_MONGREL_KV_BLOB_BYTES
                )
            )
            blob_hint = getattr(_mk_sec, "_BLOB_LIMIT_OVERRIDE_HINT", None)
            page_id = _stat_confined_leaf_fd(
                parent_fd,
                leaf,
                max_blob,
                str(path),
                optional=False,
                override_hint=blob_hint,
            )
            assert page_id is not None
            stem = (
                leaf[: leaf.rfind(".")]
                if "." in leaf and leaf.rfind(".") > 0
                else leaf
            )
            raw_sidecar_id = _stat_confined_leaf_fd(
                parent_fd,
                f"{stem}.raw",
                max_blob,
                f"{stem}.raw",
                optional=True,
                override_hint=blob_hint,
            )
            manifest_id = _stat_confined_leaf_fd(
                parent_fd,
                f"{stem}.manifest.json",
                int(_mk_sec.MAX_MANIFEST_BYTES),
                f"{stem}.manifest.json",
                optional=True,
            )
            if (
                manifest_id is None
                and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
            ):
                manifest_id = _stat_confined_leaf_fd(
                    parent_fd,
                    f"{leaf}.manifest.json",
                    int(_mk_sec.MAX_MANIFEST_BYTES),
                    f"{leaf}.manifest.json",
                    optional=True,
                )
        finally:
            os.close(parent_fd)
        return (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            ),
            str(resolved),
            resolved,
        )

    @staticmethod
    def _read_page_bundle_with_id(
        path: str | Path,
        *,
        allowed_dir: str | Path,
        max_blob_bytes: int | None = None,
    ) -> tuple[
        bytes,
        bytes | None,
        bytes | None,
        Path,
        _BundleStatIdentity | None,
        str,
    ]:
        from mongrelkv import security as _mk_sec

        parent_fd, leaf, resolved = _mk_sec._open_confined_parent_dirfd(
            allowed_dir, str(path)
        )
        bundle_id_ok = True
        try:
            resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
            max_blob = (
                int(resolve_blob(max_blob_bytes))
                if callable(resolve_blob)
                else int(
                    max_blob_bytes
                    if max_blob_bytes is not None
                    else _mk_sec.MAX_MONGREL_KV_BLOB_BYTES
                )
            )
            blob_hint = getattr(_mk_sec, "_BLOB_LIMIT_OVERRIDE_HINT", None)
            raw_blob, page_id = _read_confined_leaf_fd_with_id(
                parent_fd,
                leaf,
                max_blob,
                str(path),
                optional=False,
                override_hint=blob_hint,
            )
            assert raw_blob is not None
            if page_id is None:
                bundle_id_ok = False
            stem = (
                leaf[: leaf.rfind(".")]
                if "." in leaf and leaf.rfind(".") > 0
                else leaf
            )
            raw_sidecar, raw_sidecar_id = _read_confined_leaf_fd_with_id(
                parent_fd,
                f"{stem}.raw",
                max_blob,
                f"{stem}.raw",
                optional=True,
                override_hint=blob_hint,
            )
            if raw_sidecar is not None and raw_sidecar_id is None:
                bundle_id_ok = False
            raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                parent_fd,
                f"{stem}.manifest.json",
                int(_mk_sec.MAX_MANIFEST_BYTES),
                f"{stem}.manifest.json",
                optional=True,
            )
            if (
                raw_manifest is None
                and f"{leaf}.manifest.json" != f"{stem}.manifest.json"
            ):
                raw_manifest, manifest_id = _read_confined_leaf_fd_with_id(
                    parent_fd,
                    f"{leaf}.manifest.json",
                    int(_mk_sec.MAX_MANIFEST_BYTES),
                    f"{leaf}.manifest.json",
                    optional=True,
                )
            if raw_manifest is not None and manifest_id is None:
                bundle_id_ok = False
        finally:
            os.close(parent_fd)
        bundle_id = (
            _BundleStatIdentity(
                page=page_id,
                manifest=manifest_id,
                raw_sidecar=raw_sidecar_id,
            )
            if (bundle_id_ok and page_id is not None)
            else None
        )
        return raw_blob, raw_manifest, raw_sidecar, resolved, bundle_id, str(resolved)

    @staticmethod
    def _read_page_bundle(
        path: str | Path,
        *,
        allowed_dir: str | Path,
        max_blob_bytes: int | None = None,
    ) -> tuple[bytes, bytes | None, bytes | None, Path]:
        raw_blob, raw_manifest, raw_sidecar, resolved, _, _ = (
            MongrelKVPageCache._read_page_bundle_with_id(
                path, allowed_dir=allowed_dir, max_blob_bytes=max_blob_bytes
            )
        )
        return raw_blob, raw_manifest, raw_sidecar, resolved

    def _recheck_summary_constraints(
        self,
        summary: _VerifiedPageSummary,
        *,
        expected_crc32: int | str | None = None,
        expected_sha256: str | None = None,
        expected_system_prompt_sha256: str | None = None,
        expected_base_fingerprint: str | bytes | None = None,
        expected_model_fingerprint: str | bytes | None = None,
        expected_tokenizer_fingerprint: str | bytes | None = None,
        expected_adapter_fingerprint: str | bytes | None = None,
        expected_prefix_token_sha256: str | bytes | None = None,
        hmac_required: bool = False,
        require_manifest: bool = False,
        current_unix_ts: int | None = None,
        max_blob_bytes: int | None = None,
        max_decoded_bytes: int | None = None,
    ) -> None:
        from mongrelkv import security as _mk_sec

        if hmac_required and not summary.hmac_verified:
            raise MongrelKVSecurityError(
                "Cached MongrelKV summary was not HMAC-verified under an HMAC-required policy"
            )

        resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
        eff_max_blob = (
            int(resolve_blob(max_blob_bytes))
            if callable(resolve_blob)
            else int(
                max_blob_bytes
                if max_blob_bytes is not None
                else _mk_sec.MAX_MONGREL_KV_BLOB_BYTES
            )
        )
        eff_max_decoded = (
            int(resolve_max_decoded_bytes(max_decoded_bytes))
            if callable(resolve_max_decoded_bytes)
            else int(
                max_decoded_bytes
                if max_decoded_bytes is not None
                else 4 * 1024 * 1024 * 1024
            )
        )
        fmt_fn = getattr(_mk_sec, "_format_ceiling_error", None)
        if summary.nbytes > eff_max_blob:
            blob_hint_fn = getattr(_mk_sec, "_blob_limit_override_hint", None)
            hint = blob_hint_fn(summary.nbytes) if callable(blob_hint_fn) else None
            msg = f"MKKV blob length {summary.nbytes} exceeds {eff_max_blob} bytes"
            if callable(fmt_fn):
                msg = fmt_fn(msg, hint)
            elif hint:
                msg = f"{msg} ({hint})"
            raise MongrelKVValidationError(msg)
        if isinstance(summary.page_metadata, MongrelKVPage):
            dec_bytes = _mkkv_page_decoded_fp32_bytes(summary.page_metadata)
            if dec_bytes > eff_max_decoded:
                dec_hint_fn = getattr(_mk_sec, "_decoded_limit_override_hint", None)
                hint = dec_hint_fn(dec_bytes) if callable(dec_hint_fn) else None
                msg = (
                    f"MKKV decoded FP32 size {dec_bytes} exceeds {eff_max_decoded} bytes"
                )
                if callable(fmt_fn):
                    msg = fmt_fn(msg, hint)
                elif hint:
                    msg = f"{msg} ({hint})"
                raise MongrelKVValidationError(msg)
        verify_blob_digests(
            b"",
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
        )
        recheck_manifest = dict(summary.manifest) if summary.manifest is not None else None
        if recheck_manifest is not None:
            recheck_manifest["content_hash"] = ""
            recheck_manifest["checksum"] = ""
        verify_page_security(
            b"",
            summary.page_metadata,
            manifest=recheck_manifest,
            raw_sidecar_bytes=None,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=summary.sha256,
            precomputed_crc32=summary.crc32,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=None,
            require_manifest=require_manifest,
            require_checksum=False,
            current_unix_ts=current_unix_ts,
        )

    def load_verified_summary(
        self,
        path: str | Path,
        *,
        allowed_dir: str | Path,
        tenant_id: str = "",
        expected_crc32: int | str | None = None,
        expected_sha256: str | None = None,
        expected_system_prompt_sha256: str | None = None,
        expected_base_fingerprint: str | bytes | None = None,
        expected_model_fingerprint: str | bytes | None = None,
        expected_tokenizer_fingerprint: str | bytes | None = None,
        expected_adapter_fingerprint: str | bytes | None = None,
        expected_prefix_token_sha256: str | bytes | None = None,
        hmac_key: bytes | str | None = None,
        require_manifest: bool = False,
        strict_bolt_geometry: bool = False,
        current_unix_ts: int | None = None,
        enforce_manifest_validity_ts: int | None = None,
        max_blob_bytes: int | None = None,
        max_decoded_bytes: int | None = None,
        strict_disk_reverify: bool | None = None,
        model_key: Any | None = None,
        kv_dtype: str | None = None,
        pos_offset: int | None = None,
    ) -> tuple[_VerifiedPageSummary, bytes | None, str]:
        """Verify page metadata via TOCTOU-safe stat-verified hydrated-first fast path, digest cache, or opt-in immutable cache."""
        from mongrelkv import security as _mk_sec

        resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
        eff_max_blob = (
            int(resolve_blob(max_blob_bytes))
            if callable(resolve_blob)
            else int(
                max_blob_bytes
                if max_blob_bytes is not None
                else _mk_sec.MAX_MONGREL_KV_BLOB_BYTES
            )
        )
        eff_max_decoded = (
            int(resolve_max_decoded_bytes(max_decoded_bytes))
            if callable(resolve_max_decoded_bytes)
            else int(
                max_decoded_bytes
                if max_decoded_bytes is not None
                else 4 * 1024 * 1024 * 1024
            )
        )
        if strict_disk_reverify is None:
            strict = self.strict_disk_reverify
        elif isinstance(strict_disk_reverify, bool):
            strict = strict_disk_reverify
        else:
            raise MongrelKVValidationError("strict_disk_reverify must be a bool")

        policy_digest = _compute_policy_digest(
            hmac_key=hmac_key,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            require_manifest=require_manifest,
            strict_bolt_geometry=strict_bolt_geometry,
        )
        norm_tenant = tenant_id or ""
        allowed_dir_key = str(Path(allowed_dir).resolve(strict=False))
        model_key_str = str(model_key) if model_key is not None else None

        # Opt-in immutable path cache (disabled by default: immutable_page_cache=False).
        if self.immutable_page_cache and not strict:
            imm_key = (
                allowed_dir_key,
                str(path),
                norm_tenant,
                policy_digest,
                bool(strict_bolt_geometry),
            )
            cached_summary = self.immutable_path_cache.get(imm_key)
            if cached_summary is not None:
                eff_ts = (
                    current_unix_ts
                    if current_unix_ts is not None
                    else (
                        enforce_manifest_validity_ts
                        if cached_summary.manifest is not None
                        else None
                    )
                )
                self._recheck_summary_constraints(
                    cached_summary,
                    expected_crc32=expected_crc32,
                    expected_sha256=expected_sha256,
                    expected_system_prompt_sha256=expected_system_prompt_sha256,
                    expected_base_fingerprint=expected_base_fingerprint,
                    expected_model_fingerprint=expected_model_fingerprint,
                    expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                    expected_adapter_fingerprint=expected_adapter_fingerprint,
                    expected_prefix_token_sha256=expected_prefix_token_sha256,
                    hmac_required=(hmac_key is not None),
                    require_manifest=require_manifest,
                    current_unix_ts=eff_ts,
                    max_blob_bytes=eff_max_blob,
                    max_decoded_bytes=eff_max_decoded,
                )
                self.stats["immutable_hits"] += 1
                return cached_summary, None, policy_digest
            self.stats["immutable_misses"] += 1

        # Default TOCTOU-safe stat-verified hydrated-first fast path:
        # stat (dev, ino, size, mtime_ns, ctime_ns) across page + manifest + .raw sidecar
        # via confined dirfd (follow_symlinks=False); skip full-file read & SHA-256/CRC32
        # ONLY when all stat identities match AND a matching hydrated MLX entry already exists.
        if (
            not self.immutable_page_cache
            and not strict
            and self.path_meta_cache.max_entries > 0
            and self.path_meta_cache.max_bytes > 0
        ):
            cur_bundle_id, stat_canon_key, _ = self._stat_page_bundle(
                path, allowed_dir=allowed_dir, max_blob_bytes=eff_max_blob
            )
            meta_key = (
                norm_tenant,
                stat_canon_key,
                allowed_dir_key,
                policy_digest,
                bool(strict_bolt_geometry),
            )
            cached_meta = self.path_meta_cache.get(meta_key)
            if cached_meta is not None:
                if cached_meta.bundle_id != cur_bundle_id:
                    # Fail-closed eviction on any stat identity mismatch (incl. ctime change).
                    self.path_meta_cache.delete(meta_key)
                    self.stats["stat_stale_evictions"] += 1
                    self.stats["stat_fast_path_misses"] += 1
                else:
                    eff_ts = (
                        current_unix_ts
                        if current_unix_ts is not None
                        else (
                            enforce_manifest_validity_ts
                            if cached_meta.summary.manifest is not None
                            else None
                        )
                    )
                    self._recheck_summary_constraints(
                        cached_meta.summary,
                        expected_crc32=expected_crc32,
                        expected_sha256=expected_sha256,
                        expected_system_prompt_sha256=expected_system_prompt_sha256,
                        expected_base_fingerprint=expected_base_fingerprint,
                        expected_model_fingerprint=expected_model_fingerprint,
                        expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                        expected_adapter_fingerprint=expected_adapter_fingerprint,
                        expected_prefix_token_sha256=expected_prefix_token_sha256,
                        hmac_required=(hmac_key is not None),
                        require_manifest=require_manifest,
                        current_unix_ts=eff_ts,
                        max_blob_bytes=eff_max_blob,
                        max_decoded_bytes=eff_max_decoded,
                    )
                    exp_delta: int | None = None
                    if pos_offset is not None:
                        if isinstance(cached_meta.summary.page_metadata, MongrelKVPage):
                            exp_delta = int(pos_offset) - _extract_captured_token_origin(
                                cached_meta.summary.to_loaded_page()
                            )
                        else:
                            exp_delta = 0
                    if self._has_hydrated_for_summary(
                        cached_meta.summary,
                        tenant_id=norm_tenant,
                        policy_digest=policy_digest,
                        model_key=model_key_str,
                        kv_dtype=kv_dtype,
                        delta_pos=exp_delta,
                    ):
                        self.stats["stat_fast_path_hits"] += 1
                        return cached_meta.summary, None, policy_digest
                    self.stats["stat_fast_path_misses"] += 1
            else:
                self.stats["stat_fast_path_misses"] += 1

        # Full confined read + pre/post fstat + cryptographic SHA-256/CRC32 verification.
        meta_gen_before = self._path_meta_epoch(norm_tenant)
        imm_gen_before = self._immutable_epoch(norm_tenant)
        (
            raw_blob,
            raw_manifest,
            raw_sidecar,
            resolved,
            read_bundle_id,
            read_canon_key,
        ) = self._read_page_bundle_with_id(
            path, allowed_dir=allowed_dir, max_blob_bytes=eff_max_blob
        )
        blob_sha, blob_crc = verify_blob_digests(
            raw_blob,
            expected_sha256=expected_sha256,
            expected_crc32=expected_crc32,
        )
        man_sha = (
            hashlib.sha256(raw_manifest).hexdigest()
            if raw_manifest is not None
            else ""
        )
        sidecar_sha = (
            hashlib.sha256(raw_sidecar).hexdigest()
            if raw_sidecar is not None
            else ""
        )
        digest_key = (
            blob_sha,
            man_sha,
            sidecar_sha,
            policy_digest,
            bool(strict_bolt_geometry),
        )
        hit = self.digest_cache.get(digest_key)
        if hit is not None:
            eff_ts = (
                current_unix_ts
                if current_unix_ts is not None
                else (
                    enforce_manifest_validity_ts
                    if hit.manifest is not None
                    else None
                )
            )
            self._recheck_summary_constraints(
                hit,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                expected_system_prompt_sha256=expected_system_prompt_sha256,
                expected_base_fingerprint=expected_base_fingerprint,
                expected_model_fingerprint=expected_model_fingerprint,
                expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=expected_adapter_fingerprint,
                expected_prefix_token_sha256=expected_prefix_token_sha256,
                hmac_required=(hmac_key is not None),
                require_manifest=require_manifest,
                current_unix_ts=eff_ts,
                max_blob_bytes=eff_max_blob,
                max_decoded_bytes=eff_max_decoded,
            )
            self.stats["digest_hits"] += 1
            if self.immutable_page_cache and not strict:
                imm_key = (
                    allowed_dir_key,
                    str(path),
                    norm_tenant,
                    policy_digest,
                    bool(strict_bolt_geometry),
                )
                self._put_immutable_if_epoch_matches(
                    norm_tenant, imm_gen_before, imm_key, hit, hit.est_bytes
                )
            if not strict and read_bundle_id is not None:
                self._put_path_meta_if_epoch_matches(
                    norm_tenant,
                    meta_gen_before,
                    (
                        norm_tenant,
                        read_canon_key,
                        allowed_dir_key,
                        policy_digest,
                        bool(strict_bolt_geometry),
                    ),
                    _PathMetaEntry(
                        bundle_id=read_bundle_id,
                        summary=hit,
                        canonical_path=read_canon_key,
                    ),
                    hit.est_bytes,
                )
            return hit, raw_blob, policy_digest

        self.stats["digest_misses"] += 1
        manifest = (
            _mk_sec.parse_strict_json_object(raw_manifest, "manifest")
            if raw_manifest is not None
            else None
        )
        page_meta = parse_mongrelkv_page_metadata(
            raw_blob,
            strict_bolt_geometry=strict_bolt_geometry,
            max_decoded_bytes=eff_max_decoded,
        )
        eff_ts = (
            current_unix_ts
            if current_unix_ts is not None
            else (
                enforce_manifest_validity_ts
                if manifest is not None
                else None
            )
        )
        verify_page_security(
            raw_blob,
            page_meta,
            manifest=manifest,
            raw_sidecar_bytes=raw_sidecar,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            precomputed_sha256=blob_sha,
            precomputed_crc32=blob_crc,
            expected_system_prompt_sha256=expected_system_prompt_sha256,
            expected_base_fingerprint=expected_base_fingerprint,
            expected_model_fingerprint=expected_model_fingerprint,
            expected_tokenizer_fingerprint=expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=expected_adapter_fingerprint,
            expected_prefix_token_sha256=expected_prefix_token_sha256,
            hmac_key=hmac_key,
            require_manifest=require_manifest,
            current_unix_ts=eff_ts,
        )
        page_meta = _strip_page_blob_views(page_meta)
        est_bytes = max(
            1024,
            len(raw_manifest or b"") + 4096,
        )
        summary = _VerifiedPageSummary(
            page_metadata=page_meta,
            sha256=blob_sha,
            crc32=blob_crc,
            nbytes=len(raw_blob),
            manifest=manifest,
            source_path=resolved,
            manifest_sha256=man_sha,
            raw_sidecar_sha256=sidecar_sha,
            strict_bolt_geometry=bool(strict_bolt_geometry),
            hmac_verified=hmac_key is not None,
            est_bytes=est_bytes,
        )
        self.digest_cache.put(digest_key, summary, est_bytes)
        if self.immutable_page_cache and not strict:
            imm_key = (
                allowed_dir_key,
                str(path),
                norm_tenant,
                policy_digest,
                bool(strict_bolt_geometry),
            )
            self._put_immutable_if_epoch_matches(
                norm_tenant, imm_gen_before, imm_key, summary, est_bytes
            )
        if not strict and read_bundle_id is not None:
            self._put_path_meta_if_epoch_matches(
                norm_tenant,
                meta_gen_before,
                (
                    norm_tenant,
                    read_canon_key,
                    allowed_dir_key,
                    policy_digest,
                    bool(strict_bolt_geometry),
                ),
                _PathMetaEntry(
                    bundle_id=read_bundle_id,
                    summary=summary,
                    canonical_path=read_canon_key,
                ),
                est_bytes,
            )
        return summary, raw_blob, policy_digest

    def load_pinned_blob(
        self,
        path: str | Path,
        summary: _VerifiedPageSummary,
        *,
        allowed_dir: str | Path,
    ) -> bytes:
        raw_blob, _, _, _ = self._read_page_bundle(path, allowed_dir=allowed_dir)
        verify_blob_digests(
            raw_blob,
            expected_sha256=summary.sha256,
            expected_crc32=summary.crc32,
        )
        return raw_blob

    def get_hydrated(self, key: Any) -> _HydratedMlxPage | None:
        hit = self.hydrated_cache.get(key)
        if hit is not None:
            self.stats["hydrated_hits"] += 1
            return hit
        self.stats["hydrated_misses"] += 1
        return None

    def put_hydrated(self, key: Any, entry: _HydratedMlxPage) -> bool:
        return self.hydrated_cache.put(key, entry, entry.nbytes)


_DEFAULT_CACHE_LOCK = threading.Lock()
_DEFAULT_PAGE_CACHE: MongrelKVPageCache | None = None


def get_default_mongrelkv_page_cache() -> MongrelKVPageCache:
    """Return the process-wide default bounded MongrelKV page cache (immutable_page_cache=False)."""
    global _DEFAULT_PAGE_CACHE
    with _DEFAULT_CACHE_LOCK:
        if _DEFAULT_PAGE_CACHE is None:
            _DEFAULT_PAGE_CACHE = MongrelKVPageCache()
        return _DEFAULT_PAGE_CACHE


def configure_default_mongrelkv_page_cache(
    *,
    immutable_page_cache: bool = False,
    strict_disk_reverify: bool | None = None,
    path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
    path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
    hydrated_cache_max_entries: int = DEFAULT_HYDRATED_CACHE_MAX_ENTRIES,
    hydrated_cache_max_bytes: int = DEFAULT_HYDRATED_CACHE_MAX_BYTES,
) -> MongrelKVPageCache:
    """Configure and replace the process-wide default MongrelKV page cache."""
    global _DEFAULT_PAGE_CACHE
    cache = MongrelKVPageCache(
        immutable_page_cache=immutable_page_cache,
        strict_disk_reverify=strict_disk_reverify,
        path_meta_cache_max_entries=path_meta_cache_max_entries,
        path_meta_cache_max_bytes=path_meta_cache_max_bytes,
        hydrated_cache_max_entries=hydrated_cache_max_entries,
        hydrated_cache_max_bytes=hydrated_cache_max_bytes,
    )
    with _DEFAULT_CACHE_LOCK:
        _DEFAULT_PAGE_CACHE = cache
    return cache


def is_complete_pure_gqa_mongrelkv(model: Any, page: Any) -> bool:
    """Return True iff `page` is a complete pure-GQA MKKV page covering every concrete layer."""
    if not HAS_MONGRELKV or not isinstance(page, MongrelKVPage):
        return False
    if page.has_local_layers or getattr(page, "is_mla", False):
        return False
    caps = describe_omlx_mongrelkv_capabilities(model)
    if (
        not caps.supports_mkkv
        or caps.is_looped
        or caps.swa_layers
        or caps.gdn_layers
        or caps.mamba2_layers
        or caps.mla_layers
        or caps.concrete_layers <= 0
        or len(caps.global_layers) != caps.concrete_layers
    ):
        return False
    page_lids = tuple(sorted(layer.layer_id for layer in page.layers))
    return page_lids == caps.global_layers


def _strip_page_blob_views(page: Any) -> Any:
    """Return a metadata-only copy with raw wire views cleared so raw blobs can be GC'd."""
    if isinstance(page, MongrelKVPage):
        stripped_layers = tuple(
            replace(
                layer,
                k_data=None,
                v_data=None,
                k_scales_f16=None,
                v_scales_f16=None,
            )
            for layer in page.layers
        )
        return replace(page, layers=stripped_layers)
    if isinstance(page, Qwen4StatePage):
        stripped_layers = tuple(
            replace(
                layer,
                k_bytes=None,
                v_bytes=None,
                gdn=(
                    replace(layer.gdn, raw_state_bytes=None)
                    if layer.gdn is not None
                    else None
                ),
            )
            for layer in page.layers
        )
        return replace(page, layers=stripped_layers)
    if isinstance(page, CascadeStatePage):
        stripped_attn = tuple(
            replace(alayer, k_bytes=b"", v_bytes=b"")
            for alayer in page.attn_layers
        )
        stripped_mamba = tuple(
            replace(mlayer, raw_state_bytes=None)
            for mlayer in page.mamba_layers
        )
        return replace(
            page,
            attn_layers=stripped_attn,
            mamba_layers=stripped_mamba,
        )
    return page


def _mkkv_page_decoded_fp32_bytes(page: Any) -> int:
    """Exact worst-case expanded FP32 byte size of an MKKV page (1 plane for MLA, 2 for K+V)."""
    planes = 1 if getattr(page, "is_mla", False) else 2
    return sum(
        int(page.n_tokens) * int(page.n_kv_heads) * int(layer.head_dim) * planes * 4
        for layer in page.layers
    )


def estimate_mongrelkv_resident_bytes(
    prepared: PreparedMongrelKVInjection, model: Any
) -> int:
    """Estimate peak live MLX memory bytes required to hydrate `prepared`.

    Accounts for:
    - MKKV single-page hydration: staged/LRU-retained tensors PLUS separate
      `KVCache` buffers rounded up to `KVCache.step` (256-token blocks).
    - MKKV multi-page hydration: per-page staged/LRU tensors PLUS concatenated
      composition tensors PLUS 256-token block-rounded `KVCache` buffers.
    - Hybrid MHSP/CHSP hydration: 256-token block-rounded attention KV plus
      FP32 recurrent states (floored at 4x blob bytes for INT8_G32 128/34 expansion).
    """
    dtype_name = _infer_model_dtype_name_pure(model)
    elem_bytes = 4 if dtype_name == "float32" else 2
    kv_step = 256
    mkkv_staged_bytes = 0
    mkkv_total_tokens = 0
    mkkv_per_token_bytes = 0
    mkkv_transient_fp32 = 0
    mkkv_first_pos = int(prepared.pos_offset)
    hybrid_total = 0
    for rp in prepared.resolved_pages:
        pg = rp.page
        if isinstance(pg, MongrelKVPage):
            planes = 1 if getattr(pg, "is_mla", False) else 2
            per_tok = sum(
                int(pg.n_kv_heads) * int(layer.head_dim) * planes * elem_bytes
                for layer in pg.layers
            )
            mkkv_per_token_bytes = max(mkkv_per_token_bytes, per_tok)
            mkkv_total_tokens += int(pg.n_tokens)
            mkkv_staged_bytes += int(pg.n_tokens) * per_tok
            if elem_bytes < 4 and pg.layers:
                # Account for transient per-layer FP32 staging tensor before `_cast_checked_mx`.
                max_layer_fp32 = max(
                    int(pg.n_tokens)
                    * int(pg.n_kv_heads)
                    * int(layer.head_dim)
                    * planes
                    * 4
                    for layer in pg.layers
                )
                mkkv_transient_fp32 = max(mkkv_transient_fp32, max_layer_fp32)
        elif isinstance(pg, Qwen4StatePage):
            nbytes = int(getattr(rp.loaded, "nbytes", 0))
            hdr = pg.header
            n_pos = int(pg.envelope.n_pos)
            kv_alloc_pos = ((n_pos + kv_step - 1) // kv_step) * kv_step
            kv_resident = (
                (int(hdr.n_qsa) + int(hdr.has_mtp))
                * kv_alloc_pos
                * int(hdr.n_kv_heads)
                * int(hdr.head_dim)
                * 2
                * elem_bytes
            )
            rec_resident = (
                int(hdr.n_gdn)
                * (int(hdr.gdn_conv_elements()) + int(hdr.gdn_state_elements()))
                * 4
                + (int(hdr.ple_conv_elements()) + int(hdr.nextn_elements())) * 4
                + int(hdr.n_qsa) * int(hdr.indexer_ring_elements()) * 4
            )
            hybrid_total += max(kv_resident + rec_resident, nbytes * 4)
        elif isinstance(pg, CascadeStatePage):
            nbytes = int(getattr(rp.loaded, "nbytes", 0))
            hdr = pg.header
            n_pos = int(pg.envelope.n_pos)
            kv_alloc_pos = ((n_pos + kv_step - 1) // kv_step) * kv_step
            kv_resident = (
                int(hdr.n_attn)
                * kv_alloc_pos
                * int(hdr.n_kv_heads)
                * int(hdr.head_dim)
                * 2
                * elem_bytes
            )
            rec_resident = (
                int(hdr.n_mamba)
                * (int(hdr.conv_elements()) + int(hdr.ssm_elements()))
                * 4
                + int(hdr.hidden) * 4
            )
            hybrid_total += max(kv_resident + rec_resident, nbytes * 4)
        elif hasattr(pg, "envelope"):
            nbytes = int(getattr(rp.loaded, "nbytes", 0))
            hybrid_total += nbytes * 4
    mkkv_peak = 0
    if mkkv_total_tokens > 0:
        kv_alloc_tokens = (
            (mkkv_first_pos + mkkv_total_tokens + kv_step - 1) // kv_step
        ) * kv_step
        kv_alloc_bytes = kv_alloc_tokens * mkkv_per_token_bytes
        staged_mult = 2 if prepared.is_multi_page else 1
        mkkv_peak = staged_mult * mkkv_staged_bytes + kv_alloc_bytes + mkkv_transient_fp32
    return mkkv_peak + hybrid_total


def _parse_manifest_mla_split(
    manifest: Mapping[str, Any] | None,
) -> tuple[int, int] | None:
    """Parse unique `mla_<kv_lora_rank>_<qk_rope_head_dim>` from manifest position_contract (fail closed)."""
    if not isinstance(manifest, Mapping):
        return None
    pc = manifest.get("position_contract")
    if not isinstance(pc, str) or not pc:
        return None
    lower = pc.lower()
    marker = "mla_"
    first_idx = lower.find(marker)
    if first_idx < 0:
        return None
    if lower.find(marker, first_idx + len(marker)) >= 0:
        raise MongrelKVCompatibilityError(
            f"Conflicting multiple MLA split declarations in position_contract: {pc!r}"
        )
    if first_idx > 0 and lower[first_idx - 1] not in (":", "/", ";", " "):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    parts = pc[first_idx + len(marker) :].split("_")
    if (
        len(parts) != 2
        or not (1 <= len(parts[0]) <= 6)
        or not (1 <= len(parts[1]) <= 6)
        or not parts[0].isascii()
        or not parts[1].isascii()
        or not parts[0].isdigit()
        or not parts[1].isdigit()
    ):
        raise MongrelKVCompatibilityError(
            f"Malformed MLA position_contract split declaration: {pc!r}"
        )
    r_val, p_val = int(parts[0]), int(parts[1])
    if r_val <= 0:
        raise MongrelKVCompatibilityError(
            f"Invalid MLA kv_lora_rank in position_contract: {pc!r}"
        )
    return r_val, p_val


def _validate_mla_layer_split(
    lid: int,
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    layer_head_dim: int,
    layer_quant: Any,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    """Enforce fail-closed MLA `(kv_lora_rank, qk_rope_head_dim)` split compatibility."""
    exp_mla_hd = kv_lora_rank + qk_rope_head_dim
    if int(layer_head_dim) != exp_mla_hd:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} head_dim={layer_head_dim} != "
            f"model kv_lora_rank+qk_rope_head_dim ({kv_lora_rank}+{qk_rope_head_dim}={exp_mla_hd})"
        )
    declared_split = _parse_manifest_mla_split(manifest)
    if layer_quant == KvQuantKind.MLA_INT4_G32_FWHT_B512:
        if (
            kv_lora_rank != _MLA_B512_ROT_DIM
            or qk_rope_head_dim != (_MLA_B512_HEAD_DIM - _MLA_B512_ROT_DIM)
        ):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} quant mla_int4_g32_fwht_b512 requires exact "
                f"(kv_lora_rank=512, qk_rope_head_dim=64), got ({kv_lora_rank}, {qk_rope_head_dim})"
            )
        if declared_split is not None and declared_split != (kv_lora_rank, qk_rope_head_dim):
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
                f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
            )
        return
    if declared_split is None:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} requires explicit manifest "
            f"position_contract='engine_post_rope:mla_{kv_lora_rank}_{qk_rope_head_dim}' "
            "to prevent cross-split (c_kv/k_pe) corruption"
        )
    if declared_split != (kv_lora_rank, qk_rope_head_dim):
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla layer {lid} manifest split {declared_split} != "
            f"model (kv_lora_rank={kv_lora_rank}, qk_rope_head_dim={qk_rope_head_dim})"
        )


def _cast_checked_mx(arr_f32: np.ndarray, dtype: mx.Dtype) -> mx.array:
    out = _stage_mx_array(arr_f32, dtype)
    _eval_and_assert_all_finite_mx((out,), label=str(dtype))
    return out


def _check_layer_kv_geometry(
    model: Any, layer_idx: int, page_n_kv_heads: int, page_head_dim: int
) -> None:
    layers = _get_model_layers(model)
    if layer_idx < 0 or layer_idx >= len(layers):
        raise MongrelKVCompatibilityError(
            f"Page layer index {layer_idx} out of range for model with {len(layers)} layers"
        )
    layer = layers[layer_idx]
    attn = getattr(layer, "self_attn", None) or getattr(layer, "mixer", None)
    if attn is None:
        return
    m_kv = getattr(attn, "n_kv_heads", None)
    if m_kv is None:
        m_kv = getattr(attn, "num_key_value_heads", None)
    m_hd = getattr(attn, "head_dim", None)
    if m_kv is not None and int(m_kv) != int(page_n_kv_heads):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} n_kv_heads mismatch: model={m_kv}, page={page_n_kv_heads}"
        )
    if m_hd is not None and int(m_hd) != int(page_head_dim):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_idx} head_dim mismatch: model={m_hd}, page={page_head_dim}"
        )


def _parse_chsp_pattern_slots(layer_pattern: bytes, expected_entries: int) -> list[str]:
    if not layer_pattern:
        return []
    try:
        pat_str = layer_pattern.decode("ascii")
    except UnicodeDecodeError as exc:
        raise MongrelKVValidationError(
            "CHSP layer_pattern must be valid ASCII"
        ) from exc
    slots: list[str] = []
    for ch in pat_str:
        if ch == "M":
            slots.append("M")
        elif ch in ("*", "A"):
            slots.append("*")
        elif ch in ("E", "-"):
            continue
        else:
            raise MongrelKVValidationError(
                f"CHSP layer_pattern contains unsupported char {ch!r}"
            )
    if len(slots) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP layer_pattern has {len(slots)} stateful layers != n_mamba+n_attn ({expected_entries})"
        )
    return slots


def _resolve_ple_eos_token_id(model: Any) -> int:
    for obj in (
        getattr(model, "args", None),
        getattr(getattr(model, "args", None), "text_config", None),
    ):
        if obj is None:
            continue
        val = (
            obj.get("eos_token_id")
            if isinstance(obj, Mapping)
            else getattr(obj, "eos_token_id", None)
        )
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, list) and val and isinstance(val[0], int):
            return val[0]
    return 0


def validate_mongrelkv_model_compatibility(
    model: Any,
    page_or_loaded: Any,
    *,
    pos_offset: int = 0,
    num_prompt_tokens: int | None = None,
) -> None:
    """Validate page-to-model architecture, layer types, geometry, and pos_offset fail-closed.

    Uses pure-Python/NumPy model inspection (zero MLX/Metal ops) so it is safe to run on
    FastAPI's asyncio event loop before dispatching onto the scheduler's MLX stream.
    """
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError(
            "mongrelkv package is not installed; install mongrelkv to enable MongrelKV"
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV page hydration is unsupported for looped/recurrent-depth models"
        )
    page = (
        page_or_loaded.page
        if isinstance(page_or_loaded, LoadedMongrelKVPage)
        else page_or_loaded
    )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVCompatibilityError(
            f"pos_offset must be a non-negative integer, got {pos_offset!r}"
        )
    if num_prompt_tokens is not None:
        if num_prompt_tokens <= 0:
            raise MongrelKVCompatibilityError("Prompt must contain at least one token")
        if pos_offset >= num_prompt_tokens:
            raise MongrelKVCompatibilityError(
                f"pos_offset ({pos_offset}) must be strictly less than prompt length ({num_prompt_tokens})"
            )

    model_layers = _get_model_layers(model)
    if not model_layers:
        raise MongrelKVCompatibilityError("Target model exposes zero decoder layers")
    concrete_n = _concrete_layer_count(model, model_layers)
    target_dtype = _infer_model_dtype_name_pure(model)
    captured_origin = _extract_captured_token_origin(page_or_loaded)

    if isinstance(page, MongrelKVPage):
        model_recurrents = [
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) in ("gdn", "mamba2")
        ]
        if model_recurrents:
            raise MongrelKVCompatibilityError(
                f"Stateless MKKV pages cannot hydrate hybrid recurrent model with "
                f"GDN/Mamba2 layers {model_recurrents[:4]}; use MHSP or CHSP hybrid state pages"
            )
        is_mla = bool(getattr(page, "is_mla", False))
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
        if is_mla and page.n_kv_heads != 1:
            raise MongrelKVCompatibilityError(
                f"MKKV generic_mla requires n_kv_heads=1, got {page.n_kv_heads}"
            )
        delta_pos = pos_offset - captured_origin
        seen_lids: set[int] = set()
        page_globals: set[int] = set()
        page_swas: set[int] = set()
        for layer in page.layers:
            lid = layer.layer_id
            if lid < 0 or lid >= concrete_n:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer_id {lid} out of range for concrete layer count {concrete_n}"
                )
            if lid in seen_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MKKV layer_id {lid}")
            seen_lids.add(lid)
            if getattr(page, "has_decoded_tensors", True) and (
                target_dtype == "float16"
                or not isinstance(page_or_loaded, LoadedMongrelKVPage)
            ):
                _check_finite_numpy(layer.k, target_dtype=target_dtype)
                if not is_mla and layer.v is not None:
                    _check_finite_numpy(layer.v, target_dtype=target_dtype)
            kind = _classify_model_layer(model_layers[lid])
            if is_mla:
                if kind != "mla_attention":
                    raise MongrelKVCompatibilityError(
                        f"MKKV generic_mla layer {lid} cannot hydrate into non-MLA layer kind {kind!r}"
                    )
                attn = getattr(model_layers[lid], "self_attn", None)
                kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(attn)
                manifest_obj = (
                    page_or_loaded.manifest
                    if isinstance(page_or_loaded, LoadedMongrelKVPage)
                    and isinstance(page_or_loaded.manifest, Mapping)
                    else None
                )
                _validate_mla_layer_split(
                    lid,
                    kv_lora_rank=kv_lora_rank,
                    qk_rope_head_dim=qk_rope_head_dim,
                    layer_head_dim=int(layer.head_dim),
                    layer_quant=layer.quant,
                    manifest=manifest_obj,
                )
                page_globals.add(lid)
                if delta_pos != 0 and qk_rope_head_dim > 0:
                    _infer_layer_rope_params(model, lid, qk_rope_head_dim)
                continue

            if kind in ("gdn", "mamba2", "other", "mla_attention"):
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} cannot hydrate into {kind} layer"
                )
            model_is_global = kind == "full_attention"
            if model_is_global != layer.is_global:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} is_global={layer.is_global} mismatches model layer kind {kind!r}"
                )
            if layer.is_global:
                page_globals.add(lid)
            else:
                page_swas.add(lid)
                if delta_pos != 0:
                    raise MongrelKVCompatibilityError(
                        f"MKKV layer {lid} is marked non-global; non-zero RoPE delta "
                        f"({delta_pos}) is unsupported"
                    )
            _check_layer_kv_geometry(model, lid, page.n_kv_heads, layer.head_dim)
            if delta_pos != 0:
                _infer_layer_rope_params(model, lid, layer.head_dim)

        if is_mla:
            model_mlas = {
                i
                for i in range(concrete_n)
                if _classify_model_layer(model_layers[i]) == "mla_attention"
            }
            if page_globals != model_mlas:
                raise MongrelKVCompatibilityError(
                    f"MKKV generic_mla layer set {sorted(page_globals)} does not cover all model MLA layers {sorted(model_mlas)}"
                )
            return

        model_globals = {
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) == "full_attention"
        }
        model_swas = {
            i
            for i in range(concrete_n)
            if _classify_model_layer(model_layers[i]) == "sliding_attention"
        }
        if page_globals != model_globals:
            raise MongrelKVCompatibilityError(
                f"MKKV global layer set {sorted(page_globals)} does not cover all model global layers {sorted(model_globals)}"
            )
        if page_swas and page_swas != model_swas:
            raise MongrelKVCompatibilityError(
                f"MKKV partial SWA layer set {sorted(page_swas)} leaves sliding-window layers inconsistent (model SWA={sorted(model_swas)})"
            )
        return

    if isinstance(page, Qwen4StatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MHSP hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "MHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        if len(model_layers) != hdr.n_layers:
            raise MongrelKVCompatibilityError(
                f"Unsupported architecture for MHSP: model has {len(model_layers)} layers "
                f"!= MHSP n_layers ({hdr.n_layers})"
            )
        mhsp_tensors_decoded = bool(getattr(page, "tensors_decoded", True))
        if mhsp_tensors_decoded:
            if page.tok_hist is not None and len(page.tok_hist) > 0:
                if int(np.min(page.tok_hist)) < 0 or (
                    hdr.vocab > 0 and int(np.max(page.tok_hist)) >= hdr.vocab
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP tok_hist contains out-of-range token IDs for vocab={hdr.vocab}"
                    )
            if page.ple_conv is not None:
                _check_finite_numpy(page.ple_conv, target_dtype=target_dtype)
            if page.last_h_nextn is not None:
                _check_finite_numpy(page.last_h_nextn, target_dtype="float32")
        seen_lids: set[int] = set()
        seen_mtp = False
        ple_hydrated = False
        model_ple_indices = [
            i for i, ml in enumerate(model_layers) if getattr(ml, "ple", None) is not None
        ]
        if model_ple_indices and model_ple_indices != [hdr.ple_index]:
            raise MongrelKVCompatibilityError(
                f"MHSP ple_index={hdr.ple_index} mismatches model PLE layer(s) {model_ple_indices}"
            )
        for layer in page.layers:
            lid = layer.row.layer_id
            ltype = layer.row.layer_type
            if ltype == MHSP_LAYER_TYPE_MTP:
                if seen_mtp:
                    raise MongrelKVCompatibilityError("Duplicate MHSP MTP layer row")
                seen_mtp = True
                continue
            if lid < 0 or lid >= hdr.n_layers:
                raise MongrelKVCompatibilityError(
                    f"MHSP layer_id {lid} out of range for n_layers={hdr.n_layers}"
                )
            if lid in seen_lids:
                raise MongrelKVCompatibilityError(f"Duplicate MHSP layer_id {lid}")
            seen_lids.add(lid)
            ml = model_layers[lid]
            if ltype == MHSP_LAYER_TYPE_QSA:
                if mhsp_tensors_decoded:
                    if layer.k_bytes is None or layer.v_bytes is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} is missing required K/V payload"
                        )
                elif (layer.row.presence & MHSP_PRESENCE_KV) == 0:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} is missing required K/V payload"
                    )
                attn = getattr(ml, "self_attn", None)
                if attn is None or _classify_model_layer(ml) != "full_attention":
                    raise MongrelKVCompatibilityError(
                        f"Unsupported architecture for MHSP QSA layer {lid}"
                    )
                if getattr(attn, "indexer", None) is not None:
                    if mhsp_tensors_decoded:
                        if layer.indexer is None:
                            raise MongrelKVCompatibilityError(
                                f"MHSP QSA layer {lid} missing indexer state required by model"
                            )
                        _check_finite_numpy(layer.indexer.ring, target_dtype=target_dtype)
                        _check_finite_numpy(
                            layer.indexer.pooled_keys, target_dtype=target_dtype
                        )
                    elif (layer.row.presence & MHSP_PRESENCE_INDEXER) == 0:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state required by model"
                        )
                _check_layer_kv_geometry(model, lid, hdr.n_kv_heads, hdr.head_dim)
                if mhsp_tensors_decoded:
                    _validate_hybrid_kv_wire(
                        layer.k_bytes,
                        hdr.kv_type,
                        (n_pos, hdr.n_kv_heads, hdr.head_dim),
                        target_dtype=target_dtype,
                    )
                    _validate_hybrid_kv_wire(
                        layer.v_bytes,
                        hdr.kv_type,
                        (n_pos, hdr.n_kv_heads, hdr.head_dim),
                        target_dtype=target_dtype,
                    )
            elif ltype == MHSP_LAYER_TYPE_GDN:
                if mhsp_tensors_decoded:
                    has_state = (
                        layer.gdn is not None
                        and layer.gdn.conv_state is not None
                        and (
                            layer.gdn.state is not None
                            or getattr(layer.gdn, "raw_state_bytes", None) is not None
                        )
                    )
                    if not has_state:
                        raise MongrelKVCompatibilityError(
                            f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                        )
                elif (
                    layer.row.presence & (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV)
                ) != (MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} is missing required conv_state or recurrent state"
                    )
                lin = getattr(ml, "linear_attn", None)
                if lin is None:
                    raise MongrelKVCompatibilityError(
                        f"Unsupported architecture for MHSP: layer {lid} has no linear_attn GDN module"
                    )
                if (
                    int(lin.n_k) != hdr.gdn_nk
                    or int(lin.n_v) != hdr.gdn_nv
                    or int(lin.dk) != hdr.gdn_dk
                    or int(lin.dv) != hdr.gdn_dv
                    or int(lin.conv_kernel_size) != hdr.gdn_dconv
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} geometry mismatches target model"
                    )
                if mhsp_tensors_decoded:
                    _check_finite_numpy(layer.gdn.conv_state, target_dtype=target_dtype)
                    if layer.gdn.state is not None:
                        _check_finite_numpy(layer.gdn.state, target_dtype="float32")
                if lid == hdr.ple_index:
                    ple_hydrated = True
            else:
                raise MongrelKVCompatibilityError(
                    f"Unsupported MHSP layer_type {ltype}"
                )
        if model_ple_indices and not ple_hydrated:
            raise MongrelKVCompatibilityError(
                f"MHSP did not populate model PLE layer {hdr.ple_index}"
            )
        return

    if isinstance(page, CascadeStatePage):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for CHSP hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "CHSP hybrid-state manifests require captured_token_origin to be unset or 0"
            )
        hdr = page.header
        n_pos = page.envelope.n_pos
        expected_entries = hdr.n_mamba + hdr.n_attn
        pattern_slots = _parse_chsp_pattern_slots(hdr.layer_pattern, expected_entries)
        args = getattr(model, "args", None)
        if args is not None:
            for attr, exp in (
                ("mamba_num_heads", hdr.ssm_n_heads),
                ("mamba_head_dim", hdr.ssm_head_dim),
                ("ssm_state_size", hdr.ssm_state_size),
                ("conv_kernel", hdr.ssm_conv_kernel),
                ("n_groups", hdr.ssm_n_groups),
                ("num_key_value_heads", hdr.n_kv_heads),
            ):
                val = getattr(args, attr, None)
                if val is not None and int(val) != exp:
                    raise MongrelKVCompatibilityError(
                        f"CHSP {attr}={exp} mismatches model {val}"
                    )
            m_hd = getattr(args, "head_dim", None)
            if m_hd is None and getattr(args, "num_attention_heads", None):
                m_hd = int(args.hidden_size) // int(args.num_attention_heads)
            if m_hd is not None and int(m_hd) != hdr.head_dim:
                raise MongrelKVCompatibilityError(
                    f"CHSP head_dim={hdr.head_dim} mismatches model {m_hd}"
                )
        model_slots: list[str] = []
        for ml in model_layers:
            kind = _classify_model_layer(ml)
            if kind == "mamba2":
                model_slots.append("M")
            elif kind == "full_attention":
                model_slots.append("*")
            elif kind == "sliding_attention":
                raise MongrelKVCompatibilityError(
                    "CHSP does not support sliding-window attention layers"
                )
            elif kind == "gdn":
                raise MongrelKVCompatibilityError(
                    "CHSP does not support GDN linear-attention layers"
                )
        if len(model_slots) != expected_entries:
            raise MongrelKVCompatibilityError(
                f"Unsupported architecture for CHSP: stateful layers {len(model_slots)} "
                f"!= n_mamba+n_attn ({expected_entries})"
            )
        if (
            model_slots.count("M") != hdr.n_mamba
            or model_slots.count("*") != hdr.n_attn
        ):
            raise MongrelKVCompatibilityError(
                f"CHSP slot count mismatch: model has ({model_slots.count('M')} Mamba, "
                f"{model_slots.count('*')} Attn), page has ({hdr.n_mamba}, {hdr.n_attn})"
            )
        if pattern_slots and model_slots != pattern_slots:
            raise MongrelKVCompatibilityError(
                "CHSP layer_pattern mismatches loaded model layer sequence"
            )
        if bool(getattr(page, "tensors_decoded", True)):
            if (
                len(page.mamba_layers) != hdr.n_mamba
                or len(page.attn_layers) != hdr.n_attn
            ):
                raise MongrelKVCompatibilityError(
                    "CHSP payload layer count does not match header n_mamba/n_attn"
                )
            for idx, mlayer in enumerate(page.mamba_layers):
                if mlayer.conv_state is None or (
                    mlayer.ssm_state is None
                    and getattr(mlayer, "raw_state_bytes", None) is None
                ):
                    raise MongrelKVCompatibilityError(
                        f"CHSP Mamba layer {idx} is missing conv_state or ssm_state"
                    )
                _check_finite_numpy(mlayer.conv_state, target_dtype=target_dtype)
                if mlayer.ssm_state is not None:
                    _check_finite_numpy(mlayer.ssm_state, target_dtype="float32")
            for idx, alayer in enumerate(page.attn_layers):
                if alayer.k_bytes is None or alayer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"CHSP attention layer {idx} is missing K/V payload"
                    )
                _validate_hybrid_kv_wire(
                    alayer.k_bytes,
                    hdr.kv_type,
                    (n_pos, hdr.n_kv_heads, hdr.head_dim),
                    target_dtype=target_dtype,
                )
                _validate_hybrid_kv_wire(
                    alayer.v_bytes,
                    hdr.kv_type,
                    (n_pos, hdr.n_kv_heads, hdr.head_dim),
                    target_dtype=target_dtype,
                )
            if page.last_hidden is not None:
                _check_finite_numpy(page.last_hidden, target_dtype="float32")
        return

    raise MongrelKVCompatibilityError(
        f"Unsupported MongrelKV page type: {type(page).__name__}"
    )


def _parse_mkkv_scope8_compat(
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
) -> Any:
    """Parse canonical MKKV v1/v2 scope_id = 8 ('generic_global') pages via canonical mongrelkv."""
    return parse_mongrelkv_page(blob, strict_bolt_geometry=strict_bolt_geometry)


def _encode_mkkv_scope8_compat(
    *,
    version: int,
    n_tokens: int,
    n_kv_heads: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    quant: Any = None,
    layer_quants: Mapping[int, Any] | None = None,
    strict_bolt_geometry: bool = False,
) -> bytes:
    """Encode canonical MKKV v1/v2 scope_id = 8 ('generic_global') wire bytes via canonical mongrelkv."""
    if version == 1:
        qk = quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
        return encode_mkkv_v1(
            scope=GENERIC_GLOBAL_SCOPE,
            quant=qk,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    if version == 2:
        assert layer_quants is not None
        lqs = {
            int(lid): (
                q if isinstance(q, KvQuantKind) else KvQuantKind.from_str(str(q))
            )
            for lid, q in layer_quants.items()
        }
        return encode_mkkv_v2(
            scope=GENERIC_GLOBAL_SCOPE,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=lqs,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def _load_mongrelkv_page_compat(
    path: str | Path,
    *,
    allowed_dir: str | Path,
    strict_bolt_geometry: bool = False,
    **kwargs: Any,
) -> Any:
    """Load and verify a MongrelKV page in a single read (canonical mongrelkv supports scope_id=8)."""
    return load_mongrelkv_page(
        path,
        allowed_dir=allowed_dir,
        strict_bolt_geometry=strict_bolt_geometry,
        **kwargs,
    )


def _validate_composed_pages_compatibility(
    loaded_pages: Sequence[Any],
    *,
    max_decoded_bytes: int | None = None,
) -> int:
    """Validate multi-page family, scope, geometry, provenance, and combined FP32 budget."""
    if len(loaded_pages) > MAX_PAGES_PER_REQUEST:
        raise MongrelKVValidationError(
            f"Multi-page composition has {len(loaded_pages)} pages, exceeding "
            f"MAX_PAGES_PER_REQUEST ({MAX_PAGES_PER_REQUEST})"
        )
    first_loaded = loaded_pages[0]
    first_page = first_loaded.page
    total_decoded = 0

    if len(loaded_pages) > 1:
        for idx, ld in enumerate(loaded_pages):
            pg = ld.page
            if not isinstance(pg, MongrelKVPage):
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition is only supported for stateless MKKV attention pages "
                    f"(generic_global, fa_*, generic_mla); page[{idx}] is recurrent hybrid "
                    f"{type(pg).__name__} whose recurrent hidden states cannot be concatenated or RoPE-rebased"
                )
            if pg.has_local_layers:
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition requires global-only MKKV pages (no local SWA layers); "
                    f"page[{idx}] uses scope {pg.scope!r} containing local SWA layers"
                )

        first_is_mla = bool(getattr(first_page, "is_mla", False))
        first_lids = first_page.layer_ids
        first_n_kv = int(first_page.n_kv_heads)
        first_hds = tuple(int(lv.head_dim) for lv in first_page.layers)
        base_fps = [ld.base_fingerprint for ld in loaded_pages]
        non_null_base_fps = [bf for bf in base_fps if bf is not None]
        if non_null_base_fps and any(bf != non_null_base_fps[0] for bf in base_fps):
            raise MongrelKVCompatibilityError(
                "All pages in a multi-page composition must share identical base_fingerprint provenance"
            )
        folded_per_page: list[bool | None] = []
        for ld in loaded_pages:
            man = ld.manifest if isinstance(ld.manifest, Mapping) else None
            bf_obj = man.get("base_fingerprint") if isinstance(man, Mapping) else None
            fv = bf_obj.get("is_oscar_rv_folded") if isinstance(bf_obj, Mapping) else None
            folded_per_page.append(fv if isinstance(fv, bool) else None)
        non_null_folded = [fv for fv in folded_per_page if fv is not None]
        if non_null_folded and any(fv != non_null_folded[0] for fv in folded_per_page):
            raise MongrelKVCompatibilityError(
                "All pages in a multi-page composition must agree on is_oscar_rv_folded"
            )
        zero_fp = "0" * 64
        for mkey in ("model_fingerprint", "tokenizer_fingerprint", "adapter_fingerprint"):
            per_page_vals: list[str | None] = []
            for ld in loaded_pages:
                man = ld.manifest if isinstance(ld.manifest, Mapping) else None
                raw_v = man.get(mkey) if man is not None else None
                norm_v = (
                    raw_v.strip().lower()
                    if isinstance(raw_v, str)
                    and raw_v.strip()
                    and raw_v.strip().lower() != zero_fp
                    else None
                )
                per_page_vals.append(norm_v)
            non_null_vals = [v for v in per_page_vals if v is not None]
            if non_null_vals and any(v != non_null_vals[0] for v in per_page_vals):
                raise MongrelKVCompatibilityError(
                    f"All pages in a multi-page composition must share identical manifest.{mkey}"
                )
        sys_per_page = [ld.system_prompt_sha256 for ld in loaded_pages]
        non_null_sys = [s for s in sys_per_page if s is not None]
        if non_null_sys and any(s != non_null_sys[0] for s in sys_per_page):
            raise MongrelKVCompatibilityError(
                "All pages in a multi-page composition must share identical system_prompt_sha256"
            )
        scope_per_page: list[tuple[int, ...] | None] = []
        for ld in loaded_pages:
            man = ld.manifest if isinstance(ld.manifest, Mapping) else None
            raw_ps = man.get("principal_scope") if man is not None else None
            if (
                isinstance(raw_ps, (list, tuple))
                and len(raw_ps) > 0
                and all(isinstance(x, int) and not isinstance(x, bool) for x in raw_ps)
                and any(x != 0 for x in raw_ps)
            ):
                scope_per_page.append(tuple(int(x) for x in raw_ps))
            else:
                scope_per_page.append(None)
        non_null_scopes = [ps for ps in scope_per_page if ps is not None]
        if non_null_scopes and any(ps != non_null_scopes[0] for ps in scope_per_page):
            raise MongrelKVCompatibilityError(
                "All pages in a multi-page composition must share identical manifest.principal_scope"
            )

        for idx, ld in enumerate(loaded_pages):
            pg = ld.page
            if bool(getattr(pg, "is_mla", False)) != first_is_mla:
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition cannot mix MLA and non-MLA pages (page[0]={first_page.scope!r}, page[{idx}]={pg.scope!r})"
                )
            if pg.layer_ids != first_lids:
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition page[{idx}] layer_set {list(pg.layer_ids)} != page[0] {list(first_lids)}"
                )
            if int(pg.n_kv_heads) != first_n_kv:
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition page[{idx}] n_kv_heads={pg.n_kv_heads} != page[0] {first_n_kv}"
                )
            if tuple(int(lv.head_dim) for lv in pg.layers) != first_hds:
                raise MongrelKVCompatibilityError(
                    f"Multi-page composition page[{idx}] head_dims mismatch page[0]"
                )
            total_decoded += _mkkv_page_decoded_fp32_bytes(pg)

        eff_max_decoded = (
            resolve_max_decoded_bytes(max_decoded_bytes)
            if callable(resolve_max_decoded_bytes)
            else 4 * 1024 * 1024 * 1024
        )
        if total_decoded > eff_max_decoded:
            raise MongrelKVValidationError(
                f"MongrelKV multi-page composition decoded FP32 size {total_decoded} exceeds "
                f"{eff_max_decoded} bytes (set MONGRELKV_MAX_DECODED_BYTES to at least "
                f"{total_decoded} or pass max_decoded_bytes={total_decoded} to override)"
            )
    elif isinstance(first_page, MongrelKVPage):
        total_decoded = _mkkv_page_decoded_fp32_bytes(first_page)
        eff_max_decoded = (
            resolve_max_decoded_bytes(max_decoded_bytes)
            if callable(resolve_max_decoded_bytes)
            else 4 * 1024 * 1024 * 1024
        )
        if total_decoded > eff_max_decoded:
            raise MongrelKVValidationError(
                f"MongrelKV decoded FP32 size {total_decoded} exceeds {eff_max_decoded} bytes "
                f"(set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded} or pass "
                f"max_decoded_bytes={total_decoded} to override)"
            )
    return total_decoded


def prepare_mongrelkv_injection(
    options: MongrelKVRequestOptions,
    *,
    allowed_dir: str | Path | None,
    model: Any,
    model_key: Any,
    model_path: str | Path | None = None,
    effective_system_prompt: str | None = None,
    num_prompt_tokens: int | None = None,
    enable_thinking: bool = False,
    is_completions: bool = False,
    hmac_key: bytes | str | None = None,
    current_unix_ts: int | None = None,
    page_cache: MongrelKVPageCache | None = None,
    max_decoded_bytes: int | None = None,
) -> PreparedMongrelKVInjection:
    """Load, cryptographically verify, and model-validate a single or multi-page MongrelKV request."""
    if not HAS_MONGRELKV:
        raise InvalidRequestError(
            "MongrelKV support requires the 'mongrelkv' package to be installed",
            field="mongrel_kv",
        )
    if allowed_dir is None or not str(allowed_dir).strip():
        raise InvalidRequestError(
            "MongrelKV disk page loading is disabled; start oMLX with --enable-mongrel-kv-dir",
            field="mongrel_kv",
        )
    if enable_thinking:
        raise InvalidRequestError(
            "MongrelKV pages require enable_thinking=false",
            field="enable_thinking",
        )

    page_specs = options.resolved_page_specs()
    if not page_specs or len(page_specs) > MAX_PAGES_PER_REQUEST:
        raise InvalidRequestError(
            f"MongrelKV request must specify between 1 and {MAX_PAGES_PER_REQUEST} pages",
            field="mongrel_kv",
        )

    distinct_tenants = {s.tenant_id for s in page_specs if s.tenant_id is not None}
    if len(distinct_tenants) > 1:
        raise InvalidRequestError(
            "All pages in a multi-page mongrel_kv composition must share the same tenant_id",
            field="mongrel_kv",
        )
    eff_tenant_id = next(iter(distinct_tenants)) if distinct_tenants else options.tenant_id

    eff_cache = page_cache if page_cache is not None else get_default_mongrelkv_page_cache()
    eff_ts_now = int(time.time()) if current_unix_ts is None else None
    eff_max_decoded = (
        resolve_max_decoded_bytes(max_decoded_bytes)
        if callable(resolve_max_decoded_bytes)
        else (max_decoded_bytes if max_decoded_bytes is not None else 4 * 1024 * 1024 * 1024)
    )
    meta_per_page_cap: int | None = max_decoded_bytes
    if len(page_specs) > 1:
        # Allow metadata-only (zero-alloc) parsing of each page up to the bounded
        # decompression ratio of max_blob_bytes so _validate_composed_pages_compatibility
        # can compute and report the exact full-composition minimum byte hint.
        from mongrelkv import security as _mk_sec

        resolve_blob = getattr(_mk_sec, "resolve_max_blob_bytes", None)
        eff_max_blob = (
            int(resolve_blob(None)) if callable(resolve_blob) else 512 * 1024 * 1024
        )
        hard_cap = int(getattr(_mk_sec, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        meta_per_page_cap = min(max(int(eff_max_decoded), 16 * eff_max_blob), hard_cap)
    try:
        loaded_entries: list[tuple[MongrelKVPageSpec, _VerifiedPageSummary, Any, bytes | None, str]] = []
        inline_raw_bytes = 0
        eff_kv_dtype_str = str(_infer_model_dtype(model))
        running_offset: int | None = None
        for idx, spec in enumerate(page_specs):
            if idx == 0:
                est_pos_offset = 0 if spec.pos_offset is None else int(spec.pos_offset)
            else:
                est_pos_offset = (
                    running_offset if spec.pos_offset is None else int(spec.pos_offset)
                )
            summary, raw_blob, policy_digest = eff_cache.load_verified_summary(
                spec.page,
                allowed_dir=allowed_dir,
                tenant_id=eff_tenant_id or "",
                expected_crc32=spec.expected_crc32,
                expected_sha256=spec.expected_sha256,
                expected_system_prompt_sha256=spec.expected_system_prompt_sha256,
                expected_base_fingerprint=spec.expected_base_fingerprint,
                expected_tokenizer_fingerprint=spec.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=spec.expected_adapter_fingerprint,
                hmac_key=hmac_key,
                strict_bolt_geometry=bool(spec.strict_bolt_geometry),
                current_unix_ts=current_unix_ts,
                enforce_manifest_validity_ts=eff_ts_now,
                max_decoded_bytes=meta_per_page_cap,
                model_key=str(model_key),
                kv_dtype=eff_kv_dtype_str,
                pos_offset=est_pos_offset,
            )
            loaded = summary.to_loaded_page()
            pg_meta = loaded.page
            n_tok_meta = (
                int(pg_meta.n_tokens)
                if hasattr(pg_meta, "n_tokens")
                else int(pg_meta.envelope.n_pos)
            )
            if est_pos_offset is not None:
                running_offset = est_pos_offset + n_tok_meta
            if is_completions and (
                loaded.system_prompt_sha256 is not None
                or spec.expected_system_prompt_sha256 is not None
            ):
                raise InvalidRequestError(
                    "MongrelKV pages binding system_prompt_sha256 cannot be used on "
                    "/v1/completions; use /v1/chat/completions or /v1/messages",
                    field="mongrel_kv",
                )
            if (
                loaded.system_prompt_sha256 is not None
                or spec.expected_system_prompt_sha256 is not None
            ):
                verify_effective_system_prompt(loaded, effective_system_prompt)
            verify_local_model_base_fingerprint(
                loaded,
                model_path,
                expected_base_fingerprint=spec.expected_base_fingerprint,
            )
            if (
                raw_blob is not None
                and inline_raw_bytes + len(raw_blob) <= MAX_INLINE_PREPARED_RAW_BYTES
            ):
                inline_raw_bytes += len(raw_blob)
                kept_raw: bytes | None = raw_blob
            else:
                kept_raw = None
            loaded_entries.append((spec, summary, loaded, kept_raw, policy_digest))

        _validate_composed_pages_compatibility(
            [item[2] for item in loaded_entries],
            max_decoded_bytes=max_decoded_bytes,
        )

        resolved_pages: list[PreparedMongrelKVPage] = []
        prev_end: int | None = None
        for idx, (spec, summary, loaded, raw_blob, policy_digest) in enumerate(
            loaded_entries
        ):
            pg = loaded.page
            n_tok = int(pg.n_tokens) if hasattr(pg, "n_tokens") else int(pg.envelope.n_pos)
            if idx == 0:
                target_offset = 0 if spec.pos_offset is None else int(spec.pos_offset)
            else:
                assert prev_end is not None
                if spec.pos_offset is None:
                    target_offset = prev_end
                else:
                    target_offset = int(spec.pos_offset)
                    if target_offset < prev_end:
                        raise MongrelKVCompatibilityError(
                            f"Overlapping or non-monotonic pos_offset for pages[{idx}] "
                            f"({spec.page!r}): got {target_offset}, minimum allowed is {prev_end}"
                        )
                    if target_offset > prev_end:
                        raise MongrelKVCompatibilityError(
                            f"Non-contiguous gapped pos_offset for pages[{idx}] "
                            f"({spec.page!r}): got {target_offset}, expected exact contiguous "
                            f"offset {prev_end} (MLX KVCache cannot represent position gaps; "
                            "omit pos_offset to auto-chain sequentially)"
                        )
            validate_mongrelkv_model_compatibility(
                model,
                loaded,
                pos_offset=target_offset,
                num_prompt_tokens=(num_prompt_tokens if idx == 0 else None),
            )
            blob_loader = (
                (
                    lambda _p=spec.page, _s=summary, _d=allowed_dir, _c=eff_cache: _c.load_pinned_blob(
                        _p, _s, allowed_dir=_d
                    )
                )
                if raw_blob is None
                else None
            )
            resolved_pages.append(
                PreparedMongrelKVPage(
                    loaded=loaded,
                    pos_offset=target_offset,
                    page_ref=spec.page,
                    raw_blob=raw_blob,
                    raw_blob_loader=blob_loader,
                    policy_digest=policy_digest,
                )
            )
            prev_end = target_offset + n_tok

        first_page = resolved_pages[0]
        if len(resolved_pages) == 1:
            first_origin = _extract_captured_token_origin(first_page.loaded)
            salt_page_sha = (
                first_page.page_sha256
                if first_origin == 0
                else hashlib.sha256(
                    f"{first_page.page_sha256}@orig:{first_origin}".encode("utf-8")
                ).hexdigest()
            )
            eff_sys_sha = first_page.loaded.system_prompt_sha256
            eff_base_fp = first_page.loaded.base_fingerprint
        else:
            comp_desc = "|".join(
                f"{rp.page_sha256}@{rp.pos_offset}:{rp.n_tokens}:orig={_extract_captured_token_origin(rp.loaded)}"
                for rp in resolved_pages
            )
            salt_page_sha = hashlib.sha256(comp_desc.encode("utf-8")).hexdigest()
            eff_sys_sha = next(
                (
                    rp.loaded.system_prompt_sha256
                    for rp in resolved_pages
                    if rp.loaded.system_prompt_sha256 is not None
                ),
                None,
            )
            eff_base_fp = next(
                (
                    rp.loaded.base_fingerprint
                    for rp in resolved_pages
                    if rp.loaded.base_fingerprint is not None
                ),
                None,
            )

        _, cache_salt = compute_mongrelkv_cache_key(
            model_key=model_key,
            page_sha256=salt_page_sha,
            pos_offset=first_page.pos_offset,
            system_prompt_sha256=eff_sys_sha,
            base_fingerprint=eff_base_fp,
            tenant_id=eff_tenant_id,
        )
        pure_gqa = all(
            is_complete_pure_gqa_mongrelkv(model, rp.page) for rp in resolved_pages
        )
    except MongrelKVError as exc:
        raise InvalidRequestError(str(exc), field="mongrel_kv") from exc

    return PreparedMongrelKVInjection(
        loaded=first_page.loaded,
        pos_offset=first_page.pos_offset,
        cache_salt=cache_salt,
        page_ref=(
            first_page.page_ref
            if len(resolved_pages) == 1
            else ",".join(rp.page_ref for rp in resolved_pages)
        ),
        tenant_id=eff_tenant_id,
        is_pure_gqa=pure_gqa,
        raw_blob=first_page.raw_blob,
        raw_blob_loader=first_page.raw_blob_loader,
        policy_digest=first_page.policy_digest,
        model_key=model_key,
        page_cache=eff_cache,
        pages=tuple(resolved_pages),
        max_decoded_bytes=max_decoded_bytes,
    )


def _stage_one_mkkv_page_mlx(
    model: Any,
    prompt_cache: list[Any],
    page: Any,
    *,
    delta_pos: int,
    kv_dtype: mx.Dtype,
    manifest: Mapping[str, Any] | None = None,
    hydrated_entry: _HydratedMlxPage | None = None,
) -> tuple[list[tuple[int, mx.array, mx.array]], _HydratedMlxPage | None]:
    """Stage full-page MLX `(lid, k_or_ckv, v_or_kpe)` tensors with GPU dequant, FWHT, MLA, and RoPE."""
    if hydrated_entry is not None and hydrated_entry.mkkv_layers:
        out_layers: list[tuple[int, mx.array, mx.array]] = []
        for lid, k_full, v_full in hydrated_entry.mkkv_layers:
            entry = prompt_cache[lid]
            target_k_dtype = entry.keys.dtype if entry.keys is not None else kv_dtype
            target_v_dtype = entry.values.dtype if entry.values is not None else kv_dtype
            k_use = k_full.astype(target_k_dtype) if k_full.dtype != target_k_dtype else k_full
            v_use = v_full.astype(target_v_dtype) if v_full.dtype != target_v_dtype else v_full
            out_layers.append((lid, k_use, v_use))
        return out_layers, None

    is_mla = bool(getattr(page, "is_mla", False))
    model_layers = _get_model_layers(model) if is_mla else None
    if is_mla and page.n_kv_heads != 1:
        raise MongrelKVCompatibilityError(
            f"MKKV generic_mla requires n_kv_heads=1, got {page.n_kv_heads}"
        )

    full_layers: list[tuple[int, mx.array, mx.array]] = []
    staged_arrays: list[mx.array] = []
    ok_flags: list[mx.array] = []

    for layer in page.layers:
        lid = layer.layer_id
        entry = prompt_cache[lid]
        target_k_dtype = entry.keys.dtype if entry.keys is not None else kv_dtype
        target_v_dtype = entry.values.dtype if entry.values is not None else kv_dtype
        shape = (page.n_tokens, page.n_kv_heads, layer.head_dim)
        is_fwht = bool(getattr(layer.quant, "is_fwht", False))

        if is_mla:
            assert model_layers is not None
            kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(
                getattr(model_layers[lid], "self_attn", None)
            )
            _validate_mla_layer_split(
                lid,
                kv_lora_rank=kv_lora_rank,
                qk_rope_head_dim=qk_rope_head_dim,
                layer_head_dim=int(layer.head_dim),
                layer_quant=layer.quant,
                manifest=manifest,
            )
            has_raw_k = not is_fwht and getattr(layer, "k_data", None) is not None
            if delta_pos == 0 and has_raw_k:
                k_full_mx, k_ok = _stage_mkkv_tensor_wire_mx(
                    layer.k_data,
                    layer.k_scales_f16,
                    layer.quant,
                    shape,
                    target_k_dtype,
                )
                ok_flags.append(k_ok)
                c_kv_mx = k_full_mx[..., :kv_lora_rank]
                if qk_rope_head_dim > 0:
                    k_pe_mx = k_full_mx[..., kv_lora_rank:]
                    if k_pe_mx.dtype != target_v_dtype:
                        k_pe_mx = k_pe_mx.astype(target_v_dtype)
                else:
                    k_pe_mx = mx.zeros((1, 1, page.n_tokens, 0), dtype=target_v_dtype)
            else:
                k_src = (
                    layer.k
                    if layer.k is not None
                    else layer.dequantize(
                        page.n_tokens, page.n_kv_heads, scope=page.scope
                    )[0]
                )
                c_kv_np = np.ascontiguousarray(k_src[..., :kv_lora_rank])
                c_kv_mx = _stage_kv_thd_mx(c_kv_np, target_k_dtype)
                if qk_rope_head_dim > 0:
                    k_pe_np = np.ascontiguousarray(k_src[..., kv_lora_rank:])
                    if delta_pos != 0:
                        rope_dim, rope_base, rope_type, factor = (
                            _infer_layer_rope_params(model, lid, qk_rope_head_dim)
                        )
                        k_pe_np = rebase_partial_rope_keys(
                            k_pe_np,
                            delta_pos=delta_pos,
                            rope_dim=rope_dim,
                            rope_base=rope_base,
                            rope_type=rope_type,
                            factor=factor,
                        )
                    k_pe_mx = _stage_kv_thd_mx(k_pe_np, target_v_dtype)
                else:
                    k_pe_mx = mx.zeros((1, 1, page.n_tokens, 0), dtype=target_v_dtype)
            full_layers.append((lid, c_kv_mx, k_pe_mx))
            staged_arrays.append(c_kv_mx)
            if qk_rope_head_dim > 0:
                staged_arrays.append(k_pe_mx)
            continue

        has_raw = (
            not is_fwht
            and getattr(layer, "k_data", None) is not None
            and getattr(layer, "v_data", None) is not None
        )
        deq_pair: tuple[np.ndarray, np.ndarray | None] | None = None
        if delta_pos != 0:
            if not layer.is_global:
                raise MongrelKVCompatibilityError(
                    f"MKKV layer {lid} is marked non-global; non-zero RoPE delta "
                    f"({delta_pos}) is unsupported"
                )
            rope_dim, rope_base, rope_type, factor = _infer_layer_rope_params(
                model, lid, layer.head_dim
            )
            if layer.k is not None:
                k_src = layer.k
            else:
                deq_pair = layer.dequantize(
                    page.n_tokens, page.n_kv_heads, scope=page.scope
                )
                k_src = deq_pair[0]
            k_thd = rebase_partial_rope_keys(
                k_src,
                delta_pos=delta_pos,
                rope_dim=rope_dim,
                rope_base=rope_base,
                rope_type=rope_type,
                factor=factor,
            )
            k_full = _stage_kv_thd_mx(k_thd, target_k_dtype)
        elif has_raw:
            k_full, k_ok = _stage_mkkv_tensor_wire_mx(
                layer.k_data,
                layer.k_scales_f16,
                layer.quant,
                shape,
                target_k_dtype,
            )
            ok_flags.append(k_ok)
        else:
            if layer.k is not None:
                k_src = layer.k
            else:
                deq_pair = layer.dequantize(
                    page.n_tokens, page.n_kv_heads, scope=page.scope
                )
                k_src = deq_pair[0]
            k_full = _stage_kv_thd_mx(k_src, target_k_dtype)

        if has_raw:
            v_full, v_ok = _stage_mkkv_tensor_wire_mx(
                layer.v_data,
                layer.v_scales_f16,
                layer.quant,
                shape,
                target_v_dtype,
            )
            ok_flags.append(v_ok)
        else:
            if layer.v is not None:
                v_src = layer.v
            else:
                if deq_pair is None:
                    deq_pair = layer.dequantize(
                        page.n_tokens, page.n_kv_heads, scope=page.scope
                    )
                if deq_pair[1] is None:
                    raise MongrelKVValidationError(
                        f"MKKV layer {lid} is missing V tensor"
                    )
                v_src = deq_pair[1]
            v_full = _stage_kv_thd_mx(v_src, target_v_dtype)

        full_layers.append((lid, k_full, v_full))
        staged_arrays.extend((k_full, v_full))

    _eval_and_assert_all_finite_mx(staged_arrays, extra_ok=ok_flags, label="MKKV")
    new_hydrated = _HydratedMlxPage(
        format_tag=f"mkkv_v{page.version}",
        n_tokens=page.n_tokens,
        mkkv_layers=tuple(full_layers),
        nbytes=_estimate_hydrated_bytes(staged_arrays),
    )
    return full_layers, new_hydrated


def _hydrate_mkkv(
    model: Any,
    prompt_cache: list[Any],
    page: Any,
    *,
    pos_offset: int,
    captured_token_origin: int,
    kv_dtype: mx.Dtype,
    manifest: Mapping[str, Any] | None = None,
    hydrated_entry: _HydratedMlxPage | None = None,
) -> tuple[MongrelKVHydrationSummary, _HydratedMlxPage | None]:
    # Phase 1: validate existing cache state and check for pure-GQA partial/full overlap (I4).
    delta_pos = pos_offset - captured_token_origin
    is_pure_gqa = (
        not page.has_local_layers
        and not getattr(page, "is_mla", False)
        and all(
            _is_plain_kv_cache(prompt_cache[layer.layer_id])
            for layer in page.layers
        )
    )
    existing_offsets = {int(prompt_cache[layer.layer_id].offset) for layer in page.layers}
    if len(existing_offsets) != 1:
        raise MongrelKVCompatibilityError(
            f"Inconsistent pre-hydration KVCache offsets across layers: {sorted(existing_offsets)}"
        )
    existing_offset = next(iter(existing_offsets))
    source_token_start = 0
    partial_overlap = False
    if existing_offset == pos_offset:
        if pos_offset > 0:
            for layer in page.layers:
                entry = prompt_cache[layer.layer_id]
                if entry.keys is None or entry.values is None:
                    raise MongrelKVCompatibilityError(
                        f"Layer {layer.layer_id} requires prefilled system prefix at offset {pos_offset}"
                    )
        else:
            for layer in page.layers:
                entry = prompt_cache[layer.layer_id]
                if entry.keys is not None or entry.values is not None:
                    raise MongrelKVCompatibilityError(
                        f"Layer {layer.layer_id} must be empty before pos_offset=0 hydration"
                    )
    elif is_pure_gqa and existing_offset >= pos_offset + page.n_tokens:
        # Full overlap already covered in pure-GQA cache: 0-token no-op.
        return (
            MongrelKVHydrationSummary(
                format=f"mkkv_v{page.version}",
                n_tokens=0,
                pos_offset=pos_offset,
                populated_layers=tuple(layer.layer_id for layer in page.layers),
                untouched_swa_layers=(),
                extra_metadata={
                    "scope": page.scope,
                    "is_mixed_v2": page.is_mixed_v2,
                    "already_covered": True,
                    "partial_overlap": False,
                    "source_token_start": page.n_tokens,
                    "delta_pos": delta_pos,
                },
            ),
            None,
        )
    elif is_pure_gqa and pos_offset < existing_offset < pos_offset + page.n_tokens:
        for layer in page.layers:
            entry = prompt_cache[layer.layer_id]
            if entry.keys is None or entry.values is None:
                raise MongrelKVCompatibilityError(
                    f"Layer {layer.layer_id} has offset={existing_offset} with empty K/V buffers"
                )
        source_token_start = existing_offset - pos_offset
        partial_overlap = True
    else:
        raise MongrelKVCompatibilityError(
            f"Layer offset {existing_offset} incompatible with pos_offset={pos_offset} "
            f"(page n_tokens={page.n_tokens}, pure_gqa={is_pure_gqa})"
        )

    full_layers, new_hydrated_entry = _stage_one_mkkv_page_mlx(
        model,
        prompt_cache,
        page,
        delta_pos=delta_pos,
        kv_dtype=kv_dtype,
        manifest=manifest,
        hydrated_entry=hydrated_entry,
    )
    staged: list[tuple[int, mx.array, mx.array]] = []
    populated_set: set[int] = set()
    for lid, k_full, v_full in full_layers:
        k_use = k_full[:, :, source_token_start:, :] if source_token_start > 0 else k_full
        v_use = v_full[:, :, source_token_start:, :] if source_token_start > 0 else v_full
        staged.append((lid, k_use, v_use))
        populated_set.add(lid)

    untouched_swa: list[int] = []
    expired_swa: list[int] = []
    for idx, entry in enumerate(prompt_cache):
        if idx in populated_set:
            continue
        if _is_rotating_kv_cache(entry):
            if pos_offset == 0 and (
                entry.offset != 0 or entry.keys is not None or entry.values is not None
            ):
                raise MongrelKVCompatibilityError(
                    f"SWA RotatingKVCache layer {idx} must remain clean/empty on pos_offset=0"
                )
            max_size = getattr(entry, "max_size", None)
            if pos_offset > 0 and max_size is not None and page.n_tokens >= int(max_size):
                expired_swa.append(idx)
            untouched_swa.append(idx)

    # Phase 2: transactional commit into KVCache entries + defensive per-entry rollback (F2).
    saved_kv = [
        (
            prompt_cache[lid],
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_swa = [
        (
            prompt_cache[lid],
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid in expired_swa
    ]
    try:
        for lid, k_mx, v_mx in staged:
            prompt_cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa:
            prompt_cache[lid].keys = None
            prompt_cache[lid].values = None
            prompt_cache[lid].offset = 0
            if hasattr(prompt_cache[lid], "_idx"):
                prompt_cache[lid]._idx = 0
    except Exception:
        _rollback_kv_entries(saved_kv + saved_swa)
        raise

    injected_tokens = page.n_tokens - source_token_start
    return (
        MongrelKVHydrationSummary(
            format=f"mkkv_v{page.version}",
            n_tokens=injected_tokens,
            pos_offset=pos_offset,
            populated_layers=tuple(lid for lid, _, _ in staged),
            untouched_swa_layers=tuple(untouched_swa),
            extra_metadata={
                "scope": page.scope,
                "is_mixed_v2": page.is_mixed_v2,
                "partial_overlap": partial_overlap,
                "source_token_start": source_token_start,
                "delta_pos": delta_pos,
            },
        ),
        new_hydrated_entry,
    )


def _materialize_wire_page_entry(
    entry: PreparedMongrelKVPage, *, max_decoded_bytes: int | None = None
) -> Any:
    """Parse lightweight wire views for a single PreparedMongrelKVPage if metadata-only."""
    page = entry.page
    if isinstance(page, MongrelKVPage):
        if getattr(page, "has_decoded_tensors", True) or (
            page.layers and getattr(page.layers[0], "k_data", None) is not None
        ):
            return page
    elif isinstance(page, (Qwen4StatePage, CascadeStatePage)):
        if getattr(page, "tensors_decoded", True):
            return page
    raw_blob = entry.raw_blob
    if raw_blob is None and entry.raw_blob_loader is not None:
        raw_blob = entry.raw_blob_loader()
    if raw_blob is None:
        raise MongrelKVCompatibilityError(
            "Metadata-only MongrelKV page cannot be hydrated without raw wire bytes"
        )
    if isinstance(page, MongrelKVPage):
        return parse_mongrelkv_page(
            raw_blob,
            strict_bolt_geometry=False,
            decode_tensors=False,
            validate_numeric=False,
            max_decoded_bytes=max_decoded_bytes,
        )
    return parse_mongrelkv_page(
        raw_blob,
        decode_tensors=True,
        decode_recurrent_states=False,
        validate_numeric=False,
        max_decoded_bytes=max_decoded_bytes,
    )


def _hydrate_mkkv_multi(
    model: Any,
    prompt_cache: list[Any],
    prepared: PreparedMongrelKVInjection,
    *,
    kv_dtype: mx.Dtype,
    eff_cache: MongrelKVPageCache | None = None,
) -> tuple[MongrelKVHydrationSummary, int]:
    """Hydrate and concatenate multiple global MKKV pages along the sequence axis (fail closed)."""
    resolved_pages = prepared.resolved_pages
    _validate_composed_pages_compatibility(
        [rp.loaded for rp in resolved_pages],
        max_decoded_bytes=prepared.max_decoded_bytes,
    )

    first_page = resolved_pages[0].page
    first_pos_offset = int(resolved_pages[0].pos_offset)
    prev_end = first_pos_offset + int(first_page.n_tokens)
    for idx in range(1, len(resolved_pages)):
        rp = resolved_pages[idx]
        if int(rp.pos_offset) < prev_end:
            raise MongrelKVCompatibilityError(
                f"Overlapping or non-monotonic pos_offset for pages[{idx}]: "
                f"{rp.pos_offset} < {prev_end}"
            )
        if int(rp.pos_offset) > prev_end:
            raise MongrelKVCompatibilityError(
                f"Non-contiguous gapped pos_offset for pages[{idx}]: "
                f"got {rp.pos_offset}, expected exact contiguous offset {prev_end}"
            )
        prev_end = int(rp.pos_offset) + int(rp.page.n_tokens)

    total_page_tokens = sum(int(rp.page.n_tokens) for rp in resolved_pages)
    target_lids = tuple(layer.layer_id for layer in first_page.layers)
    is_pure_gqa = (
        not first_page.has_local_layers
        and not getattr(first_page, "is_mla", False)
        and all(_is_plain_kv_cache(prompt_cache[lid]) for lid in target_lids)
    )
    existing_offsets = {int(prompt_cache[lid].offset) for lid in target_lids}
    if len(existing_offsets) != 1:
        raise MongrelKVCompatibilityError(
            f"Inconsistent pre-hydration KVCache offsets across layers: {sorted(existing_offsets)}"
        )
    existing_offset = next(iter(existing_offsets))
    source_token_start = 0
    partial_overlap = False
    if existing_offset == first_pos_offset:
        if first_pos_offset > 0:
            for lid in target_lids:
                entry = prompt_cache[lid]
                if entry.keys is None or entry.values is None:
                    raise MongrelKVCompatibilityError(
                        f"Layer {lid} requires prefilled system prefix at offset {first_pos_offset}"
                    )
        else:
            for lid in target_lids:
                entry = prompt_cache[lid]
                if entry.keys is not None or entry.values is not None:
                    raise MongrelKVCompatibilityError(
                        f"Layer {lid} must be empty before pos_offset=0 hydration"
                    )
    elif is_pure_gqa and existing_offset >= first_pos_offset + total_page_tokens:
        return (
            MongrelKVHydrationSummary(
                format="mkkv_composed",
                n_tokens=0,
                pos_offset=first_pos_offset,
                populated_layers=target_lids,
                untouched_swa_layers=(),
                extra_metadata={
                    "scope": first_page.scope,
                    "page_count": len(resolved_pages),
                    "page_offsets": [int(rp.pos_offset) for rp in resolved_pages],
                    "page_tokens": [int(rp.page.n_tokens) for rp in resolved_pages],
                    "already_covered": True,
                    "partial_overlap": False,
                    "source_token_start": total_page_tokens,
                },
            ),
            existing_offset,
        )
    elif is_pure_gqa and first_pos_offset < existing_offset < first_pos_offset + total_page_tokens:
        for lid in target_lids:
            entry = prompt_cache[lid]
            if entry.keys is None or entry.values is None:
                raise MongrelKVCompatibilityError(
                    f"Layer {lid} has offset={existing_offset} with empty K/V buffers"
                )
        source_token_start = existing_offset - first_pos_offset
        partial_overlap = True
    else:
        raise MongrelKVCompatibilityError(
            f"Layer offset {existing_offset} incompatible with pos_offset={first_pos_offset} "
            f"(total composed tokens={total_page_tokens}, pure_gqa={is_pure_gqa})"
        )

    per_layer_k: dict[int, list[mx.array]] = {lid: [] for lid in target_lids}
    per_layer_v: dict[int, list[mx.array]] = {lid: [] for lid in target_lids}
    deltas: list[int] = []
    for rp in resolved_pages:
        origin = _extract_captured_token_origin(rp.loaded)
        delta_pos = int(rp.pos_offset) - origin
        deltas.append(delta_pos)
        hyd_key: Any = None
        hydrated_entry: _HydratedMlxPage | None = None
        if eff_cache is not None and rp.policy_digest:
            hyd_key = (
                prepared.tenant_id or "",
                rp.policy_digest,
                str(prepared.model_key),
                rp.page_sha256,
                str(kv_dtype),
                int(delta_pos),
            )
            hydrated_entry = eff_cache.get_hydrated(hyd_key)
        work_page = (
            rp.page
            if hydrated_entry is not None
            else _materialize_wire_page_entry(
                rp, max_decoded_bytes=prepared.max_decoded_bytes
            )
        )
        rp_manifest = (
            rp.loaded.manifest
            if isinstance(getattr(rp.loaded, "manifest", None), Mapping)
            else None
        )
        page_layers, new_entry = _stage_one_mkkv_page_mlx(
            model,
            prompt_cache,
            work_page,
            delta_pos=delta_pos,
            kv_dtype=kv_dtype,
            manifest=rp_manifest,
            hydrated_entry=hydrated_entry,
        )
        if eff_cache is not None and hyd_key is not None and new_entry is not None:
            eff_cache.put_hydrated(hyd_key, new_entry)
        for lid, k_mx, v_mx in page_layers:
            per_layer_k[lid].append(k_mx)
            per_layer_v[lid].append(v_mx)

    staged: list[tuple[int, mx.array, mx.array]] = []
    concat_arrays: list[mx.array] = []
    populated_set = set(target_lids)
    for lid in target_lids:
        k_cat = mx.concatenate(per_layer_k[lid], axis=2)
        v_cat = mx.concatenate(per_layer_v[lid], axis=2)
        per_layer_k[lid].clear()
        per_layer_v[lid].clear()
        if source_token_start > 0:
            k_cat = k_cat[:, :, source_token_start:, :]
            v_cat = v_cat[:, :, source_token_start:, :]
        staged.append((lid, k_cat, v_cat))
        concat_arrays.extend((k_cat, v_cat))
    if concat_arrays:
        mx.eval(*concat_arrays)

    untouched_swa: list[int] = []
    expired_swa: list[int] = []
    for idx, entry in enumerate(prompt_cache):
        if idx in populated_set:
            continue
        if _is_rotating_kv_cache(entry):
            if first_pos_offset == 0 and (
                entry.offset != 0 or entry.keys is not None or entry.values is not None
            ):
                raise MongrelKVCompatibilityError(
                    f"SWA RotatingKVCache layer {idx} must remain clean/empty on pos_offset=0"
                )
            max_size = getattr(entry, "max_size", None)
            if (
                first_pos_offset > 0
                and max_size is not None
                and total_page_tokens >= int(max_size)
            ):
                expired_swa.append(idx)
            untouched_swa.append(idx)

    saved_kv = [
        (
            prompt_cache[lid],
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid, _, _ in staged
    ]
    saved_swa = [
        (
            prompt_cache[lid],
            prompt_cache[lid].keys,
            prompt_cache[lid].values,
            prompt_cache[lid].offset,
            getattr(prompt_cache[lid], "_idx", None),
        )
        for lid in expired_swa
    ]
    try:
        for lid, k_mx, v_mx in staged:
            prompt_cache[lid].update_and_fetch(k_mx, v_mx)
        for lid in expired_swa:
            prompt_cache[lid].keys = None
            prompt_cache[lid].values = None
            prompt_cache[lid].offset = 0
            if hasattr(prompt_cache[lid], "_idx"):
                prompt_cache[lid]._idx = 0
    except Exception:
        _rollback_kv_entries(saved_kv + saved_swa)
        raise

    injected_tokens = total_page_tokens - source_token_start
    cached_tokens = max(existing_offset, first_pos_offset + total_page_tokens)
    return (
        MongrelKVHydrationSummary(
            format="mkkv_composed",
            n_tokens=injected_tokens,
            pos_offset=first_pos_offset,
            populated_layers=target_lids,
            untouched_swa_layers=tuple(untouched_swa),
            extra_metadata={
                "scope": first_page.scope,
                "page_count": len(resolved_pages),
                "page_offsets": [int(rp.pos_offset) for rp in resolved_pages],
                "page_tokens": [int(rp.page.n_tokens) for rp in resolved_pages],
                "page_deltas": deltas,
                "contiguous": True,
                "partial_overlap": partial_overlap,
                "source_token_start": source_token_start,
            },
        ),
        cached_tokens,
    )


def _hydrate_mhsp(
    model: Any,
    prompt_cache: list[Any],
    page: Any,
    *,
    kv_dtype: mx.Dtype,
    hydrated_entry: _HydratedMlxPage | None = None,
) -> tuple[MongrelKVHydrationSummary, _HydratedMlxPage | None]:
    hdr = page.header
    n_pos = page.envelope.n_pos
    ple_eos = _resolve_ple_eos_token_id(model)
    ple_cache_indices = [
        i
        for i, entry in enumerate(prompt_cache)
        if _is_arrays_cache(entry) and len(entry.cache) >= 4
    ]
    ple_hydrated = False
    mtp_present = False
    new_hydrated_entry: _HydratedMlxPage | None = None

    staged_qsa: list[
        tuple[int, mx.array, mx.array, tuple[mx.array, mx.array] | None]
    ] = []
    staged_gdn: list[
        tuple[int, mx.array, mx.array, mx.array | None, mx.array | None]
    ] = []

    if hydrated_entry is not None and (hydrated_entry.mhsp_qsa or hydrated_entry.mhsp_gdn):
        staged_qsa = list(hydrated_entry.mhsp_qsa)
        staged_gdn = list(hydrated_entry.mhsp_gdn)
        last_h_nextn_mx = hydrated_entry.mhsp_last_h_nextn
        mtp_present = hydrated_entry.mhsp_mtp_present
        ple_hydrated = any(p_conv is not None for _, _, _, p_conv, _ in staged_gdn)
    else:
        staged_finite: list[mx.array] = []
        ok_flags: list[mx.array] = []
        gdn_shape = (hdr.gdn_nv, hdr.gdn_dv, hdr.gdn_dk)

        for layer in page.layers:
            lid = layer.row.layer_id
            ltype = layer.row.layer_type
            if ltype == MHSP_LAYER_TYPE_MTP:
                mtp_present = True
                continue
            target = prompt_cache[lid]
            if ltype == MHSP_LAYER_TYPE_QSA:
                if layer.k_bytes is None or layer.v_bytes is None:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} missing K/V"
                    )
                kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
                k_mx, k_ok = _stage_hybrid_kv_wire_mx(
                    layer.k_bytes, hdr.kv_type, kv_shape, kv_dtype
                )
                v_mx, v_ok = _stage_hybrid_kv_wire_mx(
                    layer.v_bytes, hdr.kv_type, kv_shape, kv_dtype
                )
                staged_finite.extend((k_mx, v_mx))
                ok_flags.extend((k_ok, v_ok))

                idx_pair: tuple[mx.array, mx.array] | None = None
                if _is_cache_list(target):
                    if layer.indexer is None:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} missing indexer state"
                        )
                    if layer.row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} pool_stride={layer.row.pool_stride} "
                            f"exceeds ring capacity {MHSP_INDEXER_RING_ENTRIES}"
                        )
                    raw_k_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                    if n_pos > ring_start:
                        ring_idx = np.arange(ring_start, n_pos) & (
                            MHSP_INDEXER_RING_ENTRIES - 1
                        )
                        raw_k_buf[0, 0, ring_start:n_pos, :] = layer.indexer.ring[
                            ring_idx
                        ]
                    blk_v_buf = np.zeros((1, 1, n_pos, hdr.idx_hd), dtype=np.float32)
                    stride = layer.row.pool_stride
                    n_pool = layer.row.n_pool
                    if n_pool * stride > n_pos:
                        raise MongrelKVCompatibilityError(
                            f"MHSP QSA layer {lid} n_pool*pool_stride ({n_pool * stride}) > n_pos ({n_pos})"
                        )
                    if n_pool > 0:
                        blk_v_buf[0, 0, stride - 1 : n_pool * stride : stride, :] = (
                            layer.indexer.pooled_keys[:n_pool]
                        )
                    raw_k_mx = _stage_mx_array(raw_k_buf, kv_dtype)
                    blk_v_mx = _stage_mx_array(blk_v_buf, kv_dtype)
                    idx_pair = (raw_k_mx, blk_v_mx)
                    staged_finite.extend((raw_k_mx, blk_v_mx))
                staged_qsa.append((lid, k_mx, v_mx, idx_pair))

            elif ltype == MHSP_LAYER_TYPE_GDN:
                raw_state = (
                    getattr(layer.gdn, "raw_state_bytes", None)
                    if layer.gdn is not None
                    else None
                )
                if (
                    layer.gdn is None
                    or layer.gdn.conv_state is None
                    or (layer.gdn.state is None and raw_state is None)
                ):
                    raise MongrelKVCompatibilityError(
                        f"MHSP GDN layer {lid} missing conv_state or recurrent state"
                    )
                conv_mx = _stage_mx_array(layer.gdn.conv_state[None, ...], kv_dtype)
                if raw_state is not None:
                    state_mx, st_ok = _stage_recurrent_state_mx(
                        raw_state, page.recurrent_quant, gdn_shape
                    )
                    ok_flags.append(st_ok)
                else:
                    state_mx = mx.array(layer.gdn.state[None, ...], dtype=mx.float32)
                staged_finite.extend((conv_mx, state_mx))

                ple_conv_mx = None
                ple_tok_mx = None
                if lid == hdr.ple_index and len(target.cache) >= 4:
                    ple_len = (hdr.ple_conv_k - 1) * hdr.ple_ngram
                    ple_dim = hdr.hc * hdr.hidden
                    ple_conv_mx = _stage_mx_array(
                        page.ple_conv.reshape(1, ple_len, ple_dim), kv_dtype
                    )
                    staged_finite.append(ple_conv_mx)
                    hist_need = max(0, hdr.ple_ngram - 1)
                    if hist_need > 0:
                        tail = page.tok_hist[-hist_need:].tolist()
                        if len(tail) < hist_need:
                            tail = [ple_eos] * (hist_need - len(tail)) + tail
                        xored = [int(t) ^ int(ple_eos) for t in tail]
                        ple_tok_mx = mx.array([xored], dtype=mx.int32)
                    ple_hydrated = True
                staged_gdn.append((lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx))

        last_h_nextn_mx = mx.array(page.last_h_nextn, dtype=mx.float32)
        staged_finite.append(last_h_nextn_mx)
        _eval_and_assert_all_finite_mx(staged_finite, extra_ok=ok_flags, label="MHSP")
        all_cached = list(staged_finite) + [
            p_tok for _, _, _, _, p_tok in staged_gdn if p_tok is not None
        ]
        new_hydrated_entry = _HydratedMlxPage(
            format_tag=f"mhsp_v{page.envelope.version}",
            n_tokens=n_pos,
            mhsp_qsa=tuple(staged_qsa),
            mhsp_gdn=tuple(staged_gdn),
            mhsp_last_h_nextn=last_h_nextn_mx,
            mhsp_mtp_present=mtp_present,
            nbytes=_estimate_hydrated_bytes(all_cached),
        )

    if ple_cache_indices and not ple_hydrated:
        raise MongrelKVCompatibilityError(
            f"MHSP did not populate model PLE layer {hdr.ple_index}"
        )

    # Phase 2 transactional commit with defensive per-entry rollback (F2).
    saved_qsa = []
    for lid, _, _, idx_pair in staged_qsa:
        target = prompt_cache[lid]
        if _is_cache_list(target):
            if not target[0].empty() or (idx_pair is not None and not target[1].empty()):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} target cache must be empty before hydration"
                )
            saved_qsa.append(
                (target[0], target[0].keys, target[0].values, target[0].offset, getattr(target[0], "_idx", None))
            )
            if idx_pair is not None:
                saved_qsa.append(
                    (target[1], target[1].keys, target[1].values, target[1].offset, getattr(target[1], "_idx", None))
                )
        else:
            if not target.empty():
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} target KVCache must be empty before hydration"
                )
            saved_qsa.append(
                (target, target.keys, target.values, target.offset, getattr(target, "_idx", None))
            )
    saved_gdn = []
    for lid, _, _, _, _ in staged_gdn:
        target = prompt_cache[lid]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"MHSP GDN layer {lid} target ArraysCache must be empty before hydration"
            )
        saved_gdn.append((target, list(target.cache)))
    try:
        for lid, k_mx, v_mx, idx_pair in staged_qsa:
            target = prompt_cache[lid]
            if _is_cache_list(target):
                target[0].update_and_fetch(k_mx, v_mx)
                if idx_pair is not None:
                    target[1].update_and_fetch(idx_pair[0], idx_pair[1])
            else:
                target.update_and_fetch(k_mx, v_mx)
        for lid, conv_mx, state_mx, ple_conv_mx, ple_tok_mx in staged_gdn:
            target = prompt_cache[lid]
            target[0] = conv_mx
            target[1] = state_mx
            if ple_conv_mx is not None:
                target[2] = ple_conv_mx
            if ple_tok_mx is not None:
                target[3] = ple_tok_mx
    except Exception:
        _rollback_kv_entries(saved_qsa)
        _rollback_array_entries(saved_gdn)
        raise

    return (
        MongrelKVHydrationSummary(
            format=f"mhsp_v{page.envelope.version}",
            n_tokens=n_pos,
            pos_offset=0,
            populated_layers=tuple(lid for lid, _, _, _ in staged_qsa),
            recurrent_layers=tuple(lid for lid, _, _, _, _ in staged_gdn),
            mtp_kv_present=mtp_present,
            last_h_nextn=last_h_nextn_mx,
            extra_metadata={
                "recurrent_quant": page.recurrent_quant.label,
                "kv_type": "f16" if hdr.kv_type == Qwen4KvType.F16 else "q8_0",
                "ple_index": hdr.ple_index,
            },
        ),
        new_hydrated_entry,
    )


def _hydrate_chsp(
    prompt_cache: list[Any],
    page: Any,
    *,
    kv_dtype: mx.Dtype,
    hydrated_entry: _HydratedMlxPage | None = None,
) -> tuple[MongrelKVHydrationSummary, _HydratedMlxPage | None]:
    hdr = page.header
    n_pos = page.envelope.n_pos
    staged_mamba: list[tuple[int, mx.array, mx.array]] = []
    staged_attn: list[tuple[int, mx.array, mx.array]] = []
    new_hydrated_entry: _HydratedMlxPage | None = None

    if hydrated_entry is not None and (
        hydrated_entry.chsp_mamba or hydrated_entry.chsp_attn
    ):
        m_i = 0
        a_i = 0
        for c_idx, target in enumerate(prompt_cache):
            if _is_arrays_cache(target):
                conv_mx, ssm_mx = hydrated_entry.chsp_mamba[m_i]
                m_i += 1
                staged_mamba.append((c_idx, conv_mx, ssm_mx))
            elif _is_plain_kv_cache(target):
                k_mx, v_mx = hydrated_entry.chsp_attn[a_i]
                a_i += 1
                staged_attn.append((c_idx, k_mx, v_mx))
        last_hidden_mx = hydrated_entry.chsp_last_hidden
    else:
        mamba_idx = 0
        attn_idx = 0
        staged_finite: list[mx.array] = []
        ok_flags: list[mx.array] = []
        kv_shape = (n_pos, hdr.n_kv_heads, hdr.head_dim)
        ssm_shape = (hdr.ssm_n_heads, hdr.ssm_head_dim, hdr.ssm_state_size)

        for c_idx, target in enumerate(prompt_cache):
            if _is_arrays_cache(target):
                mlayer = page.mamba_layers[mamba_idx]
                mamba_idx += 1
                conv_mx = _stage_mx_array(mlayer.conv_state[None, ...], kv_dtype)
                raw_state = getattr(mlayer, "raw_state_bytes", None)
                if raw_state is not None:
                    ssm_mx, st_ok = _stage_recurrent_state_mx(
                        raw_state, page.recurrent_quant, ssm_shape
                    )
                    ok_flags.append(st_ok)
                else:
                    ssm_mx = mx.array(mlayer.ssm_state[None, ...], dtype=mx.float32)
                staged_mamba.append((c_idx, conv_mx, ssm_mx))
                staged_finite.extend((conv_mx, ssm_mx))
            elif _is_plain_kv_cache(target):
                alayer = page.attn_layers[attn_idx]
                attn_idx += 1
                k_mx, k_ok = _stage_hybrid_kv_wire_mx(
                    alayer.k_bytes, hdr.kv_type, kv_shape, kv_dtype
                )
                v_mx, v_ok = _stage_hybrid_kv_wire_mx(
                    alayer.v_bytes, hdr.kv_type, kv_shape, kv_dtype
                )
                staged_attn.append((c_idx, k_mx, v_mx))
                staged_finite.extend((k_mx, v_mx))
                ok_flags.extend((k_ok, v_ok))

        last_hidden_mx = mx.array(page.last_hidden, dtype=mx.float32)
        staged_finite.append(last_hidden_mx)
        _eval_and_assert_all_finite_mx(staged_finite, extra_ok=ok_flags, label="CHSP")
        new_hydrated_entry = _HydratedMlxPage(
            format_tag=f"chsp_v{page.envelope.version}",
            n_tokens=n_pos,
            chsp_mamba=tuple((c, s) for _, c, s in staged_mamba),
            chsp_attn=tuple((k, v) for _, k, v in staged_attn),
            chsp_last_hidden=last_hidden_mx,
            nbytes=_estimate_hydrated_bytes(staged_finite),
        )

    # Phase 2 transactional commit with defensive per-entry rollback (F2).
    saved_mamba = []
    for c_idx, _, _ in staged_mamba:
        target = prompt_cache[c_idx]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"CHSP cache[{c_idx}] ArraysCache must be empty before hydration"
            )
        saved_mamba.append((target, list(target.cache)))
    saved_attn = []
    for c_idx, _, _ in staged_attn:
        target = prompt_cache[c_idx]
        if not target.empty():
            raise MongrelKVCompatibilityError(
                f"CHSP cache[{c_idx}] KVCache must be empty before hydration"
            )
        saved_attn.append(
            (target, target.keys, target.values, target.offset, getattr(target, "_idx", None))
        )
    try:
        for c_idx, conv_mx, ssm_mx in staged_mamba:
            prompt_cache[c_idx][0] = conv_mx
            prompt_cache[c_idx][1] = ssm_mx
        for c_idx, k_mx, v_mx in staged_attn:
            prompt_cache[c_idx].update_and_fetch(k_mx, v_mx)
    except Exception:
        _rollback_array_entries(saved_mamba)
        _rollback_kv_entries(saved_attn)
        raise

    return (
        MongrelKVHydrationSummary(
            format=f"chsp_v{page.envelope.version}",
            n_tokens=n_pos,
            pos_offset=0,
            populated_layers=tuple(c_idx for c_idx, _, _ in staged_attn),
            recurrent_layers=tuple(c_idx for c_idx, _, _ in staged_mamba),
            last_hidden=last_hidden_mx,
            extra_metadata={
                "recurrent_quant": page.recurrent_quant.label,
                "kv_type": "f16" if hdr.kv_type == CascadeKvType.F16 else "q8_0",
                "position_contract": hdr.position_contract.decode(
                    "utf-8", errors="replace"
                ),
            },
        ),
        new_hydrated_entry,
    )


def _eval_cache_arrays(prompt_cache: list[Any]) -> None:
    arrays: list[mx.array] = []
    for entry in prompt_cache:
        if _is_cache_list(entry):
            _eval_cache_arrays(list(entry.caches))
            continue
        state = getattr(entry, "state", None)
        if isinstance(state, (list, tuple)):
            for item in state:
                if isinstance(item, mx.array):
                    arrays.append(item)
    if arrays:
        mx.eval(*arrays)


def _materialize_wire_page(prepared: PreparedMongrelKVInjection) -> Any:
    """Parse lightweight wire views (zero CPU tensor/recurrent dequant) if page is metadata-only."""
    page = prepared.page
    if isinstance(page, MongrelKVPage):
        if getattr(page, "has_decoded_tensors", True) or (
            page.layers and getattr(page.layers[0], "k_data", None) is not None
        ):
            return page
    elif isinstance(page, (Qwen4StatePage, CascadeStatePage)):
        if getattr(page, "tensors_decoded", True):
            return page
    raw_blob = prepared.raw_blob
    if raw_blob is None and prepared.raw_blob_loader is not None:
        raw_blob = prepared.raw_blob_loader()
    if raw_blob is None:
        raise MongrelKVCompatibilityError(
            "Metadata-only MongrelKV page cannot be hydrated without raw wire bytes"
        )
    if isinstance(page, MongrelKVPage):
        return parse_mongrelkv_page(
            raw_blob,
            strict_bolt_geometry=False,
            decode_tensors=False,
            validate_numeric=False,
            max_decoded_bytes=prepared.max_decoded_bytes,
        )
    return parse_mongrelkv_page(
        raw_blob,
        decode_tensors=True,
        decode_recurrent_states=False,
        validate_numeric=False,
        max_decoded_bytes=prepared.max_decoded_bytes,
    )


def hydrate_omlx_prompt_cache(
    model: Any,
    prompt_token_ids: Sequence[int],
    prepared: PreparedMongrelKVInjection,
    *,
    prompt_cache: list[Any] | None = None,
    page_cache: MongrelKVPageCache | None = None,
) -> tuple[list[Any], list[int], int, MongrelKVHydrationSummary]:
    """Hydrate a verified MongrelKV injection into an MLX prompt cache list.

    Supports reusing an existing pure-GQA ``prompt_cache`` for partial-overlap
    slice-injection (I4) and bounded hydrated MLX cache reuse (I6/I7).
    Returns ``(prompt_cache, remaining_tokens, cached_tokens, summary)``.
    Must be called on the scheduler's MLX stream so hydrated buffers do not
    introduce cross-stream fences.
    """
    tokens = list(prompt_token_ids)
    page = prepared.page
    pos_offset = prepared.pos_offset
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKVCompatibilityError(
            f"pos_offset must be a non-negative integer, got {pos_offset!r}"
        )
    if not tokens:
        raise MongrelKVCompatibilityError("Prompt must contain at least one token")
    if pos_offset >= len(tokens):
        raise MongrelKVCompatibilityError(
            f"pos_offset ({pos_offset}) must be strictly less than prompt length ({len(tokens)})"
        )
    if _is_looped_model(model):
        raise MongrelKVCompatibilityError(
            "MongrelKV page hydration is unsupported for looped/recurrent-depth models"
        )
    captured_origin = _extract_captured_token_origin(prepared.loaded)
    if isinstance(page, MongrelKVPage):
        if pos_offset > 0 and page.has_local_layers:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for MKKV scopes containing local SWA layers"
            )
    elif isinstance(page, (Qwen4StatePage, CascadeStatePage)):
        if pos_offset != 0:
            raise MongrelKVCompatibilityError(
                "Non-zero pos_offset is unsupported for hybrid recurrent-state pages"
            )
        if captured_origin != 0:
            raise MongrelKVCompatibilityError(
                "Hybrid MHSP/CHSP manifests require captured_token_origin to be unset or 0"
            )
    else:
        raise MongrelKVCompatibilityError(
            f"Unsupported MongrelKV page type: {type(page).__name__}"
        )

    if prompt_cache is None:
        prompt_cache = make_prompt_cache(model)
    kv_dtype = _infer_model_dtype(model)

    # Determine current uniform offset if caller supplied an existing pure-GQA cache.
    existing_prefix_offset = 0
    if isinstance(page, MongrelKVPage) and page.layers:
        existing_prefix_offset = int(prompt_cache[page.layers[0].layer_id].offset)

    if pos_offset > 0:
        if existing_prefix_offset < pos_offset:
            prefix = mx.array([tokens[existing_prefix_offset:pos_offset]], dtype=mx.int32)
            _ = model(prefix, cache=prompt_cache)
            _eval_cache_arrays(prompt_cache)
        remaining_tokens = tokens[pos_offset:]
    else:
        remaining_tokens = tokens

    eff_cache = page_cache if page_cache is not None else prepared.page_cache

    if prepared.is_multi_page:
        summary, cached_tokens = _hydrate_mkkv_multi(
            model,
            prompt_cache,
            prepared,
            kv_dtype=kv_dtype,
            eff_cache=eff_cache,
        )
        return prompt_cache, remaining_tokens, cached_tokens, summary

    delta_pos = (pos_offset - captured_origin) if isinstance(page, MongrelKVPage) else 0
    hyd_key: Any = None
    hydrated_entry: _HydratedMlxPage | None = None
    if eff_cache is not None and prepared.policy_digest:
        hyd_key = (
            prepared.tenant_id or "",
            prepared.policy_digest,
            str(prepared.model_key),
            prepared.page_sha256,
            str(kv_dtype),
            int(delta_pos),
        )
        hydrated_entry = eff_cache.get_hydrated(hyd_key)

    work_page = page if hydrated_entry is not None else _materialize_wire_page(prepared)

    if isinstance(work_page, MongrelKVPage):
        single_manifest = (
            prepared.loaded.manifest
            if isinstance(getattr(prepared.loaded, "manifest", None), Mapping)
            else None
        )
        summary, new_entry = _hydrate_mkkv(
            model,
            prompt_cache,
            work_page,
            pos_offset=pos_offset,
            captured_token_origin=captured_origin,
            kv_dtype=kv_dtype,
            manifest=single_manifest,
            hydrated_entry=hydrated_entry,
        )
        cached_tokens = max(existing_prefix_offset, pos_offset + work_page.n_tokens)
    elif isinstance(work_page, Qwen4StatePage):
        summary, new_entry = _hydrate_mhsp(
            model,
            prompt_cache,
            work_page,
            kv_dtype=kv_dtype,
            hydrated_entry=hydrated_entry,
        )
        cached_tokens = work_page.envelope.n_pos
    elif isinstance(work_page, CascadeStatePage):
        summary, new_entry = _hydrate_chsp(
            prompt_cache,
            work_page,
            kv_dtype=kv_dtype,
            hydrated_entry=hydrated_entry,
        )
        cached_tokens = work_page.envelope.n_pos
    else:
        raise MongrelKVCompatibilityError(
            f"Unsupported MongrelKV page type: {type(work_page).__name__}"
        )

    if eff_cache is not None and hyd_key is not None and new_entry is not None:
        eff_cache.put_hydrated(hyd_key, new_entry)

    # F7: No trailing redundant _eval_cache_arrays(prompt_cache) — each _hydrate_* path
    # already evaluated and checked finiteness in a single batched sync.
    return prompt_cache, remaining_tokens, cached_tokens, summary


def _stage_kv_entry_f32(entry: Any, layer_id: int) -> tuple[mx.array, mx.array]:
    """Slice and cast a live KVCache/RotatingKVCache to lazy FP32 MLX arrays without syncing."""
    if not _is_any_kv_cache(entry):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} expected KVCache for extraction, got {type(entry).__name__}"
        )
    if entry.keys is None or entry.values is None or entry.offset <= 0:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} KVCache is empty (offset={entry.offset})"
        )
    n_tok = int(entry.offset)
    if _is_rotating_kv_cache(entry) and n_tok > int(entry.max_size):
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} RotatingKVCache has wrapped (offset={n_tok} > max_size={entry.max_size})"
        )
    k_slice = entry.keys[:, :, :n_tok, :].astype(mx.float32)
    v_slice = entry.values[:, :, :n_tok, :].astype(mx.float32)
    return k_slice, v_slice


def _finalize_kv_entry_thd_f32(
    k_slice: mx.array, v_slice: mx.array, layer_id: int
) -> tuple[np.ndarray, np.ndarray]:
    """Convert already-evaluated FP32 `[1, H, T, D]` MLX arrays to validated `[T, H, D]` NumPy."""
    k_np = np.asarray(k_slice, dtype=np.float32)
    v_np = np.asarray(v_slice, dtype=np.float32)
    if k_np.ndim != 4 or k_np.shape[0] != 1 or k_np.shape != v_np.shape:
        raise MongrelKVCompatibilityError(
            f"Layer {layer_id} K/V cache shape {k_np.shape} invalid for batch-1 extraction"
        )
    k_thd = np.ascontiguousarray(np.transpose(k_np[0], (1, 0, 2)), dtype=np.float32)
    v_thd = np.ascontiguousarray(np.transpose(v_np[0], (1, 0, 2)), dtype=np.float32)
    _check_finite_numpy(k_thd)
    _check_finite_numpy(v_thd)
    return k_thd, v_thd


def _extract_kv_entry_thd_f32(entry: Any, layer_id: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract `(k_thd, v_thd)` FP32 NumPy arrays of shape `[T, H, D]` from a live KVCache/RotatingKVCache."""
    k_slice, v_slice = _stage_kv_entry_f32(entry, layer_id)
    mx.eval(k_slice, v_slice)
    return _finalize_kv_entry_thd_f32(k_slice, v_slice, layer_id)


def extract_omlx_mkkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    version: int = 2,
    scope: str | None = None,
    quant: Any = None,
    last_layer_q8: bool = True,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Extract a populated MLX prompt cache into canonical `.mkkv` v1/v2 wire bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_mkkv:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MKKV extraction"
        )
    eff_scope = scope or caps.supported_mkkv_scopes[0]
    is_mla = eff_scope == GENERIC_MLA_SCOPE
    if is_mla:
        target_lids = caps.mla_layers
        if not (1 <= len(target_lids) <= MAX_GENERIC_GLOBAL_LAYERS):
            raise MongrelKVCompatibilityError(
                f"Model MLA layer count {len(target_lids)} invalid for generic_mla"
            )
    elif eff_scope == GENERIC_GLOBAL_SCOPE:
        if caps.mla_layers:
            raise MongrelKVCompatibilityError(
                "MLA models must extract with scope='generic_mla', not 'generic_global'"
            )
        target_lids = caps.global_layers
        if not (1 <= len(target_lids) <= MAX_GENERIC_GLOBAL_LAYERS):
            raise MongrelKVCompatibilityError(
                f"Model global layer count {len(target_lids)} invalid for generic_global"
            )
    elif eff_scope in SCOPE_LAYERS:
        if caps.mla_layers:
            raise MongrelKVCompatibilityError(
                f"MLA models must extract with scope='generic_mla', not {eff_scope!r}"
            )
        target_lids = SCOPE_LAYERS[eff_scope]
    else:
        raise MongrelKVCompatibilityError(f"Unknown MKKV scope {eff_scope!r}")
    eff_quant = KvQuantKind.INT4_G32 if quant is None else (
        quant if isinstance(quant, KvQuantKind) else KvQuantKind.from_str(str(quant))
    )

    if is_mla:
        model_layers = _get_model_layers(model)
        staged_mla: list[tuple[int, mx.array, mx.array | None, int, int]] = []
        eval_list: list[mx.array] = []
        for lid in target_lids:
            if lid >= len(prompt_cache):
                raise MongrelKVCompatibilityError(
                    f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
                )
            entry = prompt_cache[lid]
            if not _is_plain_kv_cache(entry):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} expected KVCache for extraction, got {type(entry).__name__}"
                )
            if entry.keys is None or entry.offset <= 0:
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} KVCache is empty (offset={entry.offset})"
                )
            kv_lora_rank, qk_rope_head_dim = _get_mla_layer_dims(
                getattr(model_layers[lid], "self_attn", None)
            )
            if eff_quant == KvQuantKind.MLA_INT4_G32_FWHT_B512 and (
                kv_lora_rank != _MLA_B512_ROT_DIM
                or qk_rope_head_dim != (_MLA_B512_HEAD_DIM - _MLA_B512_ROT_DIM)
            ):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} quant mla_int4_g32_fwht_b512 requires exact "
                    f"(kv_lora_rank=512, qk_rope_head_dim=64), got ({kv_lora_rank}, {qk_rope_head_dim})"
                )
            n_tok = int(entry.offset)
            c_kv_sl = entry.keys[:, :, :n_tok, :].astype(mx.float32)
            eval_list.append(c_kv_sl)
            k_pe_sl: mx.array | None = None
            if qk_rope_head_dim > 0:
                if entry.values is None:
                    raise MongrelKVCompatibilityError(
                        f"MLA layer {lid} KVCache values (k_pe) is empty"
                    )
                k_pe_sl = entry.values[:, :, :n_tok, :].astype(mx.float32)
                eval_list.append(k_pe_sl)
            staged_mla.append((lid, c_kv_sl, k_pe_sl, kv_lora_rank, qk_rope_head_dim))
        if eval_list:
            mx.eval(*eval_list)

        layers_kv: dict[int, tuple[np.ndarray, np.ndarray | None]] = {}
        n_tokens: int | None = None
        for lid, c_kv_sl, k_pe_sl, kv_lora_rank, qk_rope_head_dim in staged_mla:
            c_np = np.asarray(c_kv_sl, dtype=np.float32)
            if (
                c_np.ndim != 4
                or c_np.shape[0] != 1
                or c_np.shape[1] != 1
                or c_np.shape[3] != kv_lora_rank
            ):
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} c_kv shape {c_np.shape} != (1, 1, T, {kv_lora_rank})"
                )
            c_thd = np.ascontiguousarray(np.transpose(c_np[0], (1, 0, 2)), dtype=np.float32)
            _check_finite_numpy(c_thd)
            if qk_rope_head_dim > 0:
                assert k_pe_sl is not None
                p_np = np.asarray(k_pe_sl, dtype=np.float32)
                if (
                    p_np.ndim != 4
                    or p_np.shape[0] != 1
                    or p_np.shape[1] != 1
                    or p_np.shape[2] != c_np.shape[2]
                    or p_np.shape[3] != qk_rope_head_dim
                ):
                    raise MongrelKVCompatibilityError(
                        f"MLA layer {lid} k_pe shape {p_np.shape} != (1, 1, {c_np.shape[2]}, {qk_rope_head_dim})"
                    )
                p_thd = np.ascontiguousarray(
                    np.transpose(p_np[0], (1, 0, 2)), dtype=np.float32
                )
                _check_finite_numpy(p_thd)
                mla_thd = np.ascontiguousarray(
                    np.concatenate([c_thd, p_thd], axis=-1), dtype=np.float32
                )
            else:
                mla_thd = c_thd
            t_cur = int(mla_thd.shape[0])
            if n_tokens is None:
                n_tokens = t_cur
            elif t_cur != n_tokens:
                raise MongrelKVCompatibilityError(
                    f"MLA layer {lid} n_tokens={t_cur} disagrees with {n_tokens}"
                )
            layers_kv[lid] = (mla_thd, None)
        n_kv_heads = 1
    else:
        staged_pairs: list[tuple[int, mx.array, mx.array]] = []
        eval_list = []
        for lid in target_lids:
            if lid >= len(prompt_cache):
                raise MongrelKVCompatibilityError(
                    f"Scope {eff_scope!r} layer {lid} out of range for cache length {len(prompt_cache)}"
                )
            k_s, v_s = _stage_kv_entry_f32(prompt_cache[lid], lid)
            staged_pairs.append((lid, k_s, v_s))
            eval_list.extend((k_s, v_s))
        if eval_list:
            mx.eval(*eval_list)

        layers_kv = {}
        n_tokens = None
        n_kv_heads = None
        for lid, k_s, v_s in staged_pairs:
            k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, lid)
            t_cur, h_cur, _ = k_thd.shape
            if n_tokens is None:
                n_tokens, n_kv_heads = int(t_cur), int(h_cur)
            elif t_cur != n_tokens or h_cur != n_kv_heads:
                raise MongrelKVCompatibilityError(
                    f"Layer {lid} shape {(t_cur, h_cur)} disagrees with {(n_tokens, n_kv_heads)}"
                )
            layers_kv[lid] = (k_thd, v_thd)

    assert n_tokens is not None and n_kv_heads is not None
    if version == 1:
        return encode_mkkv_v1(
            scope=eff_scope,
            quant=eff_quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    if version == 2:
        layer_quants = {lid: eff_quant for lid in target_lids}
        if last_layer_q8 and target_lids:
            layer_quants[target_lids[-1]] = KvQuantKind.INT8_G32
        return encode_mkkv_v2(
            scope=eff_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    raise MongrelKVValidationError(f"Unsupported MKKV version {version}")


def extract_omlx_mhsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    tok_hist: Sequence[int],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes | None = None,
    tmax: int | None = None,
    last_h_nextn: np.ndarray | None = None,
) -> bytes:
    """Extract a populated Qwen4 MLX cache into canonical `MHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_mhsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support MHSP extraction"
        )
    model_layers = _get_model_layers(model)
    n_layers = len(model_layers)
    if len(prompt_cache) != n_layers:
        raise MongrelKVCompatibilityError(
            f"Cache length {len(prompt_cache)} != model layers {n_layers}"
        )
    tok_arr = np.asarray(list(tok_hist), dtype=np.int32)
    if tok_arr.ndim != 1 or tok_arr.size == 0:
        raise MongrelKVCompatibilityError("MHSP extraction requires non-empty 1D tok_hist")
    n_pos = int(tok_arr.size)
    computed_prefix_sha = hashlib.sha256(tok_arr.astype("<i4").tobytes()).digest()
    if prefix_token_sha256 is None:
        eff_prefix_sha = computed_prefix_sha
    else:
        if bytes(prefix_token_sha256) != computed_prefix_sha:
            raise MongrelKVValidationError(
                "Explicit prefix_token_sha256 does not match SHA-256(le32(tok_hist))"
            )
        eff_prefix_sha = bytes(prefix_token_sha256)

    def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    raw_args = getattr(model, "args", None)
    text_args = _cfg_get(raw_args, "text") or _cfg_get(raw_args, "text_config") or raw_args
    emb = (
        getattr(model, "embed_tokens", None)
        or getattr(getattr(model, "model", None), "embed_tokens", None)
    )
    emb_shape = getattr(getattr(emb, "weight", None), "shape", None)
    hidden = int(
        _cfg_get(text_args, "hidden_size")
        or (emb_shape[1] if emb_shape is not None and len(emb_shape) >= 2 else 0)
    )
    vocab = int(
        _cfg_get(text_args, "vocab_size")
        or (emb_shape[0] if emb_shape is not None and len(emb_shape) >= 2 else 0)
    )
    if hidden <= 0 or vocab <= 0:
        raise MongrelKVCompatibilityError("Cannot resolve Qwen4 hidden_size / vocab_size")
    if int(np.min(tok_arr)) < 0 or int(np.max(tok_arr)) >= vocab:
        raise MongrelKVCompatibilityError("tok_hist contains out-of-range token IDs")
    ple_index = caps.ple_layer_index
    if ple_index is None:
        for c_i, c_entry in enumerate(prompt_cache):
            if _is_arrays_cache(c_entry) and len(c_entry.cache) >= 4:
                ple_index = c_i
                break
    if ple_index is None:
        ple_index = 0
    ple_conv_k = int(_cfg_get(text_args, "ple_conv_kernel_size", 3))
    ple_ngram = int(_cfg_get(text_args, "ngram_size", 3))
    hc = int(_cfg_get(text_args, "hc_count", 0))
    if hc <= 0:
        ple_entry = prompt_cache[ple_index]
        if _is_arrays_cache(ple_entry) and len(ple_entry.cache) >= 4 and ple_entry[2] is not None:
            hc = max(1, int(ple_entry[2].shape[-1]) // hidden)
        else:
            hc = 1

    first_qsa = model_layers[caps.global_layers[0]].self_attn
    n_kv_heads = int(first_qsa.n_kv_heads)
    head_dim = int(first_qsa.head_dim)
    idx_mod = getattr(first_qsa, "indexer", None)
    if idx_mod is not None:
        idx_hd = int(idx_mod.head_dim)
        idx_kpool = int(idx_mod.compress_ratio)
    else:
        first_qsa_cache = prompt_cache[caps.global_layers[0]]
        if _is_cache_list(first_qsa_cache) and len(first_qsa_cache.caches) >= 2 and first_qsa_cache[1].keys is not None:
            idx_hd = int(first_qsa_cache[1].keys.shape[-1])
            idx_kpool = int(_cfg_get(text_args, "indexer_compress_ratio", 4))
        else:
            idx_hd = 0
            idx_kpool = 1

    first_gdn = model_layers[caps.gdn_layers[0]].linear_attn
    gdn_nk = int(first_gdn.n_k)
    gdn_nv = int(first_gdn.n_v)
    gdn_dk = int(first_gdn.dk)
    gdn_dv = int(first_gdn.dv)
    gdn_dconv = int(first_gdn.conv_kernel_size)

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = Qwen4KvType.F16 if kv_type is None else kv_type
    ple_eos = _resolve_ple_eos_token_id(model)

    # Phase 1: stage all layer slices/casts lazily and run a single batched mx.eval (I2).
    pending_qsa: dict[int, tuple[mx.array, mx.array, mx.array | None, mx.array | None]] = {}
    pending_gdn: dict[int, tuple[mx.array, mx.array, mx.array | None, mx.array | None]] = {}
    eval_list: list[mx.array] = []
    for lid in range(n_layers):
        entry = prompt_cache[lid]
        if lid in caps.global_layers:
            if _is_cache_list(entry):
                kv_c, idx_c = entry[0], entry[1]
            else:
                kv_c, idx_c = entry, None
            k_s, v_s = _stage_kv_entry_f32(kv_c, lid)
            eval_list.extend((k_s, v_s))
            raw_k_mx = None
            blk_v_mx = None
            if idx_c is not None and idx_hd > 0:
                if idx_c.keys is None or idx_c.values is None or int(idx_c.offset) != n_pos:
                    raise MongrelKVCompatibilityError(
                        f"MHSP QSA layer {lid} indexer cache offset {getattr(idx_c, 'offset', None)} != n_pos ({n_pos})"
                    )
                raw_k_mx = idx_c.keys[0, 0, :n_pos, :].astype(mx.float32)
                blk_v_mx = idx_c.values[0, 0, :n_pos, :].astype(mx.float32)
                eval_list.extend((raw_k_mx, blk_v_mx))
            pending_qsa[lid] = (k_s, v_s, raw_k_mx, blk_v_mx)
        else:
            if not _is_arrays_cache(entry) or len(entry.cache) < 2:
                raise MongrelKVCompatibilityError(
                    f"MHSP GDN layer {lid} requires populated ArraysCache(size>=2)"
                )
            if entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"MHSP GDN layer {lid} cache is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            state_mx = entry[1][0].astype(mx.float32)
            eval_list.extend((conv_mx, state_mx))
            ple_mx = None
            ple_tok_mx = None
            if lid == ple_index and len(entry.cache) >= 4:
                if entry[2] is None:
                    raise MongrelKVCompatibilityError(f"MHSP PLE layer {lid} conv state missing")
                ple_mx = entry[2][0].astype(mx.float32)
                eval_list.append(ple_mx)
                if entry[3] is not None and ple_ngram > 1:
                    ple_tok_mx = entry[3]
                    eval_list.append(ple_tok_mx)
            pending_gdn[lid] = (conv_mx, state_mx, ple_mx, ple_tok_mx)

    if eval_list:
        mx.eval(*eval_list)

    layer_states: list[Any] = []
    ple_conv_arr: np.ndarray | None = None
    for lid in range(n_layers):
        if lid in pending_qsa:
            k_s, v_s, raw_k_mx, blk_v_mx = pending_qsa[lid]
            k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, lid)
            if k_thd.shape != (n_pos, n_kv_heads, head_dim):
                raise MongrelKVCompatibilityError(
                    f"MHSP QSA layer {lid} KV shape {k_thd.shape} != {(n_pos, n_kv_heads, head_dim)}"
                )
            k_bytes = encode_hybrid_kv_tensor(k_thd, eff_kv_type)
            v_bytes = encode_hybrid_kv_tensor(v_thd, eff_kv_type)
            presence = MHSP_PRESENCE_KV
            indexer_state = None
            pool_stride = max(1, idx_kpool)
            n_pool = n_pos // pool_stride
            if raw_k_mx is not None and blk_v_mx is not None:
                raw_k = np.asarray(raw_k_mx, dtype=np.float32)
                blk_v = np.asarray(blk_v_mx, dtype=np.float32)
                _check_finite_numpy(raw_k)
                _check_finite_numpy(blk_v)
                ring = np.zeros((MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32)
                ring_start = max(0, n_pos - MHSP_INDEXER_RING_ENTRIES)
                if n_pos > ring_start:
                    ring_idx = np.arange(ring_start, n_pos) & (
                        MHSP_INDEXER_RING_ENTRIES - 1
                    )
                    ring[ring_idx] = raw_k[ring_start:n_pos]
                if n_pool > 0:
                    pooled = np.ascontiguousarray(
                        blk_v[pool_stride - 1 : n_pool * pool_stride : pool_stride],
                        dtype=np.float32,
                    )
                else:
                    pooled = np.zeros((0, idx_hd), dtype=np.float32)
                indexer_state = Qwen4IndexerState(ring=ring, pooled_keys=pooled)
                presence |= MHSP_PRESENCE_INDEXER
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_QSA,
                        presence=presence,
                        pool_stride=pool_stride,
                        n_pool=n_pool,
                    ),
                    k_bytes=k_bytes,
                    v_bytes=v_bytes,
                    indexer=indexer_state,
                )
            )
        else:
            conv_mx, state_mx, ple_mx, ple_tok_mx = pending_gdn[lid]
            conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
            state_np = np.ascontiguousarray(np.asarray(state_mx, dtype=np.float32))
            _check_finite_numpy(conv_np)
            _check_finite_numpy(state_np)
            if ple_mx is not None:
                ple_conv_arr = np.ascontiguousarray(
                    np.asarray(ple_mx, dtype=np.float32).reshape(
                        ple_conv_k - 1, ple_ngram, hc, hidden
                    )
                )
                _check_finite_numpy(ple_conv_arr)
                if ple_tok_mx is not None and ple_ngram > 1:
                    cached_prev = [int(x) ^ int(ple_eos) for x in np.asarray(ple_tok_mx[0]).tolist()]
                    need = ple_ngram - 1
                    exp_tail = tok_arr[-need:].tolist()
                    if len(exp_tail) < need:
                        exp_tail = [ple_eos] * (need - len(exp_tail)) + exp_tail
                    if cached_prev != exp_tail:
                        raise MongrelKVCompatibilityError(
                            f"MHSP PLE cached token tail {cached_prev} disagrees with tok_hist tail {exp_tail}"
                        )
            pool_stride = max(1, idx_kpool)
            layer_states.append(
                Qwen4LayerState(
                    row=Qwen4LayerRow(
                        layer_id=lid,
                        layer_type=MHSP_LAYER_TYPE_GDN,
                        presence=MHSP_PRESENCE_GDN | MHSP_PRESENCE_CONV,
                        pool_stride=pool_stride,
                        n_pool=n_pos // pool_stride,
                    ),
                    gdn=Qwen4GdnState(conv_state=conv_np, state=state_np),
                )
            )

    if ple_conv_arr is None:
        ple_conv_arr = np.zeros((ple_conv_k - 1, ple_ngram, hc, hidden), dtype=np.float32)
    nextn_arr = (
        np.zeros((hc, hidden), dtype=np.float32)
        if last_h_nextn is None
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32).reshape(hc, hidden)
    )
    _check_finite_numpy(nextn_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=MHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 76 + len(layer_states) * 16,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=eff_prefix_sha,
    )
    hdr = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(caps.global_layers),
        n_gdn=len(caps.gdn_layers),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=eff_kv_type,
        has_mtp=0,
        enable_thinking=0,
    )
    page = Qwen4StatePage(
        envelope=env,
        header=hdr,
        layers=tuple(layer_states),
        ple_conv=ple_conv_arr,
        tok_hist=tok_arr,
        last_h_nextn=nextn_arr,
    )
    return encode_mhsp(page, quant=eff_rquant)


def extract_omlx_chsp_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    recurrent_quant: Any = None,
    kv_type: Any = None,
    model_fingerprint: bytes = b"\x00" * 32,
    tokenizer_fingerprint: bytes = b"\x00" * 32,
    adapter_fingerprint: bytes = b"\x00" * 32,
    prefix_token_sha256: bytes = b"\x00" * 32,
    tmax: int | None = None,
    last_hidden: np.ndarray | None = None,
    position_contract: bytes = b"cascade_nope_v1",
) -> bytes:
    """Extract a populated Cascade 3 / Nemotron-H MLX cache into canonical `CHSP` v1/v2 (`rec8`) bytes."""
    if not HAS_MONGRELKV:
        raise MongrelKVCompatibilityError("mongrelkv package is required for extraction")
    caps = describe_omlx_mongrelkv_capabilities(model)
    if not caps.supports_chsp:
        raise MongrelKVCompatibilityError(
            f"Model arch {caps.arch_family!r} does not support CHSP extraction"
        )
    expected_entries = len(caps.mamba2_layers) + len(caps.global_layers)
    if len(prompt_cache) != expected_entries:
        raise MongrelKVCompatibilityError(
            f"CHSP extraction expects {expected_entries} cache entries, got {len(prompt_cache)}"
        )

    args = getattr(model, "args", None)
    hidden = int(getattr(args, "hidden_size"))
    n_heads = int(getattr(args, "num_attention_heads"))
    n_kv_heads = int(getattr(args, "num_key_value_heads"))
    head_dim = int(getattr(args, "head_dim", None) or (hidden // n_heads))
    ssm_conv_kernel = int(getattr(args, "conv_kernel"))
    ssm_n_heads = int(getattr(args, "mamba_num_heads"))
    ssm_head_dim = int(getattr(args, "mamba_head_dim"))
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    ssm_n_groups = int(getattr(args, "n_groups"))
    ssm_state_size = int(getattr(args, "ssm_state_size"))

    pattern_str = getattr(args, "hybrid_override_pattern", None)
    if isinstance(pattern_str, str) and pattern_str:
        layer_pattern = pattern_str.encode("ascii")
    elif isinstance(pattern_str, (list, tuple)) and pattern_str:
        layer_pattern = "".join(str(c) for c in pattern_str).encode("ascii")
    else:
        model_layers = _get_model_layers(model)
        chars = []
        for ml in model_layers:
            k = _classify_model_layer(ml)
            chars.append("M" if k == "mamba2" else ("*" if k == "full_attention" else "E"))
        layer_pattern = "".join(chars).encode("ascii")

    eff_rquant = HybridRecurrentQuant.INT8_G32 if recurrent_quant is None else recurrent_quant
    eff_kv_type = CascadeKvType.F16 if kv_type is None else kv_type

    # Stage all layer slices/casts lazily and run a single batched mx.eval (I2).
    pending_mamba: list[tuple[mx.array, mx.array]] = []
    pending_attn: list[tuple[int, mx.array, mx.array]] = []
    eval_list: list[mx.array] = []
    for c_idx, entry in enumerate(prompt_cache):
        if _is_arrays_cache(entry):
            if len(entry.cache) < 2 or entry[0] is None or entry[1] is None:
                raise MongrelKVCompatibilityError(f"CHSP Mamba cache[{c_idx}] is empty")
            conv_mx = entry[0][0].astype(mx.float32)
            ssm_mx = entry[1][0].astype(mx.float32)
            pending_mamba.append((conv_mx, ssm_mx))
            eval_list.extend((conv_mx, ssm_mx))
        elif _is_plain_kv_cache(entry):
            k_s, v_s = _stage_kv_entry_f32(entry, c_idx)
            pending_attn.append((c_idx, k_s, v_s))
            eval_list.extend((k_s, v_s))
        else:
            raise MongrelKVCompatibilityError(
                f"Unsupported CHSP cache[{c_idx}] type {type(entry).__name__}"
            )
    if eval_list:
        mx.eval(*eval_list)

    mamba_layers: list[Any] = []
    for conv_mx, ssm_mx in pending_mamba:
        conv_np = np.ascontiguousarray(np.asarray(conv_mx, dtype=np.float32))
        ssm_np = np.ascontiguousarray(np.asarray(ssm_mx, dtype=np.float32))
        _check_finite_numpy(conv_np)
        _check_finite_numpy(ssm_np)
        mamba_layers.append(CascadeMambaLayer(conv_state=conv_np, ssm_state=ssm_np))

    attn_layers: list[Any] = []
    n_pos: int | None = None
    for c_idx, k_s, v_s in pending_attn:
        k_thd, v_thd = _finalize_kv_entry_thd_f32(k_s, v_s, c_idx)
        if n_pos is None:
            n_pos = int(k_thd.shape[0])
        elif int(k_thd.shape[0]) != n_pos:
            raise MongrelKVCompatibilityError(
                f"CHSP attention cache[{c_idx}] n_pos={k_thd.shape[0]} != {n_pos}"
            )
        attn_layers.append(
            CascadeAttnLayer(
                k_bytes=encode_hybrid_kv_tensor(k_thd, eff_kv_type),
                v_bytes=encode_hybrid_kv_tensor(v_thd, eff_kv_type),
            )
        )

    if n_pos is None or n_pos <= 0:
        raise MongrelKVCompatibilityError("CHSP extraction requires non-empty attention KV cache")

    lh_valid = 1
    lh_arr = (
        np.zeros((hidden,), dtype=np.float32)
        if last_hidden is None
        else np.ascontiguousarray(last_hidden, dtype=np.float32).reshape(hidden)
    )
    _check_finite_numpy(lh_arr)

    version = (
        HYBRID_STATE_PAGE_VERSION_V1
        if eff_rquant == HybridRecurrentQuant.FP32
        else HYBRID_STATE_PAGE_VERSION_V2
    )
    flags = 0
    if eff_rquant == HybridRecurrentQuant.INT8_G32:
        flags = HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    elif eff_rquant == HybridRecurrentQuant.BF16:
        flags = HYBRID_FLAG_RECURRENT_QUANT_BF16

    env = HybridEnvelope(
        magic=CHSP_MAGIC,
        version=version,
        flags=flags,
        header_bytes=HYBRID_ENVELOPE_BYTES + 58 + len(position_contract) + len(layer_pattern),
        payload_bytes=0,
        n_pos=n_pos,
        tmax=max(n_pos, int(tmax)) if tmax is not None else n_pos,
        model_fingerprint=model_fingerprint,
        tokenizer_fingerprint=tokenizer_fingerprint,
        adapter_fingerprint=adapter_fingerprint,
        prefix_token_sha256=prefix_token_sha256,
    )
    hdr = CascadeHeader(
        hidden=hidden,
        n_mamba=len(mamba_layers),
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=0,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=eff_kv_type,
        last_hidden_valid=lh_valid,
        position_contract=position_contract,
        layer_pattern=layer_pattern,
    )
    page = CascadeStatePage(
        envelope=env,
        header=hdr,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
    )
    return encode_chsp(page, quant=eff_rquant)


def extract_omlx_mongrelkv_page(
    model: Any,
    prompt_cache: Sequence[Any],
    *,
    tok_hist: Sequence[int] | None = None,
    **kwargs: Any,
) -> bytes:
    """Unified auto-dispatch extractor routing Bolt MKKV, Qwen4 MHSP, and Cascade 3 CHSP."""
    caps = describe_omlx_mongrelkv_capabilities(model)
    if caps.supports_mkkv:
        return extract_omlx_mkkv_page(model, prompt_cache, **kwargs)
    if caps.supports_mhsp:
        if tok_hist is None:
            raise MongrelKVCompatibilityError("MHSP extraction requires tok_hist")
        return extract_omlx_mhsp_page(model, prompt_cache, tok_hist, **kwargs)
    if caps.supports_chsp:
        return extract_omlx_chsp_page(model, prompt_cache, **kwargs)
    raise MongrelKVCompatibilityError(
        f"Loaded model arch {caps.arch_family!r} does not support MongrelKV extraction"
    )
