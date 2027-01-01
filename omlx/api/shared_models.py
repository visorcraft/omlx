# SPDX-License-Identifier: Apache-2.0
"""Shared models and utilities for API responses."""

import time
import uuid
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_PAGES_PER_REQUEST = 8


class IDPrefix(str, Enum):
    """Prefixes for generated IDs."""

    CHAT_COMPLETION = "chatcmpl"
    COMPLETION = "cmpl"
    MESSAGE = "msg"
    EMBEDDING = "emb"
    RERANK = "rerank"
    RESPONSE = "resp"
    FUNCTION_CALL = "fc"
    REASONING = "rs"


def generate_id(prefix: IDPrefix, length: int = 8) -> str:
    """Generate a unique ID with the given prefix.

    Args:
        prefix: The ID prefix to use
        length: Length of the random suffix (default 8)

    Returns:
        Generated ID string (e.g., "chatcmpl-abc12345")
    """
    if prefix == IDPrefix.MESSAGE:
        # Anthropic style: msg_<24-char-hex>
        return f"msg_{uuid.uuid4().hex[:24]}"
    if prefix == IDPrefix.RESPONSE:
        return f"resp_{uuid.uuid4().hex[:24]}"
    if prefix == IDPrefix.FUNCTION_CALL:
        return f"fc_{uuid.uuid4().hex[:8]}"
    if prefix == IDPrefix.REASONING:
        return f"rs_{uuid.uuid4().hex[:24]}"
    return f"{prefix.value}-{uuid.uuid4().hex[:length]}"


def get_unix_timestamp() -> int:
    """Get current Unix timestamp.

    Returns:
        Current time as Unix timestamp (integer seconds since epoch)
    """
    return int(time.time())


class BaseUsage(BaseModel):
    """Base class for token usage statistics.

    This provides a foundation for both OpenAI-style (prompt_tokens/completion_tokens)
    and Anthropic-style (input_tokens/output_tokens) usage tracking.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def model_post_init(self, __context) -> None:
        """Calculate total_tokens and sync Anthropic-style aliases."""
        if self.total_tokens == 0 and (self.prompt_tokens > 0 or self.completion_tokens > 0):
            object.__setattr__(
                self,
                "total_tokens",
                self.prompt_tokens + self.completion_tokens,
            )
        if self.input_tokens == 0 and self.prompt_tokens > 0:
            object.__setattr__(self, "input_tokens", self.prompt_tokens)
        if self.output_tokens == 0 and self.completion_tokens > 0:
            object.__setattr__(self, "output_tokens", self.completion_tokens)


class MongrelKVPageSpec(BaseModel):
    """Single page specification within a multi-page ``mongrel_kv.pages`` composition."""

    model_config = ConfigDict(extra="forbid")

    page: str = Field(min_length=1)
    pos_offset: int | None = Field(default=None, ge=0)
    expected_crc32: int | str | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    strict_bolt_geometry: bool | None = None
    tenant_id: str | None = None

    @field_validator("pos_offset", mode="before")
    @classmethod
    def _reject_bool_pos_offset(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("pos_offset must be an integer >= 0, not a boolean")
        return v


class MongrelKVRequestOptions(BaseModel):
    """Per-request MongrelKV injection options accepted on OpenAI and Anthropic routes."""

    model_config = ConfigDict(extra="forbid")

    page: str | None = Field(default=None, min_length=1)
    pages: list[MongrelKVPageSpec] | None = None
    pos_offset: int = Field(default=0, ge=0)
    expected_crc32: int | str | None = None
    expected_sha256: str | None = None
    expected_system_prompt_sha256: str | None = None
    expected_base_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    strict_bolt_geometry: bool = False
    tenant_id: str | None = None

    @field_validator("pos_offset", mode="before")
    @classmethod
    def _reject_bool_pos_offset(cls, v: object) -> object:
        if isinstance(v, bool):
            raise ValueError("pos_offset must be an integer >= 0, not a boolean")
        return v

    @model_validator(mode="after")
    def _validate_single_or_multi_page(self) -> "MongrelKVRequestOptions":
        has_page = self.page is not None
        has_pages = self.pages is not None
        if has_page and has_pages:
            raise ValueError(
                "Specify either 'page' or 'pages' in mongrel_kv, not both"
            )
        if not has_page and not has_pages:
            raise ValueError("mongrel_kv requires either 'page' or 'pages'")
        if has_pages:
            assert self.pages is not None
            if len(self.pages) == 0:
                raise ValueError("mongrel_kv.pages must contain at least one page")
            if len(self.pages) > MAX_PAGES_PER_REQUEST:
                raise ValueError(
                    f"mongrel_kv.pages has {len(self.pages)} pages, exceeding "
                    f"MAX_PAGES_PER_REQUEST ({MAX_PAGES_PER_REQUEST})"
                )
            if "pos_offset" in self.model_fields_set:
                raise ValueError(
                    "Specify pos_offset on individual entries of mongrel_kv.pages "
                    "rather than top-level mongrel_kv.pos_offset"
                )
            if self.expected_crc32 is not None or self.expected_sha256 is not None:
                raise ValueError(
                    "Specify expected_sha256/expected_crc32 on individual entries "
                    "of mongrel_kv.pages rather than top-level mongrel_kv"
                )
            distinct_tenants = {
                entry.tenant_id
                for entry in self.pages
                if entry.tenant_id is not None
            }
            if len(distinct_tenants) > 1:
                raise ValueError(
                    "All pages in mongrel_kv.pages must share the same tenant_id"
                )
            prev_explicit_offset: int | None = None
            for idx, entry in enumerate(self.pages):
                if entry.pos_offset is not None:
                    if (
                        prev_explicit_offset is not None
                        and entry.pos_offset <= prev_explicit_offset
                    ):
                        raise ValueError(
                            f"mongrel_kv.pages[{idx}].pos_offset ({entry.pos_offset}) must be "
                            f"strictly greater than previous explicit pos_offset ({prev_explicit_offset})"
                        )
                    prev_explicit_offset = entry.pos_offset
                for shared_field in (
                    "tenant_id",
                    "expected_system_prompt_sha256",
                    "expected_base_fingerprint",
                    "expected_tokenizer_fingerprint",
                    "expected_adapter_fingerprint",
                ):
                    top_val = getattr(self, shared_field)
                    ent_val = getattr(entry, shared_field)
                    if (
                        top_val is not None
                        and ent_val is not None
                        and top_val != ent_val
                    ):
                        raise ValueError(
                            f"mongrel_kv.pages[{idx}].{shared_field} conflicts with "
                            f"top-level mongrel_kv.{shared_field}"
                        )
                if (
                    "strict_bolt_geometry" in self.model_fields_set
                    and entry.strict_bolt_geometry is not None
                    and entry.strict_bolt_geometry != self.strict_bolt_geometry
                ):
                    raise ValueError(
                        f"mongrel_kv.pages[{idx}].strict_bolt_geometry conflicts with "
                        "top-level mongrel_kv.strict_bolt_geometry"
                    )
        return self

    def resolved_page_specs(self) -> tuple[MongrelKVPageSpec, ...]:
        """Expand single-page or multi-page options into normalized per-page specs."""
        if self.pages is not None:
            out: list[MongrelKVPageSpec] = []
            for entry in self.pages:
                out.append(
                    MongrelKVPageSpec(
                        page=entry.page,
                        pos_offset=entry.pos_offset,
                        expected_crc32=entry.expected_crc32,
                        expected_sha256=entry.expected_sha256,
                        expected_system_prompt_sha256=(
                            entry.expected_system_prompt_sha256
                            if entry.expected_system_prompt_sha256 is not None
                            else self.expected_system_prompt_sha256
                        ),
                        expected_base_fingerprint=(
                            entry.expected_base_fingerprint
                            if entry.expected_base_fingerprint is not None
                            else self.expected_base_fingerprint
                        ),
                        expected_tokenizer_fingerprint=(
                            entry.expected_tokenizer_fingerprint
                            if entry.expected_tokenizer_fingerprint is not None
                            else self.expected_tokenizer_fingerprint
                        ),
                        expected_adapter_fingerprint=(
                            entry.expected_adapter_fingerprint
                            if entry.expected_adapter_fingerprint is not None
                            else self.expected_adapter_fingerprint
                        ),
                        strict_bolt_geometry=(
                            entry.strict_bolt_geometry
                            if entry.strict_bolt_geometry is not None
                            else self.strict_bolt_geometry
                        ),
                        tenant_id=(
                            entry.tenant_id
                            if entry.tenant_id is not None
                            else self.tenant_id
                        ),
                    )
                )
            return tuple(out)
        assert self.page is not None
        return (
            MongrelKVPageSpec(
                page=self.page,
                pos_offset=self.pos_offset,
                expected_crc32=self.expected_crc32,
                expected_sha256=self.expected_sha256,
                expected_system_prompt_sha256=self.expected_system_prompt_sha256,
                expected_base_fingerprint=self.expected_base_fingerprint,
                expected_tokenizer_fingerprint=self.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=self.expected_adapter_fingerprint,
                strict_bolt_geometry=self.strict_bolt_geometry,
                tenant_id=self.tenant_id,
            ),
        )
