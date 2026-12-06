# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Source-sensitive inventory of legacy checkpoint readers and converters.

source_digest dedents source and hashes its AST without location attributes.
Comments, blank lines, whitespace, and leading module/class/function docstrings
are ignored. Other string literals remain executable source and affect hashes.
Empty type-parameter fields are omitted for Python 3.10/3.12 AST compatibility.
The generic Diffusers entry pins full-pipeline loading without claiming a model migration.
"""

from __future__ import annotations

import ast
import hashlib
import textwrap
from dataclasses import dataclass


def source_digest(source: str) -> str:
    """Return a normalized source SHA256, raising SyntaxError for invalid Python."""
    tree = ast.parse(textwrap.dedent(source).strip())
    for node in ast.walk(tree):
        if getattr(node, "type_params", None) == []:
            setattr(node, "_fields", tuple(field for field in node._fields if field != "type_params"))
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
    return hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()


@dataclass(frozen=True)
class LegacyReader:
    """Pin a reader's qualified name, family, digest and migration counterpart.

    A missing counterpart requires a concrete note. Inventory changes require
    review of the corresponding unified path or an inapplicability explanation.
    """

    qualname: str
    family: str
    digest: str
    unified_counterpart: str | None
    note: str

    def __post_init__(self) -> None:
        """Reject incomplete inventory entries, including unexplained missing counterparts."""
        if (
            not self.qualname
            or not self.family
            or len(self.digest) != 64
            or any(character not in "0123456789abcdef" for character in self.digest)
        ):
            raise ValueError("reader requires a qualified name, family and SHA256 digest")
        if self.unified_counterpart is None and not self.note.strip():
            raise ValueError("a missing unified counterpart requires a concrete note")


_H3 = "vllm_omni.diffusion.models.minimax_h3."
_WRITER = "vllm_omni.diffusion.weight_management.loader.writer.NativeWriter."
LEGACY_READERS = (
    LegacyReader(
        _H3 + "pipeline_minimax_h3.MiniMaxH3Pipeline.load_weights",
        "minimax_h3",
        "28851a002d51cce5e01f1d1a4c6efc0efcfa1836a9fe5ab49540fcee98d0a661",
        _WRITER + "write",
        "NativeWriter retains the native writer; NativeReader._read_source owns unified adapter fusion.",
    ),
    LegacyReader(
        _H3 + "encoder.MiniMaxH3Qwen3VLEncoder.load_weights",
        "minimax_h3",
        "c2787a71b06da29238220913f8251702f9ba3e2b3a5d1ff6e7fe579f1844e3fa",
        _H3 + "encoder.MiniMaxH3Qwen3VLEncoder.load_weights",
        "Shared native encoder converter/writer.",
    ),
    LegacyReader(
        _H3 + "minimax_h3_transformer.MiniMaxH3DiTModel.load_weights",
        "minimax_h3",
        "3029ac2227a95d31303335f9ee4eafa10839488594c79210f966be237629b7f5",
        _H3 + "minimax_h3_transformer.MiniMaxH3DiTModel.load_weights",
        "Shared packed DiT writer.",
    ),
    LegacyReader(
        _H3 + "minimax_h3_transformer.MiniMaxH3DiTModel.post_load_weights",
        "minimax_h3",
        "44537f0da463529716796347c71ad21efaf11c3fac64bf6b6b9f5171c35f2555",
        _H3 + "minimax_h3_transformer.MiniMaxH3DiTModel.post_load_weights",
        "Shared native dtype validation runs inside pipeline weight writing.",
    ),
    LegacyReader(
        _H3 + "vae._load_remote_component",
        "minimax_h3",
        "dac60934801938ae854b8ff8a51079e77338c09daa72099d38068bc87afc2b26",
        _H3 + "unified_build.build_video_vae",
        "Video/audio use their respective config-only native factories.",
    ),
    LegacyReader(
        _H3 + "vae._load_selected_state_dict",
        "minimax_h3",
        "b6b925c430169999d8fdf8fb63aacab3213ef38f4354a6a45601ef1b08fbb42e",
        _H3 + "unified_build.write_native_vae",
        "Selected checkpoint prefixes are declared before writing.",
    ),
    LegacyReader(
        _H3 + "vae._load_video_vae_encoder",
        "minimax_h3",
        "e36354615c3a4168b5b875286b261e86136ea0393a635cba1a2032e44203df3b",
        _H3 + "unified_build.build_video_vae",
        "Encoder-only factory declares selected native source prefixes.",
    ),
    LegacyReader(
        _H3 + "vae._load_audio_vae_encoder",
        "minimax_h3",
        "8f7705fed14f35b18ae5761785a0016dc1321a63d2c63b66c6eeb1e3b58475ff",
        _H3 + "unified_build.build_audio_vae",
        "Encoder-only factory declares selected native source prefixes.",
    ),
    LegacyReader(
        _H3 + "latent_upscaler._read_state_dict",
        "minimax_h3",
        "15726b6cbfc51e7238740d6ba4cba20a94b5f0136a91e041557d0e7b08dcd141",
        _H3 + "unified_build.build_latent_upscaler",
        "Immutable checkpoint metadata constructs the resizer; NativeReader and the dense writer copy weights.",
    ),
    LegacyReader(
        _H3 + "latent_upscaler.load_minimax_h3_latent_upscaler",
        "minimax_h3",
        "f232a700d270b05c6dda0ba7a4e25b743a69db37526b0f0a0d3356d77b52d06f",
        _H3 + "unified_build.build_latent_upscaler",
        "Immutable checkpoint metadata constructs the resizer; NativeReader and the dense writer copy weights.",
    ),
    LegacyReader(
        _H3 + "lora.load_minimax_h3_turbo_lora",
        "minimax_h3",
        "3963396ea1c00a1b00786a154b65eeb8e6915ddc17e7e66ca216da065212d952",
        None,
        "Native unified rejects ordinary turbo LoRA; this optional reader remains legacy-only.",
    ),
    LegacyReader(
        _H3 + "lora.load_minimax_h3_native_adapter",
        "minimax_h3",
        "00e52162836f274d889462426896f09f3b0c9800950771f78763f9ce6c675712",
        None,
        "Native unified rejects ordinary dynamic adapters; native adapter conversion remains legacy-only.",
    ),
    LegacyReader(
        _H3 + "pdd_lora.load_minimax_h3_pdd_lora",
        "minimax_h3",
        "a431a2956d0b790d6b6d1cdc997c2213f4fe2b1c761c587ba8c281dc30674189",
        None,
        "Native unified rejects PDD paths; distilled PDD loading/fusion remains legacy-only.",
    ),
    LegacyReader(
        "vllm_omni.diffusion.models.diffusers_adapter.pipeline_diffusers_adapter.DiffusersAdapterPipeline._load_weights",
        "diffusers",
        "f6e29669b40de6596d6fb5eec4567f44c4e3cbdbe086ecc28078ecf33b6daf41",
        "vllm_omni.diffusion.weight_management.loader.diffusers.build_diffusers_pipeline",
        "Legacy full-pipeline pretrained loading remains unchanged; unified uses declared HF components.",
    ),
)
