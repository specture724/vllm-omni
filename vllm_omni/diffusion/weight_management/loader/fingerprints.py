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
        "681f7942ec5eae6f76ab70dc85bf77d7d399c0cacee52d3adda0274e2e080257",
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
        "c39e6c7dfd5420a70f164d12867b6f98693822264d8e2830ca2114e9358b5179",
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
        "1ecfa61bcb9a6acd392aab221ad246d42939a76a2ef50ca8c24c736ff5a1c085",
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
        _H3 + "vae._build_video_model",
        "minimax_h3",
        "18610fecc853a362078c696feec8888c76cb6696222a1b3d0525aa34c08ee9ea",
        _H3 + "vae._build_video_model",
        "Both backends use the same config-only video factory.",
    ),
    LegacyReader(
        _H3 + "vae._load_video_vae_encoder",
        "minimax_h3",
        "5c3456754bf5e142e553a9a4813031b27a7814f438f52c93921d0b7e141c6e2d",
        _H3 + "unified_build.build_video_vae",
        "Encoder-only factory declares selected native source prefixes.",
    ),
    LegacyReader(
        _H3 + "vae._build_audio_model",
        "minimax_h3",
        "82991292e45ac97fd86883529b234d99df17bb56e4169ae3e1e0594d4a78b03f",
        _H3 + "vae._build_audio_model",
        "Both backends use the same config-only audio factory.",
    ),
    LegacyReader(
        _H3 + "vae._load_audio_vae_encoder",
        "minimax_h3",
        "7d083e06e4e3a648d9ff41190eec16c26f4a1c15938befaa3a87a320db8d1c9d",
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
