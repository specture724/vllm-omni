# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Legacy H3 reader inventory changes only when executable source changes."""

import importlib

import pytest

from vllm_omni.diffusion.weight_management.loader.fingerprints import LEGACY_READERS, source_digest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def resolve(qualname):
    """Resolve module and nested attributes without importing unrelated families."""
    parts = qualname.split(".")
    module_end = next(
        i
        for i in range(len(parts) - 1, 0, -1)
        if parts[i - 1]
        in (
            "encoder",
            "vae",
            "pipeline_minimax_h3",
            "minimax_h3_transformer",
            "latent_upscaler",
            "lora",
            "pdd_lora",
        )
    )
    value = importlib.import_module(".".join(parts[:module_end]))
    for name in parts[module_end:]:
        value = getattr(value, name)
    return value


@pytest.mark.parametrize("reader", LEGACY_READERS, ids=lambda reader: reader.qualname)
def test_legacy_fingerprint_matches_current_reader(reader):
    import inspect

    assert source_digest(inspect.getsource(resolve(reader.qualname))) == reader.digest
    assert reader.unified_counterpart or reader.note.strip()


def test_source_digest_ignores_comments_whitespace_and_docstrings():
    original = 'def reader(x):\n    """Old docs."""\n    return x + 1\n'
    reformatted = '\n    def reader(x):\n        """New docs."""\n        # Comment\n\n        return x+1  \n'
    assert source_digest(original) == source_digest(reformatted)
    assert source_digest(original) != source_digest(original.replace("x + 1", "x + 2"))
