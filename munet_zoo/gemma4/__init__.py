"""Gemma 4 E2B (text only, int4 ONNX) on MuNet: download the weights, load a CausalLM, chat.

    python -m munet_zoo.gemma4 download ~/models/gemma4int4
    python -m munet_zoo.gemma4 chat ~/models/gemma4int4

The weights are not part of this repository. They come from Hugging Face under the Gemma terms of use.
"""
import os

REPO = "sizzlebop/gemma-4-E2B-text-only-onnx-int4"
# Only what munet.llm needs: the two q4 graphs with their sidecars, tokenizer, chat template and sampling defaults.
FILES = ["onnx/decoder_model_merged_q4.onnx*", "onnx/embed_tokens_q4.onnx*", "tokenizer.json", "tokenizer_config.json",
         "chat_template.jinja", "generation_config.json", "config.json", "README.md"]


def download(directory, revision=None):
    """Fetch the ONNX weights (about 3.6 GB) into directory; returns its path. Needs huggingface_hub."""
    from huggingface_hub import snapshot_download
    directory = os.path.expanduser(directory)
    snapshot_download(REPO, revision=revision, local_dir=directory, allow_patterns=FILES)
    return directory


def load(directory, *, device="vulkan", max_length=8192, prefill_chunk=128):
    """A munet.llm.CausalLM for a downloaded directory."""
    from munet.llm import CausalLM
    return CausalLM.from_pretrained(directory, device=device, max_length=max_length, prefill_chunk=prefill_chunk)
