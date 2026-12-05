"""Gemma 4 E2B instruct (int4 ONNX, text and images) on MuNet: download the weights, load, ask about images, chat.

    python -m munet_zoo.gemma4 download ~/models/gemma-4-e2b-it
    python -m munet_zoo.gemma4 ask ~/models/gemma-4-e2b-it "What changes between these frames?" f1.jpg f2.jpg
    python -m munet_zoo.gemma4 chat ~/models/gemma-4-e2b-it

The weights are not part of this repository. They come from Hugging Face under the Gemma terms of use.
"""
import os

REPO = "onnx-community/gemma-4-E2B-it-ONNX"
# Only what munet.llm needs: the q4 vision, embedding and decoder graphs with their sidecars, plus configs.
FILES = [f"onnx/{g}_q4.onnx*" for g in ("vision_encoder", "embed_tokens", "decoder_model_merged")] + [
    "config.json", "processor_config.json", "preprocessor_config.json", "generation_config.json", "tokenizer.json",
    "tokenizer_config.json", "chat_template.jinja"]


def download(directory, revision=None):
    """Fetch the q4 weights (about 3.5 GB) into directory; returns its path. Needs huggingface_hub."""
    from huggingface_hub import snapshot_download
    directory = os.path.expanduser(directory)
    snapshot_download(REPO, revision=revision, local_dir=directory, allow_patterns=FILES)
    return directory


def load(directory, *, device="vulkan", max_length=8192, prefill_chunk=128, max_soft_tokens=None):
    """A munet.llm.Gemma4VisionLM for a downloaded directory. max_soft_tokens (70, 140, 280, 560, 1120) sets the
    tokens per image; more keeps finer detail."""
    from munet.llm import VisionLM
    lm = VisionLM.from_pretrained(directory, device=device, max_length=max_length, prefill_chunk=prefill_chunk)
    if max_soft_tokens is not None:
        lm.max_soft_tokens = max_soft_tokens
    return lm


def ask(lm, question, images=(), **overrides):
    """One user turn: any number of images (photos or video frames, in order) followed by the question."""
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": question}]
    return lm.chat([{"role": "user", "content": content}], **overrides)
