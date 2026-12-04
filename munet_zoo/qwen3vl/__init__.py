"""Qwen3-VL 4B Instruct (int4 ONNX) on MuNet: download the weights, load a VisionLM, ask about images or frames.

    python -m munet_zoo.qwen3vl download ~/models/qwen3-vl-4b
    python -m munet_zoo.qwen3vl ask ~/models/qwen3-vl-4b "What changes between these frames?" f1.jpg f2.jpg f3.jpg
    python -m munet_zoo.qwen3vl chat ~/models/qwen3-vl-4b

The weights are not part of this repository. They come from Hugging Face under the Apache-2.0 licence.
"""
import os

REPO = "onnx-community/Qwen3-VL-4B-Instruct-ONNX"
VARIANT = "onnxruntime/cuda/cuda-int4-rtn-block-32"  # int4 graphs; MuNet runs them on any Vulkan GPU
FILES = [f"{VARIANT}/{name}" for name in (
    "vision.onnx*", "embedding.onnx*", "text.onnx*", "config.json", "processor_config.json", "genai_config.json",
    "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")]


def download(directory, revision=None):
    """Fetch the ONNX weights (about 3.7 GB) into directory; returns the model folder. Needs huggingface_hub."""
    from huggingface_hub import snapshot_download
    directory = os.path.expanduser(directory)
    snapshot_download(REPO, revision=revision, local_dir=directory, allow_patterns=FILES)
    return os.path.join(directory, VARIANT)


def model_dir(directory):
    """The folder holding text.onnx: directory itself, or its download sub-folder."""
    directory = os.path.expanduser(directory)
    nested = os.path.join(directory, VARIANT)
    return nested if os.path.exists(os.path.join(nested, "text.onnx")) else directory


def load(directory, *, device="vulkan", max_length=8192, max_pixels=None):
    """A munet.llm.VisionLM for a downloaded directory. max_pixels caps each image's area (default 640x640)."""
    from munet.llm import VisionLM
    return VisionLM.from_pretrained(model_dir(directory), device=device, max_length=max_length,
                                    max_pixels=max_pixels)


def ask(lm, question, images, **overrides):
    """One user turn with any number of images (photos or video frames, in order) followed by the question."""
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": question}]
    return lm.chat([{"role": "user", "content": content}], **overrides)
