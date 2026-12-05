"""python -m munet_zoo.gemma4 download DIR
python -m munet_zoo.gemma4 ask DIR QUESTION [IMAGE ...] [--device vulkan:N] [--max-new-tokens N]
python -m munet_zoo.gemma4 chat DIR [munet.llm chat options; /image PATH attaches images]"""
import argparse
import sys
import time

from . import ask, download, load


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ("download", "ask", "chat"):
        sys.exit(__doc__)
    if argv[0] == "download":
        print(download(argv[1]))
        return
    if argv[0] == "chat":
        from munet.llm.__main__ import main as chat
        chat(argv[1:])
        return
    p = argparse.ArgumentParser(prog="python -m munet_zoo.gemma4 ask")
    p.add_argument("directory")
    p.add_argument("question")
    p.add_argument("images", nargs="*")
    p.add_argument("--device", default="vulkan")
    p.add_argument("--max-length", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--max-soft-tokens", type=int, default=None, help="tokens per image: 70, 140, 280, 560 or 1120")
    a = p.parse_args(argv[1:])
    t = time.perf_counter()
    lm = load(a.directory, device=a.device, max_length=a.max_length, max_soft_tokens=a.max_soft_tokens)
    print(f"loaded in {time.perf_counter() - t:.0f} s", file=sys.stderr)
    t = time.perf_counter()
    print(ask(lm, a.question, a.images, max_new_tokens=a.max_new_tokens, do_sample=False))
    print(f"answered in {time.perf_counter() - t:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
