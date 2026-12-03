"""python -m munet_zoo.gemma4 download DIR | chat DIR [munet.llm chat options]"""
import sys

from . import download


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ("download", "chat"):
        sys.exit(__doc__)
    if argv[0] == "download":
        print(download(argv[1]))
        return
    from munet.llm.__main__ import main as chat
    chat(argv[1:])


if __name__ == "__main__":
    main()
