"""Module entrypoint allowing `python -m revlim.bench` execution."""

from __future__ import annotations

import sys

from revlim.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["bench", *sys.argv[1:]]))
