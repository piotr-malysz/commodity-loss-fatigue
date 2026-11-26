"""Punkt wejścia `python -m zmeczenie` — przekazuje sterowanie do `cli.main`."""

from .cli import main

raise SystemExit(main())
