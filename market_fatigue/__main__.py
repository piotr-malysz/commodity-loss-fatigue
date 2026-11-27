"""Entry point for `python -m market_fatigue` — hands control to `cli.main`."""

from .cli import main

raise SystemExit(main())
