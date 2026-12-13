"""Allow ``python -m clinical_nonparam_cli``."""

from .cli import main

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
