"""Allow `python -m forecastledger audit ledger.csv`."""

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
