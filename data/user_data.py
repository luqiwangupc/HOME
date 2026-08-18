"""Disabled legacy task generator.

The historical script derived task size from random session duration, which
conflicts with HOME.tex. Existing raw CSV files are preserved, but regeneration
is blocked until the authors provide the exact scenario-construction rule.
"""


def main() -> None:
    raise RuntimeError(
        "Legacy random task generation is disabled; confirm and encode the "
        "paper scenario rule in config/home.json before regenerating data."
    )


if __name__ == "__main__":
    main()
