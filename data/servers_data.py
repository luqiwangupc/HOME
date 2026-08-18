"""Disabled multi-server legacy data generator.

HOME.tex models one home edge server; random multi-server data are not part of
the formal reproduction pipeline.
"""


def main() -> None:
    raise RuntimeError("The multi-server generator is outside the HOME model.")


if __name__ == "__main__":
    main()
