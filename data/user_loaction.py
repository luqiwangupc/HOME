"""Disabled legacy position generator.

The stored position grouping does not match the default 2--3-subtask task
file, and the paper does not specify the exact ES/device placement rule.
"""


def main() -> None:
    raise RuntimeError(
        "Legacy random position generation is disabled pending an "
        "author-confirmed fixed scenario."
    )


if __name__ == "__main__":
    main()
