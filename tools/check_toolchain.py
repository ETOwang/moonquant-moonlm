#!/usr/bin/env python3
"""Assert that the installed MoonBit compiler satisfies the CI version floor."""

from __future__ import annotations

import argparse
import re
import sys


VERSION_RE = re.compile(
    r"(?:^|\s)v?(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?"
)


def parse_version(raw: str) -> tuple[int, int, int, tuple[str, ...] | None]:
    version = VERSION_RE.search(raw.strip())
    if version is None:
        raise ValueError(f"could not parse MoonBit compiler version from {raw!r}")
    major, minor, patch = (int(part) for part in version.group(1, 2, 3))
    prerelease = version.group(4)
    identifiers = tuple(prerelease.split(".")) if prerelease else None
    return major, minor, patch, identifiers


def compare_prerelease(
    actual: tuple[str, ...] | None,
    minimum: tuple[str, ...] | None,
) -> int:
    if actual is None:
        return 0
    if minimum is None:
        return -1
    for left, right in zip(actual, minimum):
        if left == right:
            continue
        left_numeric = left.isdigit()
        right_numeric = right.isdigit()
        if left_numeric and right_numeric:
            return (int(left) > int(right)) - (int(left) < int(right))
        if left_numeric != right_numeric:
            return -1 if left_numeric else 1
        return (left > right) - (left < right)
    return (len(actual) > len(minimum)) - (len(actual) < len(minimum))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("actual", help="output from 'moonc -v'")
    parser.add_argument("minimum", help="required minimum compiler version")
    args = parser.parse_args()

    try:
        actual = parse_version(args.actual)
        minimum = parse_version(args.minimum)
    except ValueError as error:
        print(f"::error::{error}", file=sys.stderr)
        return 1

    actual_core = actual[:3]
    minimum_core = minimum[:3]
    ordered = (actual_core > minimum_core) - (actual_core < minimum_core)
    if ordered == 0:
        ordered = compare_prerelease(actual[3], minimum[3])
    if ordered < 0:
        print(
            f"::error::moonc >= {args.minimum} required, got {args.actual}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
