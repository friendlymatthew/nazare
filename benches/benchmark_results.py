"""Compare native engine results without importing the DuckDB runtime."""

import math
from decimal import Decimal, InvalidOperation


def verify(q, rows, expected):
    if len(rows) != len(expected):
        raise ValueError(f"Q{q} expected {len(expected)} rows, got {len(rows)}")
    # Q11 orders by value only. Check descending order and allow ties.
    if q == 11:

        def ordered(result):
            try:
                values = [Decimal(row[1]) for row in result]
                if any(a < b for a, b in zip(values, values[1:])):
                    raise ValueError("Q11 values out of order")
                return sorted(result, key=lambda row: int(row[0]))
            except (InvalidOperation, TypeError, IndexError) as error:
                raise ValueError("invalid Q11 result") from error

        rows, expected = ordered(rows), ordered(expected)

    floats = {1: (6, 7, 8), 8: (1,), 14: (0,), 17: (0,)}
    decimals = {
        1: (2, 3, 4, 5),
        2: (0,),
        3: (1,),
        5: (1,),
        6: (0,),
        7: (3,),
        9: (2,),
        10: (2, 3),
        11: (1,),
        15: (4,),
        18: (4, 5),
        19: (0,),
        22: (2,),
    }

    for n, (row, reference) in enumerate(zip(rows, expected, strict=True), 1):
        if len(row) != len(reference):
            raise ValueError(
                f"Q{q} row {n} expected {len(reference)} columns, got {len(row)}"
            )
        for i, (actual, value) in enumerate(zip(row, reference, strict=True)):
            if actual == ("NULL" if value is None else value):
                continue
            try:
                if i in floats.get(q, ()):
                    if math.isclose(
                        float(actual), float(value), rel_tol=1e-12 if q == 17 else 2e-15
                    ):
                        continue
                elif i in decimals.get(q, ()) and Decimal(actual) == Decimal(value):
                    continue
            except (InvalidOperation, TypeError, ValueError):
                # Report malformed numbers and unexpected NULLs at the mismatched cell.
                pass
            raise ValueError(f"Q{q} row {n} column {i + 1}: {actual!r} != {value!r}")
