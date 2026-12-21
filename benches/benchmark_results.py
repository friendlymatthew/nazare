"""Compare native engine results without importing the DuckDB runtime."""

import math
from decimal import Decimal


def verify(q, rows, expected):
    # Q11 orders by value only. Check descending order and allow ties.
    if q == 11:
        for result in (rows, expected):
            if any(Decimal(a[1]) < Decimal(b[1]) for a, b in zip(result, result[1:])):
                raise ValueError("Q11 values out of order")
            result.sort(key=lambda row: int(row[0]))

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

    for row, reference in zip(rows, expected, strict=True):
        for i, (actual, value) in enumerate(zip(row, reference, strict=True)):
            if actual == ("NULL" if value is None else value):
                continue

            if i in floats.get(q, ()):
                if math.isclose(
                    float(actual), float(value), rel_tol=1e-12 if q == 17 else 2e-15
                ):
                    continue
            elif i in decimals.get(q, ()) and Decimal(actual) == Decimal(value):
                continue
            raise ValueError(f"Q{q} column {i}: {actual!r} != {value!r}")
