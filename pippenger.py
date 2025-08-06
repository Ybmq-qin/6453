# pippenger.py
import blst
from itertools import zip_longest
from random import randint
from time import time
from typing import List, Optional

# -----------------------------
# Helpers
# -----------------------------
def _zero_g1() -> blst.P1:
    """Return G1 infinity (additive identity)."""
    return blst.P1()  # zero / infinity

def integer_in_base(i: int, b: int) -> List[int]:
    """Decompose integer i into base-b digits (LSB-first)."""
    if i == 0:
        return [0]
    r = []
    while i > 0:
        r.append(i % b)
        i //= b
    return r

# -----------------------------
# Naive linear combination
# -----------------------------
def lincomb_naive(group_elements: List[blst.P1], factors: List[int], modulus: Optional[int] = None) -> blst.P1:
    """
    Direct linear combination: sum_i (factors[i] * group_elements[i]).
    If modulus is provided, factors are reduced mod modulus.
    """
    assert len(group_elements) == len(factors)
    acc = _zero_g1()
    if modulus is None:
        for g, f in zip(group_elements, factors):
            if f == 0:
                continue
            acc.add(g.dup().mult(f))
    else:
        for g, f in zip(group_elements, factors):
            f = f % modulus
            if f == 0:
                continue
            acc.add(g.dup().mult(f))
    return acc

# -----------------------------
# Simplified Pippenger MSM
# -----------------------------
def pippenger_simple(group_elements: List[blst.P1], factors: List[int], modulus: Optional[int] = None) -> blst.P1:
    """
    A Python Pippenger-like MSM. Suitable for teaching/benchmark, not constant-time.
    - factors optionally reduced mod `modulus` (curve order / Fr).
    - Uses fixed-size bucket arrays per window (faster than dict-of-lists).
    """
    assert len(group_elements) == len(factors)
    n = len(group_elements)
    if n == 0:
        return _zero_g1()

    # Choose window size d such that (d+2) * 2^(d+2) < n (common heuristic)
    d = 1
    while (d + 2) * (1 << (d + 2)) < n:
        d += 1
    # Clamp to sane range
    if d < 4:
        d = 4
    if d > 16:
        d = 16
    b = 1 << d  # base

    # Preprocess scalars to base-b digits (LSB-first)
    if modulus is None:
        digits = [integer_in_base(int(f), b) for f in factors]
    else:
        digits = [integer_in_base(int(f) % modulus, b) for f in factors]

    wmax = max(len(ds) for ds in digits)
    result = _zero_g1()

    # Process from most significant window down to least
    for w in range(wmax - 1, -1, -1):
        if w != wmax - 1:
            # Equivalent to d doublings: multiply by base b in one call
            result.mult(b)

        # Buckets for digits 1..(b-1)
        buckets = [_zero_g1() for _ in range(b)]

        # Fill buckets
        for g, ds in zip(group_elements, digits):
            dgt = ds[w] if w < len(ds) else 0
            if dgt != 0:
                buckets[dgt].add(g)

        # Aggregate buckets: sum (bucket[d] * d)
        total = _zero_g1()
        for dgt in range(1, b):
            bk = buckets[dgt]
            if not bk.is_inf():  # non-zero
                total.add(bk.dup().mult(dgt))

        result.add(total)

    return result

# -----------------------------
# Unified entry with heuristic
# -----------------------------
def lincomb(group_elements: List[blst.P1], factors: List[int], modulus: Optional[int] = None,
            threshold_naive: int = 32) -> blst.P1:
    """
    Heuristic MSM:
      - if n <= threshold_naive -> naive
      - else -> simplified Pippenger
    Provide `modulus` (Fr order) to ensure scalars reduced properly.
    """
    n = len(group_elements)
    if n <= threshold_naive:
        return lincomb_naive(group_elements, factors, modulus)
    return pippenger_simple(group_elements, factors, modulus)

# -----------------------------
# Basic test/benchmark
# -----------------------------
def _lincomb_reference(group_elements: List[blst.P1], factors: List[int], modulus: Optional[int] = None) -> blst.P1:
    return lincomb_naive(group_elements, factors, modulus)

def test_pippenger(group_elements: List[blst.P1], factors: List[int], modulus: Optional[int] = None) -> None:
    """
    Compare naive and Pippenger results and print simple timings.
    """
    n = len(group_elements)
    t0 = time()
    ref = _lincomb_reference(group_elements, factors, modulus)
    t1 = time()
    res = pippenger_simple(group_elements, factors, modulus)
    t2 = time()

    print(f"n = {n} multiexp")
    print(f"Naive linear combination: {t1 - t0:.6f} s")
    print(f"Simplified Pippenger    : {t2 - t1:.6f} s")
    assert ref.is_equal(res), "MSM mismatch between naive and pippenger_simple"

if __name__ == "__main__":
    # Quick local check: same base point repeated with random scalars
    n = 1 << 14  # 16384
    G = blst.P1.generator()
    group = [G] * n
    # NOTE: if you know the curve order (Fr), pass it as modulus to reduce scalars
    factors = [randint(0, (1 << 255)) for _ in range(n)]
    test_pippenger(group, factors, modulus=None)
