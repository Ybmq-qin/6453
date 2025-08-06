# fft.py  — scalar-only FFT (do NOT use on group elements)
from typing import List

def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0

def expand_root_of_unity(root_of_unity: int, modulus: int, N: int = None) -> List[int]:
    """
    Return powers of a root of unity as:
        [1, ω^1, ω^2, ..., ω^{N-1}, 1]
    If N is None, infer the order by cycling until we get back to 1 (with a safety cap).
    NOTE: This is for SCALAR arithmetic in F_modulus only.
    """
    if N is None:
        # Fallback to cycle-detection (kept for backward compatibility).
        # Prefer passing N explicitly (e.g., WIDTH=256) for robustness.
        powers = [1]
        x = 1
        cap = 1 << 20  # safety cap to avoid infinite loops on bad inputs
        for _ in range(cap):
            x = (x * root_of_unity) % modulus
            powers.append(x)
            if x == 1:
                break
        else:
            raise ValueError("Root did not cycle back to 1 within safety cap; invalid root_of_unity/modulus?")
        return powers

    # Explicit N given: check ω^N == 1 and (if power of two) ω^{N/2} != 1
    if pow(root_of_unity, N, modulus) != 1:
        raise ValueError("root_of_unity**N % modulus != 1")
    if _is_power_of_two(N) and N > 1 and pow(root_of_unity, N // 2, modulus) == 1:
        raise ValueError("root_of_unity is not a primitive N-th root (fails power-of-two check)")

    powers = [1]
    x = 1
    for _ in range(1, N):
        x = (x * root_of_unity) % modulus
        powers.append(x)
    powers.append(1)  # trailing 1 for compatibility with older callers
    return powers

def _fft_scalar(vals: List[int], modulus: int, roots_of_unity: List[int]) -> List[int]:
    """
    Recursive Cooley–Tukey FFT over F_modulus (scalar only).
    roots_of_unity must be [1, ω, ω^2, ..., ω^{n-1}] (length n).
    """
    n = len(vals)
    if n == 1:
        return [vals[0] % modulus]

    # Split
    L = _fft_scalar(vals[0::2], modulus, roots_of_unity[0::2])
    R = _fft_scalar(vals[1::2], modulus, roots_of_unity[0::2])

    out = [0] * n
    for i, (x, y) in enumerate(zip(L, R)):
        t = (y * roots_of_unity[i]) % modulus
        out[i] = (x + t) % modulus
        out[i + n // 2] = (x - t) % modulus
    return out

def fft(vals: List[int], modulus: int, root_of_unity: int, inv: bool = False) -> List[int]:
    """
    In-place-free FFT over F_modulus.
    - vals: scalar list (ints). DO NOT pass group elements (e.g., blst.P1); this is scalar-only.
    - modulus: prime field modulus.
    - root_of_unity: primitive N-th root for the target length N.
    Behavior:
      * If len(vals) < N, zero-pad to N (where N is deduced from the root cycle).
      * If len(vals) > N, raise.
      * If inv=True, use ω^{-1} and multiply by N^{-1} at the end.
    """
    if not vals:
        return []

    # Ensure scalar input (common misuse is to pass group elements)
    if not isinstance(vals[0], int):
        raise TypeError("fft() expects scalar integers over the field; do NOT pass group elements.")

    # Build powers of ω; we infer N from the cycle as in the old API
    rootz = expand_root_of_unity(root_of_unity, modulus)  # [1, ω, ..., ω^{N-1}, 1]
    N = len(rootz) - 1
    if not _is_power_of_two(N):
        raise ValueError("FFT size N must be a power of two")

    # Pad or check length
    if len(vals) < N:
        a = vals + [0] * (N - len(vals))
    elif len(vals) == N:
        a = list(vals)
    else:
        raise ValueError(f"Input length {len(vals)} exceeds FFT size {N}")

    if inv:
        # Inverse FFT: use ω^{-1} sequence and scale by N^{-1}
        inv_len = pow(N, modulus - 2, modulus)
        roots = rootz[:0:-1]  # [ω^{N-1}, ..., ω, 1]  (drop the first 1)
        out = _fft_scalar(a, modulus, roots)
        return [(x * inv_len) % modulus for x in out]
    else:
        # Forward FFT with [1, ω, ..., ω^{N-1}]
        roots = rootz[:-1]    # length N
        return _fft_scalar(a, modulus, roots)
