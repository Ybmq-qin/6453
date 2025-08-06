# poly_utils.py
from typing import List, Dict

class PrimeField:
    """
    Arithmetic over F_p (p prime) with polynomials represented as
    coefficient lists in ascending order: p[i] is coeff of x^i.
    """

    def __init__(self, modulus: int):
        # quick Fermat sanity check: 2^p ≡ 2 (mod p) for prime p
        assert pow(2, modulus, modulus) == 2, "modulus must be prime"
        self.modulus = modulus

    # ---------- scalar ops ----------
    def add(self, x: int, y: int) -> int:
        return (x + y) % self.modulus

    def sub(self, x: int, y: int) -> int:
        return (x - y) % self.modulus

    def mul(self, x: int, y: int) -> int:
        return (x * y) % self.modulus

    def exp(self, x: int, p: int) -> int:
        return pow(x % self.modulus, p, self.modulus)

    def inv(self, a: int) -> int:
        """Modular inverse; raise on zero."""
        a %= self.modulus
        if a == 0:
            raise ZeroDivisionError("inverse of 0 does not exist in F_p")
        # extended Euclidean algorithm
        lm, hm = 1, 0
        low, high = a, self.modulus
        while low > 1:
            r = high // low
            lm, hm = hm - lm * r, lm
            low, high = high - low * r, low
        return lm % self.modulus

    def multi_inv(self, values: List[int]) -> List[int]:
        """
        Batched inverses: returns [1/v_i], with 0 -> 0. O(n) inversions + 1 inverse.
        """
        m = self.modulus
        prefix = [1]
        for v in values:
            prefix.append((prefix[-1] * (v % m or 1)) % m)
        inv_all = self.inv(prefix[-1]) if prefix[-1] != 0 else 0
        out = [0] * len(values)
        for i in range(len(values) - 1, -1, -1):
            v = values[i] % m
            if v == 0:
                out[i] = 0
            else:
                out[i] = (prefix[i] * inv_all) % m
                inv_all = (inv_all * v) % m
        return out

    def div(self, x: int, y: int) -> int:
        y %= self.modulus
        if y == 0:
            raise ZeroDivisionError("division by zero in F_p")
        return (x % self.modulus) * self.inv(y) % self.modulus

    # ---------- helpers ----------
    def normalize(self, p: List[int]) -> List[int]:
        """Trim highest zeros; return [] for the zero polynomial."""
        i = len(p) - 1
        while i >= 0 and (p[i] % self.modulus) == 0:
            i -= 1
        return p[: i + 1] if i >= 0 else []

    # ---------- polynomial ops ----------
    def eval_poly_at(self, p: List[int], x: int) -> int:
        """Horner's rule; p[i] is coeff of x^i."""
        m = self.modulus
        x %= m
        acc = 0
        for coeff in reversed(p):
            acc = (acc * x + coeff) % m
        return acc

    def add_polys(self, a: List[int], b: List[int]) -> List[int]:
        m = self.modulus
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            ai = a[i] if i < len(a) else 0
            bi = b[i] if i < len(b) else 0
            out[i] = (ai + bi) % m
        return self.normalize(out)

    def sub_polys(self, a: List[int], b: List[int]) -> List[int]:
        m = self.modulus
        n = max(len(a), len(b))
        out = [0] * n
        for i in range(n):
            ai = a[i] if i < len(a) else 0
            bi = b[i] if i < len(b) else 0
            out[i] = (ai - bi) % m
        return self.normalize(out)

    def mul_by_const(self, a: List[int], c: int) -> List[int]:
        m = self.modulus
        c %= m
        return self.normalize([(ai * c) % m for ai in a])

    def mul_polys(self, a: List[int], b: List[int]) -> List[int]:
        if not a or not b:
            return []
        m = self.modulus
        out = [0] * (len(a) + len(b) - 1)
        for i, aval in enumerate(a):
            ai = aval % m
            if ai == 0:
                continue
            for j, bval in enumerate(b):
                out[i + j] = (out[i + j] + ai * (bval % m)) % m
        return self.normalize(out)

    def div_polys(self, a: List[int], b: List[int]) -> List[int]:
        """
        Polynomial long division (a/b) over F_p, assuming deg(a) >= deg(b), b != 0.
        Returns the quotient; remainder can be obtained with mod_polys.
        """
        A = self.normalize(a[:])
        B = self.normalize(b[:])
        if not B:
            raise ZeroDivisionError("division by zero polynomial")
        apos, bpos = len(A) - 1, len(B) - 1
        if apos < bpos:
            return []
        m = self.modulus
        inv_b_lead = self.inv(B[bpos])
        q = [0] * (apos - bpos + 1)
        while apos >= bpos and A:
            coeff = (A[apos] * inv_b_lead) % m
            q[apos - bpos] = coeff
            # A -= coeff * x^{apos-bpos} * B
            for i in range(bpos + 1):
                A[apos - bpos + i] = (A[apos - bpos + i] - coeff * B[i]) % m
            # trim
            while A and A[-1] == 0:
                A.pop()
            apos = len(A) - 1
        return self.normalize(q)

    def mod_polys(self, a: List[int], b: List[int]) -> List[int]:
        """Remainder of a/b over F_p."""
        B = self.normalize(b[:])
        if not B:
            raise ZeroDivisionError("mod by zero polynomial")
        q = self.div_polys(a, B)
        prod = self.mul_polys(B, q)
        r = self.sub_polys(a, prod)
        return self.normalize(r)

    def sparse(self, coeff_dict: Dict[int, int]) -> List[int]:
        """Build polynomial from {degree: coeff} (ascending)."""
        if not coeff_dict:
            return []
        m = self.modulus
        deg = max(coeff_dict.keys())
        out = [0] * (deg + 1)
        for k, v in coeff_dict.items():
            out[k] = v % m
        return self.normalize(out)

    def zpoly(self, xs: List[int]) -> List[int]:
        """
        ∏(X - xi) over F_p, returned in ascending coefficients.
        """
        m = self.modulus
        poly = [1]  # constant 1
        for x in xs:
            x %= m
            newp = [0] * (len(poly) + 1)
            for i, ai in enumerate(poly):
                newp[i] = (newp[i] - ai * x) % m       # * (-xi)
                newp[i + 1] = (newp[i + 1] + ai) % m   # * X
            poly = newp
        return self.normalize(poly)

    # ---------- interpolation ----------
    def lagrange_interp(self, xs: List[int], ys: List[int]) -> List[int]:
        """
        Recover degree-(n-1) polynomial passing through (xs[i], ys[i]).
        Returns coefficients in ascending order.
        """
        assert len(xs) == len(ys) and xs, "need equal non-empty xs, ys"
        m = self.modulus
        xs = [x % m for x in xs]
        ys = [y % m for y in ys]

        root = self.zpoly(xs)  # ∏(X - xi), deg n
        nums = [self.div_polys(root, [(-x) % m, 1]) for x in xs]  # size n, deg n-1
        denoms = [self.eval_poly_at(nums[i], xs[i]) for i in range(len(xs))]
        invdenoms = self.multi_inv(denoms)

        out = [0] * len(ys)  # degree n-1
        for i in range(len(xs)):
            yi = ys[i]
            if yi == 0:
                continue
            scale = (yi * invdenoms[i]) % m
            for j in range(len(out)):
                out[j] = (out[j] + nums[i][j] * scale) % m
        return self.normalize(out)

    # ---------- optional optimized helpers ----------
    def eval_quartic(self, p: List[int], x: int) -> int:
        """Optimized evaluation for degree-3 (length 4) polynomials."""
        m = self.modulus
        x %= m
        xsq = (x * x) % m
        xcb = (xsq * x) % m
        return (p[0] + p[1] * x + p[2] * xsq + p[3] * xcb) % m

    def lagrange_interp_4(self, xs: List[int], ys: List[int]) -> List[int]:
        """Lagrange interpolation specialized for 4 points (degree 3)."""
        m = self.modulus
        x01, x02, x03, x12, x13, x23 = (
            xs[0] * xs[1] % m,
            xs[0] * xs[2] % m,
            xs[0] * xs[3] % m,
            xs[1] * xs[2] % m,
            xs[1] * xs[3] % m,
            xs[2] * xs[3] % m,
        )
        eq0 = [(-x12 * xs[3]) % m, (x12 + x13 + x23) % m, (-xs[1] - xs[2] - xs[3]) % m, 1]
        eq1 = [(-x02 * xs[3]) % m, (x02 + x03 + x23) % m, (-xs[0] - xs[2] - xs[3]) % m, 1]
        eq2 = [(-x01 * xs[3]) % m, (x01 + x03 + x13) % m, (-xs[0] - xs[1] - xs[3]) % m, 1]
        eq3 = [(-x01 * xs[2]) % m, (x01 + x02 + x12) % m, (-xs[0] - xs[1] - xs[2]) % m, 1]
        e0 = self.eval_poly_at(eq0, xs[0] % m)
        e1 = self.eval_poly_at(eq1, xs[1] % m)
        e2 = self.eval_poly_at(eq2, xs[2] % m)
        e3 = self.eval_poly_at(eq3, xs[3] % m)
        e01 = (e0 * e1) % m
        e23 = (e2 * e3) % m
        invall = self.inv((e01 * e23) % m)
        inv_y0 = ys[0] * invall % m * e1 % m * e23 % m
        inv_y1 = ys[1] * invall % m * e0 % m * e23 % m
        inv_y2 = ys[2] * invall % m * e01 % m * e3 % m
        inv_y3 = ys[3] * invall % m * e01 % m * e2 % m
        return [
            (eq0[i] * inv_y0 + eq1[i] * inv_y1 + eq2[i] * inv_y2 + eq3[i] * inv_y3) % m
            for i in range(4)
        ]

    def lagrange_interp_2(self, xs: List[int], ys: List[int]) -> List[int]:
        """Lagrange interpolation specialized for 2 points (degree 1)."""
        m = self.modulus
        eq0 = [(-xs[1]) % m, 1]
        eq1 = [(-xs[0]) % m, 1]
        e0 = self.eval_poly_at(eq0, xs[0] % m)
        e1 = self.eval_poly_at(eq1, xs[1] % m)
        invall = self.inv((e0 * e1) % m)
        inv_y0 = ys[0] * invall % m * e1 % m
        inv_y1 = ys[1] * invall % m * e0 % m
        return [(eq0[i] * inv_y0 + eq1[i] * inv_y1) % m for i in range(2)]

    def multi_interp_4(self, xsets: List[List[int]], ysets: List[List[int]]) -> List[List[int]]:
        """
        Batched degree-3 interpolation; returns list of 4-coeff polynomials (ascending).
        """
        m = self.modulus
        data = []
        invtargets = []
        for xs, ys in zip(xsets, ysets):
            x01, x02, x03, x12, x13, x23 = (
                xs[0] * xs[1] % m,
                xs[0] * xs[2] % m,
                xs[0] * xs[3] % m,
                xs[1] * xs[2] % m,
                xs[1] * xs[3] % m,
                xs[2] * xs[3] % m,
            )
            eq0 = [(-x12 * xs[3]) % m, (x12 + x13 + x23) % m, (-xs[1] - xs[2] - xs[3]) % m, 1]
            eq1 = [(-x02 * xs[3]) % m, (x02 + x03 + x23) % m, (-xs[0] - xs[2] - xs[3]) % m, 1]
            eq2 = [(-x01 * xs[3]) % m, (x01 + x03 + x13) % m, (-xs[0] - xs[1] - xs[3]) % m, 1]
            eq3 = [(-x01 * xs[2]) % m, (x01 + x02 + x12) % m, (-xs[0] - xs[1] - xs[2]) % m, 1]
            e0 = self.eval_quartic(eq0, xs[0] % m)
            e1 = self.eval_quartic(eq1, xs[1] % m)
            e2 = self.eval_quartic(eq2, xs[2] % m)
            e3 = self.eval_quartic(eq3, xs[3] % m)
            data.append([ys, eq0, eq1, eq2, eq3])
            invtargets.extend([e0, e1, e2, e3])

        invalls = self.multi_inv(invtargets)
        out = []
        for i, (ys, eq0, eq1, eq2, eq3) in enumerate(data):
            inv_e0, inv_e1, inv_e2, inv_e3 = invalls[i * 4 : i * 4 + 4]
            inv_y0 = ys[0] * inv_e0 % m
            inv_y1 = ys[1] * inv_e1 % m
            inv_y2 = ys[2] * inv_e2 % m
            inv_y3 = ys[3] * inv_e3 % m
            out.append([
                (eq0[j] * inv_y0 + eq1[j] * inv_y1 + eq2[j] * inv_y2 + eq3[j] * inv_y3) % m
                for j in range(4)
            ])
        return out
