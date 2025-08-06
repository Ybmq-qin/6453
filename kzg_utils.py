# kzg_utils.py  — Route A ready
import blst
from typing import Dict, List, Tuple, Optional
import pippenger

class KzgUtils:
    """
    KZG over BLS12-381 in evaluation (Lagrange) form for a fixed domain Ω of size WIDTH.
    SETUP must provide:
      - SETUP["g1_lagrange"]: List[blst.P1] with G1^{L_i(s)} for i=0..WIDTH-1
      - SETUP["g2"]:          List[blst.P2] with at least [G2^{s^0}, G2^{s^1}]
    DOMAIN is [ω^0, ω^1, ..., ω^{WIDTH-1}] with ω a WIDTH-th primitive root (mod Fr).
    """

    def __init__(self, MODULUS: int, WIDTH: int, DOMAIN: List[int], SETUP, primefield):
        self.MODULUS = MODULUS
        self.WIDTH = WIDTH
        self.DOMAIN = DOMAIN
        self.primefield = primefield

        # ---- SRS (Route A) ----
        self.g1_lagrange: List[blst.P1] = SETUP["g1_lagrange"]
        self.g2_mono: List[blst.P2] = SETUP["g2"]  # expect s^0, s^1 at least

        # Basic checks (lightweight)
        assert len(self.g1_lagrange) == self.WIDTH, "g1_lagrange size must equal WIDTH"
        assert len(self.DOMAIN) == self.WIDTH and self.DOMAIN[0] % MODULUS == 1

        # Precompute inverses used in inner quotient (1 / (1 - ω^t), t=1..WIDTH-1)
        self.inv_width = primefield.inv(self.WIDTH)
        self.inv_1_minus = [0] * self.WIDTH
        for t in range(1, self.WIDTH):
            self.inv_1_minus[t] = primefield.inv((1 - self.DOMAIN[t]) % self.MODULUS)

    # ----------------------------------------------------------------------
    # Evaluation at z ∉ Ω via barycentric formula (rarely used in Verkle path)
    # f given as dense evaluation list of length WIDTH
    # ----------------------------------------------------------------------
    def evaluate_polynomial_in_evaluation_form(self, f: List[int], z: int) -> int:
        """
        f(z) = (1 - z^n)/n * sum_{i=0}^{n-1} ( f(ω^i) * ω^i / (z - ω^i) )
        valid only when z is outside the domain Ω.
        """
        n = self.WIDTH
        pf = self.primefield
        z %= self.MODULUS
        acc = 0
        for i in range(n):
            denom = (z - self.DOMAIN[i]) % self.MODULUS
            acc = (acc + pf.mul(f[i] * self.DOMAIN[i] % self.MODULUS, pf.inv(denom))) % self.MODULUS
        factor = (pow(z, n, self.MODULUS) - 1) % self.MODULUS
        return (acc * factor % self.MODULUS) * self.inv_width % self.MODULUS

    # ----------------------------------------------------------------------
    # Inner quotient q(X) = (f(X) - f(ω^j)) / (X - ω^j)  in evaluation form.
    # Input: f as dense evaluation list length WIDTH, index j in [0..WIDTH-1]
    # Output: q as dense evaluation list length WIDTH
    # ----------------------------------------------------------------------
    def compute_inner_quotient_in_evaluation_form(self, f: List[int], index: int) -> List[int]:
        """
        For i != j:
            q(ω^i) = (f(ω^i) - f(ω^j)) * ω^{-i} * (1 / (1 - ω^{j-i}))
        And q(ω^j) is derived so that f(X) - f(ω^j) = (X - ω^j) q(X) holds in evaluation form.
        """
        n, m = self.WIDTH, self.MODULUS
        q = [0] * n
        y = f[index] % m

        for i in range(n):
            if i == index:
                continue
            t = (index - i) % n
            # q[i] = (f[i]-y) * ω^{-i} * inv(1 - ω^t)
            val = (f[i] - y) % m
            val = (val * self.DOMAIN[(-i) % n]) % m         # ω^{-i}
            val = (val * self.inv_1_minus[t]) % m           # / (1 - ω^{t})
            q[i] = val
            # Accumulate q[index] term
            # Using relation: q(ω^j) = - sum_{i≠j} ω^{i-j} * q(ω^i)
            q[index] = (q[index] - self.DOMAIN[(i - index) % n] * val) % m

        return q

    # ----------------------------------------------------------------------
    # Outer quotient when z ∉ Ω (exact division case)
    # q(ω^i) = (f(ω^i) - y) / (ω^i - z)
    # ----------------------------------------------------------------------
    def compute_outer_quotient_in_evaluation_form(self, f: List[int], z: int, y: int) -> List[int]:
        q = [0] * self.WIDTH
        pf = self.primefield
        z %= self.MODULUS
        for i in range(self.WIDTH):
            q[i] = pf.div((f[i] - y) % self.MODULUS, (self.DOMAIN[i] - z) % self.MODULUS)
        return q

    # ----------------------------------------------------------------------
    # MSM helpers (dense/sparse)
    # ----------------------------------------------------------------------
    def _commit_dense(self, coeffs: List[int]) -> blst.P1:
        """
        Commitment with dense evaluation vector: sum coeffs[i] * G1_lagrange[i]
        """
        # reduce mod p
        scalars = [c % self.MODULUS for c in coeffs]
        return pippenger.lincomb(self.g1_lagrange, scalars, modulus=self.MODULUS)

    def compute_commitment_lagrange(self, values: Dict[int, int]) -> blst.P1:
        """
        Sparse commitment in evaluation/Lagrange basis.
        `values`: { index -> f(ω^index) } ; indices in [0..WIDTH-1]
        """
        if not values:
            return blst.P1()  # zero
        idxs = list(values.keys())
        scalars = [values[i] % self.MODULUS for i in idxs]
        bases = [self.g1_lagrange[i] for i in idxs]
        return pippenger.lincomb(bases, scalars, modulus=self.MODULUS)

    # ----------------------------------------------------------------------
    # KZG open/verify API specialized for z = ω^idx (Verkle uses this path)
    # ----------------------------------------------------------------------
    def open_lagrange(self, values: Dict[int, int], idx: int) -> Tuple[int, blst.P1]:
        """
        Open f at z = ω^idx where f is given sparsely on Ω.
        Returns (v, proof) where v = f(ω^idx), proof is commitment to q in Lagrange basis.
        """
        # build dense f
        f = [0] * self.WIDTH
        for i, v in values.items():
            f[i] = v % self.MODULUS

        z = self.DOMAIN[idx] % self.MODULUS
        v = f[idx] % self.MODULUS
        q = self.compute_inner_quotient_in_evaluation_form(f, idx)
        pi = self._commit_dense(q)
        return v, pi

    def verify_lagrange(self, C: blst.P1, idx: int, v: int, proof: blst.P1) -> bool:
        """
        Verify opening at z = ω^idx: check e(C - v·G1, G2) == e(proof, s·G2 - z·G2).
        """
        z = self.DOMAIN[idx] % self.MODULUS
        return self.check_kzg_proof(C, z, v % self.MODULUS, proof)

    # ----------------------------------------------------------------------
    # Generic KZG check (basis-agnostic): e(C - y·G1, G2) == e(pi, s·G2 - z·G2)
    # ----------------------------------------------------------------------
    def check_kzg_proof(self, C: blst.P1, z: int, y: int, pi: blst.P1) -> bool:
        """
        Pairing check:
            e( C - y·G1 ,  G2 )  *  e( -pi ,  s·G2 - z·G2 )  ==  1
        """
        # Left: C - y·G1
        G1_gen = blst.P1.generator()
        left_g1 = C.dup().add(G1_gen.dup().mult(y).neg()).to_affine()

        # Right: (s - z)·G2  =  s·G2  -  z·G2
        G2_gen = blst.P2.generator()
        sG2 = self.g2_mono[1].dup()              # s^1 * G2
        zG2 = G2_gen.dup().mult(z % self.MODULUS)
        right_g2 = sG2.add(zG2.neg()).to_affine()

        # Pairings: PT expects (G2_affine, G1_affine)
        e1 = blst.PT(G2_gen.to_affine(), left_g1)              # e(C - yG1, G2)
        e2 = blst.PT(right_g2, pi.dup().neg().to_affine())     # e(-pi, sG2 - zG2)
        e1.mul(e2)
        return e1.final_exp().is_one()

    # ----------------------------------------------------------------------
    # Optional: evaluate + open at arbitrary z (outside Ω)
    # ----------------------------------------------------------------------
    def evaluate_and_compute_kzg_proof(self, f: List[int], z: int) -> Tuple[int, blst.P1]:
        """
        Evaluate dense f at arbitrary z and produce proof.
        If z ∈ Ω, falls back to inner-quotient path automatically.
        """
        z_mod = z % self.MODULUS
        if z_mod in self.DOMAIN:
            index = self.DOMAIN.index(z_mod)
            y = f[index] % self.MODULUS
            q = self.compute_inner_quotient_in_evaluation_form(f, index)
        else:
            y = self.evaluate_polynomial_in_evaluation_form(f, z_mod)
            q = self.compute_outer_quotient_in_evaluation_form(f, z_mod, y)
        pi = self._commit_dense(q)
        return y, pi
