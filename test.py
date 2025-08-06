import blst
G1 = blst.P1.generator(); G2 = blst.P2.generator()
e = blst.PT(G2.to_affine(), G1.to_affine())
e.mul(blst.PT(G2.to_affine(), G1.to_affine()).dup().neg())
print("pairing ok?", e.final_exp().is_one())  # True
