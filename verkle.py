# verkle.py  — Route A ready
from __future__ import annotations
from enum import Enum
from typing import Dict, List, Optional, Tuple
import hashlib
import blst  # uses P1/P2/PT classes from your SWIG binding

# ----- Global params (BLS12-381 Fr) -----
KEY_LEN_BITS = 256
KEY_LEN_BYTES = KEY_LEN_BITS // 8
WIDTH_BITS = 8
WIDTH = 1 << WIDTH_BITS  # 256-ary
MODULUS = 0x73EDA753299D7D483339D80809A1D80553BDA402FFFE5BFEFFFFFFFF00000001  # Fr

# ----- helpers (domain separation consistent) -----
def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()

def leaf_value_to_field(value: bytes) -> int:
    # Big-endian throughout the project
    return int.from_bytes(value, "big") % MODULUS

def hash_point_to_field(pt: "blst.P1") -> int:
    # Domain-separated hash-to-field for child commitments
    c = pt.compress()  # bytes
    return int.from_bytes(hashlib.sha256(b"VK_CHILD" + c).digest(), "big") % MODULUS


class NodeType(Enum):
    INNER = 1
    LEAF = 2


class VerkleNode:
    def __init__(self, node_type: NodeType, key: Optional[bytes] = None, value: Optional[bytes] = None):
        self.node_type: NodeType = node_type
        self.key: Optional[bytes] = key if node_type == NodeType.LEAF else None
        self.value: Optional[bytes] = value if node_type == NodeType.LEAF else None
        self.children: Optional[List[Optional["VerkleNode"]]] = [None] * WIDTH if node_type == NodeType.INNER else None
        self.commitment: blst.P1 = blst.P1()          # infinity / zero
        self.hash: bytes = b""                        # node hash (bytes)


class VerkleTree:
    """
    Verkle tree with 256-way branching; commitments in evaluation form (Lagrange basis).
    Expect `kzg` to provide:
      - compute_commitment_lagrange(values_dict) -> blst.P1
      - open_lagrange(values_dict, idx) -> (v:int, proof:any)
      - verify_lagrange(C:blst.P1, idx:int, v:int, proof:any) -> bool
    """
    def __init__(self, kzg):
        self.kzg = kzg
        self.root = VerkleNode(NodeType.INNER)

    # ---------- path indices ----------
    @staticmethod
    def get_verkle_indices(key: bytes) -> Tuple[int, ...]:
        assert isinstance(key, (bytes, bytearray)) and len(key) == KEY_LEN_BYTES, "key must be 32 bytes (big-endian)"
        # Each byte (0..255) selects a child at that level
        return tuple(key)

    # ---------- insert (structure only) ----------
    def insert(self, key: bytes, value: bytes) -> None:
        indices = self.get_verkle_indices(key)
        node = self.root
        L = len(indices)

        for depth, idx in enumerate(indices):
            # If we somehow arrive at a leaf before last depth, split it
            if node.node_type != NodeType.INNER:
                node = self._split_leaf(node, indices, depth)

            child = node.children[idx]
            if child is None:
                # place a leaf at last level, otherwise create inner and continue
                if depth == L - 1:
                    node.children[idx] = VerkleNode(NodeType.LEAF, key=key, value=value)
                    return
                nxt = VerkleNode(NodeType.INNER)
                node.children[idx] = nxt
                node = nxt
                continue

            if child.node_type == NodeType.LEAF:
                if child.key == key:
                    child.value = value  # update
                    return
                # need to split existing leaf and continue
                node.children[idx] = self._split_two_keys(child, key, value, indices, depth)
                return

            node = child

        # If we reach here and node is leaf with same key
        if node.node_type == NodeType.LEAF and node.key == key:
            node.value = value

    def _split_two_keys(self, existing_leaf: VerkleNode, new_key: bytes, new_value: bytes,
                        new_indices: Tuple[int, ...], at_depth: int) -> VerkleNode:
        """Replace a leaf at position `at_depth` by a chain of inner nodes until divergence, then hang two leaves."""
        assert existing_leaf.node_type == NodeType.LEAF and existing_leaf.key is not None
        old_indices = self.get_verkle_indices(existing_leaf.key)
        parent = VerkleNode(NodeType.INNER)
        node = parent
        d = at_depth + 1
        L = len(new_indices)
        # Descend while indices equal
        while d < L and old_indices[d] == new_indices[d]:
            nxt = VerkleNode(NodeType.INNER)
            node.children[new_indices[d]] = nxt
            node = nxt
            d += 1
        # Divergence (must happen before L)
        if d >= L:
            # In practice equal keys case shouldn't reach here
            # fallback: put/overwrite two leaves on distinct slots at last depth
            pass
        node.children[old_indices[d]] = existing_leaf
        node.children[new_indices[d]] = VerkleNode(NodeType.LEAF, key=new_key, value=new_value)
        return parent

    def _split_leaf(self, leaf: VerkleNode, indices: Tuple[int, ...], start_depth: int) -> VerkleNode:
        """If we encounter a leaf before last depth, push it down until last or divergence with given indices."""
        assert leaf.node_type == NodeType.LEAF and leaf.key is not None
        old_indices = self.get_verkle_indices(leaf.key)
        parent = VerkleNode(NodeType.INNER)
        node = parent
        d = start_depth
        L = len(indices)
        while d < L - 1:
            idx = old_indices[d]
            nxt = VerkleNode(NodeType.INNER)
            node.children[idx] = nxt
            node = nxt
            d += 1
        # place the leaf at its last slot
        node.children[old_indices[L - 1]] = leaf
        return parent

    # ---------- recompute commitments & hashes ----------
    def recompute(self) -> None:
        self._recompute_node(self.root)

    def _recompute_node(self, node: VerkleNode) -> None:
        if node.node_type == NodeType.LEAF:
            k = node.key or b""
            v = node.value or b""
            node.hash = sha256(k + v)
            return

        # inner node
        values: Dict[int, int] = {}
        for i, child in enumerate(node.children):
            if child is None:
                continue
            self._recompute_node(child)
            if child.node_type == NodeType.LEAF:
                if child.value is None:
                    continue
                v = leaf_value_to_field(child.value)
            else:
                v = hash_point_to_field(child.commitment)
            if v != 0:
                values[i] = v

        node.commitment = self.kzg.compute_commitment_lagrange(values)
        node.hash = sha256(node.commitment.compress())

    # ---------- proof / verify ----------
    def prove(self, key: bytes) -> List[Dict]:
        indices = self.get_verkle_indices(key)
        proof: List[Dict] = []
        node = self.root

        for depth, idx in enumerate(indices):
            if node.node_type != NodeType.INNER:
                raise KeyError("Path interrupted: expected INNER")

            child = node.children[idx]
            if child is None:
                raise KeyError("Key not present")

            # Build sparse values for this node
            values: Dict[int, int] = {}
            for i, c in enumerate(node.children):
                if c is None:
                    continue
                if c.node_type == NodeType.LEAF:
                    if c.value is None:
                        continue
                    v = leaf_value_to_field(c.value)
                else:
                    v = hash_point_to_field(c.commitment)
                if v != 0:
                    values[i] = v

            v, pi = self.kzg.open_lagrange(values, idx)
            proof.append({"C": node.commitment, "i": idx, "v": v, "pi": pi})

            if child.node_type == NodeType.LEAF:
                break
            node = child

        return proof

    @staticmethod
    def verify(kzg, key: bytes, value: bytes, proof: List[Dict]) -> bool:
        """Verify a path proof: per-level KZG check + linkage check to child commitment / leaf value."""
        indices = tuple(key)
        if not proof:
            return False

        for lvl, item in enumerate(proof):
            C = item["C"]; i = item["i"]; v = item["v"]; pi = item["pi"]
            if i != indices[lvl]:
                return False
            if not kzg.verify_lagrange(C, i, v, pi):
                return False

            last = (lvl == len(proof) - 1)
            if last:
                if v != leaf_value_to_field(value):
                    return False
            else:
                C_next = proof[lvl + 1]["C"]
                if v != hash_point_to_field(C_next):
                    return False

        return True
