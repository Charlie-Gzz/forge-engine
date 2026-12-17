"""Paged KV cache manager, Python reference (bookkeeping only; the tensors live in the model runner).

Every sequence owns a block table: a list of block ids, `block_size` tokens per block. Blocks are
shared through reference counts. A block that is full and computed is registered in the prefix cache
under a chained hash of all tokens up to and including it, so a later sequence with the same prefix
reuses it instead of recomputing (the chain makes the cache a radix tree over blocks: a block can only
be found through its parent).

Rules (the C++ version must follow them exactly; the L1D replay tests check it):
- Free blocks are a stack. Initially block 0 is on top. Released uncached blocks are pushed in
  reverse table order (tail first), so the head of a freed table is reused first.
- A cached block with no users stays in the cache ("evictable"). A new block comes from the free
  stack first; only when it is empty is an evictable block evicted: the one with the smallest
  (last_access, -depth, block_id). A parent is touched whenever its child is, so children are always
  evicted before their parents.
- A prefix lookup matches at most (len(tokens) - 1) // block_size blocks: the last prompt token is
  always recomputed, because its logits are needed.
- Hashes are FNV-1a 64-bit over the parent hash (8 bytes, little-endian) and each token (4 bytes,
  little-endian). A hit also compares the stored tokens, so a hash collision can never cause a wrong hit.
- Copy-on-write: before a sequence writes into a block shared with another sequence (after `fork`),
  the block is copied into a fresh one; the copy is returned to the caller.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from forge.reference.decisions import DecisionLog

FNV_OFFSET = 0xCBF29CE484222325
FNV_PRIME = 0x100000001B3
MASK64 = (1 << 64) - 1
ROOT_HASH = FNV_OFFSET


def _fnv_bytes(h: int, data: bytes) -> int:
    for byte in data:
        h ^= byte
        h = (h * FNV_PRIME) & MASK64
    return h


def block_hash(parent: int, tokens) -> int:
    h = _fnv_bytes(FNV_OFFSET, parent.to_bytes(8, "little"))
    for t in tokens:
        h = _fnv_bytes(h, (t & 0xFFFFFFFF).to_bytes(4, "little"))
    return h


@dataclass
class Block:
    id: int
    ref_count: int = 0
    hash: int | None = None  # set while registered in the prefix cache
    tokens: tuple[int, ...] | None = None
    depth: int = 0  # index of this block in the table that filled it
    last_access: int = 0


@dataclass
class SeqState:
    table: list[int] = field(default_factory=list)
    hashes: list[int] = field(default_factory=list)  # chained hashes of this sequence's full, committed blocks


class KVCacheManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int = 16,
        prefix_cache: bool = True,
        log: DecisionLog | None = None,
        hasher: Callable[[int, Sequence[int]], int] = block_hash,
    ):
        self.hasher = hasher  # the C++ core's block_hash can be swapped in (L1D)
        self.block_size = block_size
        self.prefix_cache = prefix_cache
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_stack: list[int] = list(range(num_blocks - 1, -1, -1))
        self.evictable: set[int] = set()
        self.cached: dict[int, int] = {}  # hash -> block id
        self.seqs: dict[int, SeqState] = {}
        self.clock = 0
        self.log = log or DecisionLog(enabled=False)

    # ---- queries -------------------------------------------------------------------------------
    @property
    def num_blocks(self) -> int:
        return len(self.blocks)

    def num_free(self) -> int:
        """Blocks a new allocation can use: truly free plus evictable cached blocks."""
        return len(self.free_stack) + len(self.evictable)

    def num_seqs(self) -> int:
        return len(self.seqs)

    def blocks_needed(self, seq_id: int, total_tokens: int) -> int:
        have = len(self.seqs[seq_id].table) if seq_id in self.seqs else 0
        return max(0, -(-total_tokens // self.block_size) - have)

    def table(self, seq_id: int) -> list[int]:
        return self.seqs[seq_id].table

    # ---- operations ----------------------------------------------------------------------------
    def lookup(self, seq_id: int, tokens: list[int]) -> int:
        """Start a sequence: reuse cached prefix blocks. Returns the number of cached tokens."""
        assert seq_id not in self.seqs, f"sequence {seq_id} already has a table"
        self.clock += 1
        state = SeqState()
        self.seqs[seq_id] = state
        if self.prefix_cache:
            h = ROOT_HASH
            for i in range((len(tokens) - 1) // self.block_size):
                chunk = tuple(tokens[i * self.block_size : (i + 1) * self.block_size])
                h = self.hasher(h, chunk)
                bid = self.cached.get(h)
                if bid is None or self.blocks[bid].tokens != chunk:
                    break
                self._acquire(bid)
                state.table.append(bid)
                state.hashes.append(h)
        self.log.emit("hit", seq=seq_id, blocks=state.table, tokens=len(state.table) * self.block_size)
        return len(state.table) * self.block_size

    def allocate(self, seq_id: int, total_tokens: int) -> bool:
        """Grow the table to hold `total_tokens`. All or nothing: returns False and changes nothing if short."""
        need = self.blocks_needed(seq_id, total_tokens)
        if need > self.num_free():
            self.log.emit("alloc_fail", seq=seq_id, need=need, free=self.num_free())
            return False
        state = self.seqs[seq_id]
        new, evicted = [], []
        for _ in range(need):
            bid = self._take_block(evicted)
            blk = self.blocks[bid]
            blk.ref_count = 1
            blk.depth = len(state.table)
            blk.last_access = self.clock
            state.table.append(bid)
            new.append(bid)
        if need:
            self.log.emit("alloc", seq=seq_id, blocks=new, evicted=evicted)
        return True

    def commit(self, seq_id: int, tokens: list[int]) -> None:
        """Register every newly full block of `tokens` (all tokens whose KV is now computed) in the cache."""
        if not self.prefix_cache:
            return
        state = self.seqs[seq_id]
        registered = []
        full = len(tokens) // self.block_size
        for i in range(len(state.hashes), min(full, len(state.table))):
            parent = state.hashes[-1] if state.hashes else ROOT_HASH
            chunk = tuple(tokens[i * self.block_size : (i + 1) * self.block_size])
            h = self.hasher(parent, chunk)
            state.hashes.append(h)
            bid = state.table[i]
            blk = self.blocks[bid]
            if h not in self.cached and blk.hash is None:
                blk.hash, blk.tokens = h, chunk
                self.cached[h] = bid
                registered.append(bid)
        if registered:
            self.log.emit("commit", seq=seq_id, blocks=registered)

    def free(self, seq_id: int) -> None:
        """Release a sequence's blocks, tail first. Cached blocks stay in the cache as evictable."""
        self.clock += 1
        state = self.seqs.pop(seq_id)
        to_cache, to_free = [], []
        for bid in reversed(state.table):
            blk = self.blocks[bid]
            blk.ref_count -= 1
            assert blk.ref_count >= 0, f"block {bid} ref count went negative"
            if blk.ref_count == 0:
                blk.last_access = self.clock
                if blk.hash is not None:
                    self.evictable.add(bid)
                    to_cache.append(bid)
                else:
                    self.free_stack.append(bid)
                    to_free.append(bid)
        self.log.emit("free", seq=seq_id, cached=to_cache, freed=to_free)

    def fork(self, parent_id: int, child_id: int) -> None:
        """The child shares every block of the parent (for parallel samples of one prompt)."""
        self.clock += 1
        parent = self.seqs[parent_id]
        for bid in parent.table:
            self._acquire(bid)
        self.seqs[child_id] = SeqState(list(parent.table), list(parent.hashes))
        self.log.emit("fork", parent=parent_id, child=child_id, blocks=parent.table)

    def copy_on_write(self, seq_id: int, position: int) -> tuple[int, int] | None | bool:
        """Before writing the token at `position`: if its block is shared, copy it to a new block.

        Returns (src, dst) for the runner to copy, None if no copy was needed, False if out of blocks.
        """
        state = self.seqs[seq_id]
        idx = position // self.block_size
        src = state.table[idx]
        if self.blocks[src].ref_count <= 1:
            return None
        if self.num_free() == 0:
            self.log.emit("cow_fail", seq=seq_id, block=src)
            return False
        evicted: list[int] = []
        dst = self._take_block(evicted)
        self.blocks[dst].ref_count = 1
        self.blocks[dst].depth = idx
        self.blocks[dst].last_access = self.clock
        self.blocks[src].ref_count -= 1
        state.table[idx] = dst
        del state.hashes[idx:]  # the copy is a private, unregistered block
        self.log.emit("cow", seq=seq_id, src=src, dst=dst, evicted=evicted)
        return src, dst

    # ---- internals -----------------------------------------------------------------------------
    def _acquire(self, bid: int) -> None:
        blk = self.blocks[bid]
        if blk.ref_count == 0:
            self.evictable.discard(bid)
        blk.ref_count += 1
        blk.last_access = self.clock

    def _take_block(self, evicted: list[int]) -> int:
        if self.free_stack:
            return self.free_stack.pop()
        bid = min(self.evictable, key=lambda b: (self.blocks[b].last_access, -self.blocks[b].depth, b))
        self.evictable.remove(bid)
        blk = self.blocks[bid]
        del self.cached[blk.hash]
        blk.hash, blk.tokens = None, None
        evicted.append(bid)
        return bid

    def check_invariants(self) -> None:
        """Raise AssertionError if bookkeeping is inconsistent (used by property and stress tests)."""
        users = [0] * self.num_blocks
        for state in self.seqs.values():
            assert len(set(state.table)) == len(state.table), "a table lists the same block twice"
            for bid in state.table:
                users[bid] += 1
        free = set(self.free_stack)
        assert len(free) == len(self.free_stack), "a block is on the free stack twice"
        for blk in self.blocks:
            assert blk.ref_count == users[blk.id], f"block {blk.id}: ref {blk.ref_count} != users {users[blk.id]}"
            in_free, in_evict = blk.id in free, blk.id in self.evictable
            if blk.ref_count > 0:
                assert not in_free and not in_evict, f"block {blk.id} in use but also free"
            else:
                assert in_free != in_evict, f"block {blk.id} unused but not exactly one of free/evictable"
            if in_evict:
                assert blk.hash is not None
            if blk.hash is not None:
                assert self.cached.get(blk.hash) == blk.id, f"block {blk.id} hash not mapped to it"
        assert len(self.cached) == sum(b.hash is not None for b in self.blocks)
