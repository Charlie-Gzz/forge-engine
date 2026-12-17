"""L1: KV cache manager (Python reference). Unit rules plus seeded random op sequences with invariants."""

from hypothesis import given, settings
from hypothesis import strategies as st

from forge.reference.decisions import DecisionLog
from forge.reference.kv import ROOT_HASH, KVCacheManager, block_hash
from tests.differential.events import generate_kv_ops, replay_kv


def kv(num_blocks=8, block_size=4, prefix_cache=True):
    return KVCacheManager(num_blocks, block_size, prefix_cache, DecisionLog())


def test_hash_is_fixed_fnv1a():
    # Pinned values (checked against a separate byte-level FNV-1a): the C++ version must match them.
    assert block_hash(ROOT_HASH, []) == 0xF4ED18EBF16AA5CC
    assert block_hash(ROOT_HASH, [1, 2, 3]) == 0x9F49AB25CF34D94C
    assert block_hash(0, [151643, 7]) == 0xCCFDBDB0F23FEBEB
    assert block_hash(ROOT_HASH, [1, 2, 3]) != block_hash(ROOT_HASH, [1, 2, 4])
    assert block_hash(1, [5]) != block_hash(2, [5])


def test_free_stack_hands_out_block_zero_first_and_reuses_head_first():
    m = kv()
    m.lookup(0, [9] * 10)
    assert m.allocate(0, 10)
    assert m.table(0) == [0, 1, 2]
    m.free(0)  # uncached (never committed): pushed tail first, so block 0 is on top again
    m.lookup(1, [8])
    m.allocate(1, 1)
    assert m.table(1) == [0]


def test_allocate_is_all_or_nothing():
    m = kv(num_blocks=2)
    m.lookup(0, [1] * 3)
    assert not m.allocate(0, 12)  # needs 3 blocks
    assert m.table(0) == [] and m.num_free() == 2


def test_prefix_hit_needs_exact_tokens_and_leaves_last_token():
    m = kv()
    a = [1, 2, 3, 4, 5, 6, 7, 8]
    m.lookup(0, a)
    m.allocate(0, 8)
    m.commit(0, a)
    assert m.lookup(1, a) == 4  # 2 full blocks cached, but the last token must be recomputed: 1 block
    assert m.lookup(2, a + [9]) == 8
    assert m.lookup(3, [1, 2, 3, 0, 5]) == 0  # first block differs


def test_evictable_blocks_are_reused_lru_and_deepest_first():
    m = kv(num_blocks=4)
    a = list(range(10, 26))  # 4 full blocks
    m.lookup(0, a)
    m.allocate(0, 16)
    m.commit(0, a)
    m.free(0)  # all 4 cached and evictable, same last_access
    assert m.num_free() == 4
    m.lookup(1, [99])
    m.allocate(1, 1)
    # Same access time: deepest block (index 3) is evicted first.
    assert m.table(1) == [3]
    assert m.lookup(2, a + [0]) == 12  # blocks 0..2 still cached
    m.check_invariants()


def test_fork_shares_and_copy_on_write_copies():
    m = kv()
    m.lookup(0, [1, 2, 3, 4, 5, 6])
    m.allocate(0, 6)
    m.fork(0, 1)
    assert m.table(1) == m.table(0)
    assert m.copy_on_write(1, 4) == (1, 2)  # block 1 is shared: copy into the next free block
    assert m.table(1) == [0, 2] and m.table(0) == [0, 1]
    assert m.copy_on_write(1, 5) is None  # now private
    m.free(0)
    m.free(1)
    m.check_invariants()
    assert m.num_free() == 8


def test_prefix_cache_off_never_hits():
    m = kv(prefix_cache=False)
    a = list(range(8))
    m.lookup(0, a)
    m.allocate(0, 8)
    m.commit(0, a)
    assert m.lookup(1, a + [1]) == 0


@settings(max_examples=60, deadline=None)
@given(seed=st.integers(0, 2**31 - 1), blocks=st.integers(2, 24), block_size=st.sampled_from([1, 2, 4, 16]))
def test_random_ops_keep_invariants_and_leak_nothing(seed, blocks, block_size):
    m = KVCacheManager(blocks, block_size, True, DecisionLog())
    replay_kv(generate_kv_ops(seed), m, seed=seed, check=True)
    assert not m.seqs
    assert m.num_free() == blocks


@settings(max_examples=20, deadline=None)
@given(seed=st.integers(0, 2**31 - 1))
def test_kv_decision_log_is_deterministic(seed):
    ops = generate_kv_ops(seed)
    a = replay_kv(ops, KVCacheManager(16, 4, True, DecisionLog()), seed=seed)
    b = replay_kv(ops, KVCacheManager(16, 4, True, DecisionLog()), seed=seed)
    assert a == b and a
