import pytest

from forge.server.engine_client import check_num_blocks


def test_a_kv_cache_that_fits_is_kept():
    assert check_num_blocks(836, 836, 2.5, speculative=True) == 836
    assert check_num_blocks(1312, 2157, 1.0, speculative=False) == 1312


def test_a_kv_cache_past_the_card_is_refused_with_the_limit():
    with pytest.raises(ValueError, match=r"--num-blocks 1312 does not fit.*draft model.*at most 836 blocks"):
        check_num_blocks(1312, 836, 2.5, speculative=True)


def test_the_message_names_the_draft_only_when_speculating():
    with pytest.raises(ValueError) as e:
        check_num_blocks(3000, 2157, 1.0, speculative=False)
    assert "draft" not in str(e.value)
