"""Incremental detokenizer: UTF-8 hold-back, stop strings across token boundaries, SSE framing."""

from forge.server.streaming import Detokenizer, sse


def byte_decode(ids: list[int]) -> str:
    return bytes(ids).decode("utf-8", errors="replace")


def feed(det: Detokenizer, data: bytes) -> list[str]:
    return [det.add(b) for b in data]


def test_plain_text_streams_token_by_token():
    det = Detokenizer(byte_decode)
    assert feed(det, b"abc") == ["a", "b", "c"]
    assert det.finish() == ""


def test_incomplete_utf8_is_held_back_until_complete():
    det = Detokenizer(byte_decode)
    pieces = feed(det, "é世".encode())  # 2 + 3 bytes
    assert pieces == ["", "é", "", "", "世"]


def test_stop_string_split_across_tokens_is_cut_and_never_sent():
    det = Detokenizer(byte_decode, stop=["END"])
    pieces = feed(det, b"abENxEND tail")
    sent = "".join(pieces)
    assert det.stopped
    assert sent == "abENx" and det.text == "abENx"
    assert det.add(ord("z")) == ""  # nothing after a stop


def test_possible_stop_prefix_is_held_then_released_at_finish():
    det = Detokenizer(byte_decode, stop=["STOP"])
    pieces = feed(det, b"ab ST")
    assert "".join(pieces) == "ab "
    assert not det.stopped
    assert det.finish() == "ST"


def test_earliest_of_several_stop_strings_wins():
    det = Detokenizer(byte_decode, stop=["zz", "y"])
    sent = "".join(feed(det, b"axyzz"))
    assert det.stopped and sent == "ax"


def test_sse_framing():
    assert sse({"a": 1}) == 'data: {"a":1}\n\n'
    assert sse("[DONE]") == "data: [DONE]\n\n"
