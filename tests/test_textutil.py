from ablagent.textutil import extract_answer_region, normalize_finish_reason, strip_think


def test_extract_answer_region_strips_think_blocks():
    answer, reasoning = extract_answer_region(
        "<think>first</think>\nvisible\n<think>second</think>\nend"
    )
    assert "visible" in answer and answer.endswith("end")
    assert "first" in reasoning and "second" in reasoning
    assert strip_think("<think>hidden</think>42") == "42"


def test_extract_answer_region_unclosed_think():
    answer, reasoning = extract_answer_region("lead\n<think>still thinking")
    assert answer == "lead"
    assert "still thinking" in reasoning


def test_normalize_finish_reason_aliases():
    for reason in ("eos", "EOS", "end_of_turn", "end_turn", "stop_sequence"):
        assert normalize_finish_reason(reason) == "stop"
    assert normalize_finish_reason("length") == "length"
    assert normalize_finish_reason("max_tokens") == "length"
    assert normalize_finish_reason("content_filter") == "content_filter"
    assert normalize_finish_reason(None) is None
