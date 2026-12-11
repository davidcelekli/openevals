import pytest

from openevals.trajectory.match import (
    create_async_trajectory_match_evaluator,
    create_trajectory_match_evaluator,
)

TOOL_ARGS_MATCH_MODES = ["exact", "ignore", "subset", "superset"]

WEATHER_CALL = {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}


def _answer(tool_calls=None):
    assistant = {"role": "assistant", "content": "Paris."}
    if tool_calls is not None:
        assistant["tool_calls"] = tool_calls
    return [{"role": "user", "content": "What is the capital of France?"}, assistant]


async def _score(outputs, reference_outputs, *, use_async, **evaluator_kwargs):
    if use_async:
        evaluator = create_async_trajectory_match_evaluator(**evaluator_kwargs)
        result = await evaluator(outputs=outputs, reference_outputs=reference_outputs)
    else:
        evaluator = create_trajectory_match_evaluator(**evaluator_kwargs)
        result = evaluator(outputs=outputs, reference_outputs=reference_outputs)
    return result["score"]


@pytest.mark.parametrize("tool_args_match_mode", TOOL_ARGS_MATCH_MODES)
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_strict_treats_empty_tool_calls_as_no_tool_calls(
    tool_args_match_mode, use_async
):
    kwargs = {
        "trajectory_match_mode": "strict",
        "tool_args_match_mode": tool_args_match_mode,
        "use_async": use_async,
    }

    assert await _score(_answer([]), _answer(), **kwargs) is True
    assert await _score(_answer(), _answer([]), **kwargs) is True


@pytest.mark.parametrize("tool_args_match_mode", TOOL_ARGS_MATCH_MODES)
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_strict_fails_when_only_one_side_calls_a_tool(
    tool_args_match_mode, use_async
):
    kwargs = {
        "trajectory_match_mode": "strict",
        "tool_args_match_mode": tool_args_match_mode,
        "use_async": use_async,
    }

    assert await _score(_answer([]), _answer([WEATHER_CALL]), **kwargs) is False
    assert await _score(_answer([WEATHER_CALL]), _answer([]), **kwargs) is False
    assert await _score(_answer(), _answer([WEATHER_CALL]), **kwargs) is False


# A trajectory with no tool calls is a subset of any trajectory, and any
# trajectory is a superset of one with no tool calls. Those are the only cases
# where an empty side may pass; a missing required call must still fail.
@pytest.mark.parametrize(
    "trajectory_match_mode, output_tool_calls, reference_tool_calls, expected",
    [
        ("superset", [], [WEATHER_CALL], False),
        ("unordered", [], [WEATHER_CALL], False),
        ("subset", [], [WEATHER_CALL], True),
        ("superset", [WEATHER_CALL], [], True),
        ("unordered", [WEATHER_CALL], [], False),
        ("subset", [WEATHER_CALL], [], False),
        ("superset", [], [], True),
        ("unordered", [], [], True),
        ("subset", [], [], True),
    ],
)
@pytest.mark.parametrize("tool_args_match_mode", TOOL_ARGS_MATCH_MODES)
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.asyncio
async def test_empty_tool_calls_pass_only_where_the_mode_allows(
    trajectory_match_mode,
    output_tool_calls,
    reference_tool_calls,
    expected,
    tool_args_match_mode,
    use_async,
):
    score = await _score(
        _answer(output_tool_calls),
        _answer(reference_tool_calls),
        trajectory_match_mode=trajectory_match_mode,
        tool_args_match_mode=tool_args_match_mode,
        use_async=use_async,
    )

    assert score is expected
