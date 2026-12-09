# Copyright IBM Corp. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests: react() must not mutate the caller's tools list."""

from unittest.mock import Mock

import pytest

from mellea.backends.model_options import ModelOption
from mellea.backends.tools import MelleaTool
from mellea.stdlib.context import ChatContext
from mellea.stdlib.frameworks.react import react


def _make_named_tool(name: str) -> MelleaTool:
    def _fn() -> str:
        return name

    return MelleaTool.from_callable(_fn, name=name)


@pytest.mark.asyncio
async def test_react_does_not_mutate_caller_tools_on_raise():
    """Merging model_options tools must not append to the caller's list."""
    caller_tools = [_make_named_tool("f1")]
    mo_tools = [_make_named_tool("f2")]
    snapshot = list(caller_tools)

    with pytest.raises(RuntimeError, match="could not complete react loop"):
        await react(
            goal="g",
            context=ChatContext(),
            backend=Mock(),
            tools=caller_tools,
            model_options={ModelOption.TOOLS: mo_tools},
            loop_budget=0,
        )

    assert caller_tools == snapshot
    assert [t.name for t in caller_tools] == ["f1"]


@pytest.mark.asyncio
async def test_react_does_not_grow_caller_tools_on_repeated_calls():
    """Repeated react() calls with the same list must not accumulate mo_tools."""
    caller_tools = [_make_named_tool("f1")]
    mo_tools = [_make_named_tool("f2")]

    for _ in range(3):
        with pytest.raises(RuntimeError, match="could not complete react loop"):
            await react(
                goal="g",
                context=ChatContext(),
                backend=Mock(),
                tools=caller_tools,
                model_options={ModelOption.TOOLS: mo_tools},
                loop_budget=0,
            )

    assert len(caller_tools) == 1
    assert caller_tools[0].name == "f1"


@pytest.mark.asyncio
async def test_react_does_not_mutate_caller_tools_when_tools_is_none():
    """model_options merge with tools=None must not affect a later caller list."""
    mo_tools = [_make_named_tool("from_mo")]
    caller_tools = [_make_named_tool("explicit")]

    with pytest.raises(RuntimeError, match="could not complete react loop"):
        await react(
            goal="g",
            context=ChatContext(),
            backend=Mock(),
            tools=None,
            model_options={ModelOption.TOOLS: mo_tools},
            loop_budget=0,
        )

    snapshot = list(caller_tools)
    with pytest.raises(RuntimeError, match="could not complete react loop"):
        await react(
            goal="g",
            context=ChatContext(),
            backend=Mock(),
            tools=caller_tools,
            model_options={ModelOption.TOOLS: mo_tools},
            loop_budget=0,
        )

    assert caller_tools == snapshot
