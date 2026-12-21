from typing import Any

from inspect_ai.model import ChatMessageUser
from inspect_ai.solver import Generate, Solver, TaskState, solver


@solver
def generate_turns(category_sampling_params: dict[str, dict[str, Any]] | None = None) -> Solver:
    """Answer each remaining user turn of `state.metadata["item"]` in order (MT-Bench).

    `category_sampling_params` overrides the task's generate config per question category.
    """

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        item = state.metadata["item"]
        config = (category_sampling_params or {}).get(item["category"], {})
        state = await generate(state, **config)
        for prompt in item["prompt"][len(item["response"]) + 1 :]:
            state.messages.append(ChatMessageUser(content=prompt))
            state = await generate(state, **config)
        return state

    return solve
