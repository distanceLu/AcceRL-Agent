from __future__ import annotations

from typing import Any, Mapping


FactKey = tuple[str, tuple[tuple[str, str], ...]]


class TextWorldPotential:
    """Track the FTWP recipe milestones achieved in a single episode."""

    def __init__(self, milestones: dict[FactKey, float]) -> None:
        self._remaining = milestones
        self.value = 0.0

    @classmethod
    def from_infos(cls, infos: Mapping[str, Any]) -> TextWorldPotential | None:
        recipe = infos.get("extra.ingredients")
        if not recipe:
            return None

        inventory = ("I", "I")
        milestones: dict[FactKey, float] = {("in", (("meal", "meal"), inventory)): 0.3}
        for name, cooking, cutting in recipe:
            food = (name, "f")
            milestones[("in", (food, inventory))] = 0.1
            if cooking != "raw":
                milestones[(cooking, (food,))] = 0.2
            if cutting != "uncut":
                milestones[(cutting, (food,))] = 0.2

        potential = cls(milestones)
        potential.update(infos)
        return potential

    def update(self, infos: Mapping[str, Any]) -> float:
        facts = infos.get("facts")
        if facts is None:
            raise ValueError("TextWorld cooking reward shaping requires live game facts.")

        for fact in facts:
            # Recipe descriptors can share predicates with the actual food.
            arguments = tuple((argument.name, argument.type) for argument in fact.arguments)
            self.value += self._remaining.pop((fact.name, arguments), 0.0)
        return self.value


def token_pbrs_reward(
    potential_before: float,
    potential_after: float,
    *,
    gamma_env: float,
    num_tokens: int,
) -> float:
    """Return the action's shaping term for its final trainable token."""
    if not 0.0 < gamma_env <= 1.0 or num_tokens < 1:
        raise ValueError(
            "Action reward shaping requires 0 < gamma_env <= 1 and at least one token."
        )
    return gamma_env * potential_after - potential_before
