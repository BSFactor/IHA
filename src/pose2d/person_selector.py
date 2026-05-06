from __future__ import annotations

from typing import Iterable

from .schemas import PersonPose


def select_main_person(candidates: Iterable[PersonPose]) -> PersonPose | None:
    people = list(candidates)
    if not people:
        return None
    return max(people, key=lambda person: person.average_confidence * person.area)

