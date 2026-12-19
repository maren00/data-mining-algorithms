"""Synthetic short messages with planted near-duplicates."""

from __future__ import annotations

import random

_SUBJECTS = ["the city council", "a local school", "the train company", "our weather service",
             "the public library", "a group of volunteers", "the football club", "the main hospital"]
_VERBS = ["announces", "cancels", "postpones", "reviews", "publishes", "extends", "presents", "opens"]
_OBJECTS = ["the summer timetable", "a new opening schedule", "the annual street market",
            "its plan for green spaces", "the free evening concerts", "a map of cycling routes",
            "the winter maintenance work", "an online booking system"]
_ENDINGS = ["after months of discussion with residents", "because of heavy rain in the area",
            "starting on the first monday of june", "with extra staff during the weekend",
            "and asks everyone to share the news", "until further notice for all visitors",
            "in response to hundreds of requests", "for the third year in a row"]
_EXTRAS = ["please", "today", "finally", "update", "important", "really", "everyone", "now"]


def make_messages(
    num_originals: int = 150, copies: int = 3, seed: int = 0
) -> tuple[list[str], list[int]]:
    """Create messages and the group each one belongs to.

    Every original comes with `copies` variants: copies are reposted, get a
    link or different punctuation, and may have words inserted or removed.
    """
    rng = random.Random(seed)
    messages, groups = [], []
    for group in range(num_originals):
        parts = [rng.choice(p) for p in (_SUBJECTS, _VERBS, _OBJECTS, _ENDINGS)]
        words = " ".join(parts + rng.sample(_EXTRAS, 2)).split()
        messages.append(" ".join(words).capitalize() + ".")
        groups.append(group)
        for _ in range(copies):
            variant = list(words)
            for _ in range(rng.randrange(4)):
                if rng.random() < 0.5:
                    variant.pop(rng.randrange(len(variant)))
                else:
                    variant.insert(rng.randrange(len(variant) + 1), rng.choice(_EXTRAS))
            text = " ".join(variant)
            messages.append(rng.choice(["RT " + text, text.upper() + "!!", text + " https://example.org/x"]))
            groups.append(group)
    return messages, groups
