from bisect import bisect_left
from collections import Counter
from itertools import pairwise

from .datasets import WORD
from .model import stage_tokenizer


def inspect(workspace, text, staged):
    after = stage_tokenizer(workspace.tokenizer, staged) if staged else workspace.tokenizer

    def tokenize(tokenizer):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = encoded["input_ids"]
        pieces = tokenizer.convert_ids_to_tokens(ids)
        return {
            "count": len(ids),
            "tokens": [
                {"id": token_id, "piece": piece, "start": start, "end": end,
                 "added": token_id >= workspace.base_size}
                for token_id, piece, (start, end) in zip(ids, pieces, encoded["offset_mapping"], strict=True)
            ],
        }

    original, modified = tokenize(workspace.original_tokenizer), tokenize(after)

    def overlapping(tokens, starts, start, end):
        left = bisect_left(starts, start)
        count = sum(item["end"] > start for item in tokens[left:bisect_left(starts, end)])
        while left > 0 and tokens[left - 1]["end"] > start:
            left -= 1
            count += 1
        return count

    original_starts = [token["start"] for token in original["tokens"]]
    modified_starts = [token["start"] for token in modified["tokens"]]
    fragments = []
    for match in WORD.finditer(text):
        start, end = match.span()
        seen = overlapping(original["tokens"], original_starts, start, end)
        if seen > 1:
            fragments.append({
                "term": match.group(), "start": start, "end": end, "original": seen,
                "modified": overlapping(modified["tokens"], modified_starts, start, end),
            })
    delta = original["count"] - modified["count"]
    return {
        "original": original, "modified": modified, "fragments": fragments,
        "saved": delta, "reduction": 100 * delta / max(1, original["count"]),
    }


def observed_terms(records):
    counts = Counter()
    for record in records:
        matches = list(WORD.finditer(record))
        counts.update(match.group() for match in matches if 4 <= len(match.group()) <= 80)
        counts.update(
            record[first.start():second.end()]
            for first, second in pairwise(matches)
            if record[first.end():second.start()] == " "
            and 10 <= second.end() - first.start() <= 80
        )
    return counts
