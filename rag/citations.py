import re

_ID = re.compile(r"[a-z0-9][a-z0-9-]*:\d{5}")
_GROUP = re.compile(r"\s*\[([^\[\]]*:\d{5}[^\[\]]*)\]")


def number_citations(text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Replace '[chunk-id | chunk-id]' groups with '[1][2]'.

    Returns (clean text, chunk ids in the order they were numbered).
    Ids the pipeline never retrieved are dropped.
    """
    order: list[str] = []

    def repl(m: re.Match) -> str:
        ids = list(dict.fromkeys(i for i in _ID.findall(m.group(1)) if i in valid_ids))
        for i in ids:
            if i not in order:
                order.append(i)
        return (" " + "".join(f"[{order.index(i) + 1}]" for i in ids)) if ids else ""

    return _GROUP.sub(repl, text).strip(), order
