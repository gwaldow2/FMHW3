import re

def num_starting_with_v(text: str) -> float:
    words = re.findall(r"[A-Za-z]+", text)
    return sum(1 for w in words if w.lower().startswith("v"))
