"""The five prompts of evalx.py, for reuse."""
P={"code":"Write a Python class implementing an LRU cache with get, put and a TTL per entry. Include docstrings and a few unit tests.",
"story":"Write a short story about a lighthouse keeper who finds a message in a bottle.",
"explain":"Explain how a refrigerator works to a curious ten year old.",
"chat":"My friend keeps cancelling plans at the last minute. How should I bring it up without starting a fight?",
"edit":"Add type hints to this code and return the full file:\n\ndef load(path, sep=','):\n    rows = []\n    with open(path) as f:\n        for line in f:\n            rows.append(line.strip().split(sep))\n    return rows\n\ndef total(rows, col):\n    s = 0\n    for r in rows[1:]:\n        s += float(r[col])\n    return s\n\ndef save(path, rows, sep=','):\n    with open(path, 'w') as f:\n        for r in rows:\n            f.write(sep.join(str(x) for x in r) + '\\n')\n"}
