"""Recreate only the synthetic matched checkpoints, using the locked head runner."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit4 import OUT, PRIOR, RUN, dump, read, rows, sha, validate
from matched4 import core, one


def main():
    validate()
    previous = rows(PRIOR / "confirmation_anatomies.csv")
    c = core()
    for i in range(20):
        name = f"V{700 + i}"
        path = RUN / (name + ".json")
        if not path.exists():
            head = one(c, i, {r["arm"]: r for r in previous if r["anatomy"] == name})
            head["lock"] = sha(OUT / "lock.json")
            dump(path, head)
        assert read(path)["lock"] == sha(OUT / "lock.json")
        print(name, flush=True)


if __name__ == "__main__":
    main()
