"""Part 2, task 1: build every split with its option lists (data/part2/*.jsonl) and check the protocol."""

from dlmdec import p2_data
from dlmdec.common import load_config


def main():
    c = load_config()["part2"]
    s = p2_data.build(c["seed"], c["val_frac"])
    held = set(p2_data.HELD_OUT)
    train = p2_data.load("train")
    leaks = [r["id"] for r in train if held & set(r["options"])]
    assert not leaks, f"held-out intent names appear as options of training items: {leaks[:5]}"
    test_ids = {r["context"] for r in p2_data.load("test_banking")}
    overlap = sum(r["context"] in test_ids for r in train if r["source"] == "banking")
    print(s)
    print("held-out names in training options: 0; BANKING77 train texts identical to a test text:", overlap)


if __name__ == "__main__":
    main()
