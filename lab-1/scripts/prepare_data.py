import argparse
import json

from transformers import AutoTokenizer

from lcmoe.config import load_config
from lcmoe.data import prepare_flores, prepare_part1, prepare_part2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--only", nargs="*", default=["part1", "part2", "flores"])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    tokenizer = AutoTokenizer.from_pretrained(config["model"])
    steps = {"part1": prepare_part1, "part2": prepare_part2, "flores": prepare_flores}
    for name in args.only:
        print(name, json.dumps(steps[name](config, tokenizer), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
