"""Print a plan for one request, without the chat.

    python ask.py "cheap, warm in March, historic but not touristy"
"""

import argparse

from planner.orchestrate import plan, show


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Print a plan for one travel request.")
    parser.add_argument("sentence", nargs="+", help="The travel request.")
    trips, problem = plan(" ".join(parser.parse_args(argv).sentence))
    print(problem or show(trips))


if __name__ == "__main__":
    main()
