"""Run Training → Evaluation → Apply, or a single stage."""

from src.config import resolve


def main():
    cfg = resolve()
    from src.pipeline import run

    run(cfg)


if __name__ == "__main__":
    main()
