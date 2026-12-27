"""Plot nanoGPT logs with rows of the form 'step train|val|hella value'."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

# run:
# python3 plot_losses.py log/log.txt
# to reproduce play.ipynb's plot, run:
# python3 plot_losses.py log124M_40B/log.txt --loss-top 4

# Baselines from the notebook. Only the 124M checkpoint has a supplied loss.
GPT2_LOSS = {"124M": 3.2924}
GPT2_HELLA = {"124M": 0.294463, "350M": 0.375224, "774M": 0.431986, "1558M": 0.488946}
GPT3_HELLA = {"124M": 0.337, "350M": 0.436, "774M": 0.510, "1558M": 0.547}


def read_log(path):
    """Keep the last value for each step, then sort each series by step."""
    streams = {"train": {}, "val": {}, "hella": {}}
    with path.open(encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                step, stream, value = line.split()
                if stream in streams:
                    streams[stream][int(step)] = float(value)
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: expected 'step metric value'") from exc

    if not streams["train"] and not streams["val"]:
        raise ValueError(f"No train or val loss found in {path}")

    return {name: tuple(zip(*sorted(data.items()))) for name, data in streams.items() if data}


def plot_metrics(streams, size, loss_top=None):
    """Add the HellaSwag panel only when the log contains evaluations."""
    has_hella = "hella" in streams
    panels = 2 if has_hella else 1
    fig = plt.figure(figsize=(8 * panels, 6), constrained_layout=True)
    ax = fig.add_subplot(1, panels, 1)

    for name, label in [("train", "Train"), ("val", "Validation")]:
        if name in streams:
            steps, losses = streams[name]
            marker = "o" if len(steps) == 1 else None
            ax.plot(steps, losses, marker=marker, label=f"nanoGPT ({size}) {name} loss")
            print(f"Min {label} Loss:", min(losses))

    if size in GPT2_LOSS:
        ax.axhline(GPT2_LOSS[size], color="r", linestyle="--",
                   label=f"OpenAI GPT-2 ({size}) checkpoint val loss")
    ax.set(title="Loss", xlabel="Steps", ylabel="Loss", yscale="log")
    if loss_top is not None:
        ax.set_ylim(top=loss_top)
    ax.legend()

    if has_hella:
        ax = fig.add_subplot(1, panels, 2)
        steps, scores = streams["hella"]
        ax.plot(steps, scores, marker="o" if len(steps) == 1 else None,
                label=f"nanoGPT ({size})")
        ax.axhline(GPT2_HELLA[size], color="r", linestyle="--",
                   label=f"OpenAI GPT-2 ({size}) checkpoint")
        ax.axhline(GPT3_HELLA[size], color="g", linestyle="--",
                   label=f"OpenAI GPT-3 ({size}) checkpoint")
        ax.set(title="HellaSwag eval", xlabel="Steps", ylabel="Accuracy")
        ax.legend()
        print("Max HellaSwag eval:", max(scores))

    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logfile", nargs="?", type=Path, default=Path("log124M_40B/log.txt"),
                        help="Path to the log file (default: log124M_40B/log.txt)")
    parser.add_argument("--size", choices=GPT2_HELLA, default="124M", help="Model size for baselines")
    parser.add_argument("--loss-top", type=float, help="Upper loss limit (use 4 for the notebook view)")
    parser.add_argument("--output", type=Path, help="Image path (default: losses.png beside the log)")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a plot window")
    args = parser.parse_args()

    output = args.output or args.logfile.with_name("losses.png")
    try:
        streams = read_log(args.logfile)
        fig = plot_metrics(streams, args.size, args.loss_top)
        fig.savefig(output, dpi=150)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Saved plot to {output}")
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
