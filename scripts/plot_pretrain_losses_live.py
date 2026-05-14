#!/usr/bin/env python3
import argparse
import json
import os
import time
from dataclasses import dataclass, field


@dataclass
class MetricBuffer:
    steps: list[int] = field(default_factory=list)
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)

    def append(self, step: int, train: float, val: float) -> None:
        self.steps.append(step)
        self.train_loss.append(train)
        self.val_loss.append(val)

    def trim_to_window(self, window: int | None) -> None:
        if window is None or window <= 0:
            return
        if len(self.steps) <= window:
            return
        self.steps = self.steps[-window:]
        self.train_loss = self.train_loss[-window:]
        self.val_loss = self.val_loss[-window:]


class JsonlTailReader:
    def __init__(self, path: str):
        self.path = path
        self.offset = 0

    def _reset_if_truncated(self) -> None:
        try:
            file_size = os.path.getsize(self.path)
        except FileNotFoundError:
            self.offset = 0
            return
        if file_size < self.offset:
            self.offset = 0

    def read_new_records(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []

        self._reset_if_truncated()
        records: list[dict] = []
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(self.offset)
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                records.append(rec)
            self.offset = f.tell()
        return records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live-plot train/val loss from a JSONL metrics file."
    )
    parser.add_argument(
        "--log-file",
        default="outputs/logs/pretrain/metrics.jsonl",
        help="Path to JSONL metrics file (default: outputs/logs/pretrain/metrics.jsonl)",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=0,
        help="Plot only the last N points (0 means all points).",
    )
    parser.add_argument(
        "--save-path",
        default="",
        help="Optional path to save a PNG snapshot each refresh.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without a GUI window; requires --save-path to persist plots.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    window = args.window if args.window > 0 else None

    if args.headless and not args.save_path:
        raise ValueError("--headless requires --save-path so output can be tracked.")

    # Import matplotlib lazily so help/arg parsing works without it.
    if args.headless or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
        import matplotlib

        matplotlib.use("Agg")

    import matplotlib.pyplot as plt

    buffer = MetricBuffer()
    tail = JsonlTailReader(args.log_file)

    fig, ax = plt.subplots(figsize=(10, 5))
    train_line, = ax.plot([], [], label="train_loss", linewidth=2)
    val_line, = ax.plot([], [], label="val_loss", linewidth=2)
    title_obj = ax.set_title("Pretrain Loss (live)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.25)
    ax.legend()

    def refresh_plot() -> bool:
        updated = False
        for rec in tail.read_new_records():
            if not {"step", "train_loss", "val_loss"}.issubset(rec.keys()):
                continue
            try:
                step = int(rec["step"])
                train = float(rec["train_loss"])
                val = float(rec["val_loss"])
            except (TypeError, ValueError):
                continue
            buffer.append(step, train, val)
            updated = True

        if not buffer.steps:
            return False

        buffer.trim_to_window(window)
        train_line.set_data(buffer.steps, buffer.train_loss)
        val_line.set_data(buffer.steps, buffer.val_loss)

        ax.relim()
        ax.autoscale_view()

        title_obj.set_text(
            (
                "Pretrain Loss (live) | "
                f"step={buffer.steps[-1]} "
                f"train={buffer.train_loss[-1]:.4f} "
                f"val={buffer.val_loss[-1]:.4f}"
            )
        )
        return updated

    def maybe_save_snapshot() -> None:
        if not args.save_path:
            return
        save_dir = os.path.dirname(args.save_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        fig.savefig(args.save_path, dpi=150, bbox_inches="tight")

    if args.headless or plt.get_backend().lower() == "agg":
        print(f"Watching: {args.log_file}")
        if args.save_path:
            print(f"Saving snapshots to: {args.save_path}")
        else:
            print("Headless mode without --save-path; no image files will be written.")

        while True:
            changed = refresh_plot()
            if changed:
                maybe_save_snapshot()
                print(
                    "latest "
                    f"step={buffer.steps[-1]} "
                    f"train_loss={buffer.train_loss[-1]:.6f} "
                    f"val_loss={buffer.val_loss[-1]:.6f}"
                )
            time.sleep(args.interval)
    else:
        # Prime once so existing points appear immediately.
        refresh_plot()
        maybe_save_snapshot()

        timer = fig.canvas.new_timer(interval=max(int(args.interval * 1000), 200))

        def _on_timer() -> None:
            changed = refresh_plot()
            if changed:
                maybe_save_snapshot()
                fig.canvas.draw_idle()

        timer.add_callback(_on_timer)
        timer.start()
        plt.show()


if __name__ == "__main__":
    main()