"""Append per-epoch training records of segmentation and regression heads to a JSON Lines file.

Each line carries the run identity (``run_id`` plus result-row fields such as ``config_hash``)
so curves join to their result row. Epoch lines stream during training, so a failed run keeps
the epochs it completed; a final ``selected`` line marks a completed fit.
"""

import json
import uuid
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from geo_eval_harness.segmentation_task import EpochRecord


@dataclass(frozen=True)
class EpochMetricsWriter:
    """Append epoch and selection events for one segmentation fit.

    Attributes:
        path: JSON Lines file; parent directories are created and existing lines are kept.
        identity: Fields repeated on every line, such as dataset, model name, and config hash.
        run_id: Unique per fit, so repeated runs of one configuration stay distinguishable.
    """

    path: Path
    identity: Mapping[str, object]
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def __post_init__(self) -> None:
        """Create the output directory before training starts."""
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def epoch(self, record: "EpochRecord") -> None:
        """Append one completed epoch."""
        self._write("epoch", asdict(record))

    def head_epoch(
        self, epoch: int, *, train_loss: float, val_metric: str, val_value: float, lr: float
    ) -> None:
        """Append one completed epoch of a head trained on stored embeddings.

        Args:
            epoch: Epoch number, starting from one.
            train_loss: Sample-weighted mean training loss of the epoch.
            val_metric: Record key of the validation score, such as ``val_miou`` or
                ``val_rmse``.
            val_value: The validation score after the epoch.
            lr: Learning rate used during the epoch.
        """
        self._write(
            "epoch", {"epoch": epoch, "train_loss": train_loss, val_metric: val_value, "lr": lr}
        )

    def selected(
        self,
        best_epoch: int | None,
        best_value: float | None,
        *,
        val_metric: str = "val_miou",
        lr: float | None = None,
        weight_decay: float | None = None,
    ) -> None:
        """Append the epoch restored for test evaluation and the probe's lr and weight decay.

        ``best_value`` is the validation score ``val_metric`` of that epoch, recorded as
        ``best_<val_metric>``.
        """
        self._write(
            "selected",
            {
                "best_epoch": best_epoch,
                f"best_{val_metric}": best_value,
                "lr": lr,
                "weight_decay": weight_decay,
            },
        )

    def _write(self, event: str, payload: Mapping[str, object]) -> None:
        """Append one line and flush it immediately."""
        line = {
            "event": event,
            "run_id": self.run_id,
            "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
            **self.identity,
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line) + "\n")
