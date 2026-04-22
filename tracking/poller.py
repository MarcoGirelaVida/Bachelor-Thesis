"""
tracking/poller.py
==================
Background MLflow metric logger that polls nnUNet's output folder.

Design
------
Uses a plain function as the thread target rather than subclassing
``threading.Thread``. This pattern is easier to test (the function is
directly callable), shorter, and avoids the stale ``run()`` override
convention.

The poller uses ``MlflowClient.log_batch()`` directly rather than opening
a nested ``mlflow.start_run()`` context from the background thread.
Opening a new run context from a non-main thread while the main thread
already has a run active creates an unintended child run in MLflow.
The client API is thread-safe and avoids this entirely.

Notifications are sent at fixed 10% epoch milestones (epochs 0, 100, 200,
..., 900 for a 1000-epoch run).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path

from tracking.config import NNUNET_NUM_EPOCHS, CLASS_NAMES
from tracking.nnunet import EpochMetrics, read_training_log

log = logging.getLogger(__name__)

_POLL_INTERVAL_SEC: int = 30


def start_poller(
    run_id: str,
    output_folder: Path,
    stop_event: threading.Event,
    *,
    notifier=None,
    total_epochs: int = NNUNET_NUM_EPOCHS,
) -> threading.Thread:
    """
    Start the background polling thread and return it.

    The caller is responsible for setting ``stop_event`` when training ends
    and calling ``thread.join()``.

    Parameters
    ----------
    run_id : str
        Active MLflow run ID. Used to log metrics via the client API.
    output_folder : Path
        nnUNet checkpoint folder to watch (contains ``debug.json``).
    stop_event : threading.Event
        Signals the polling loop to exit cleanly.
    notifier : Notifier | None
        Optional Telegram notifier for progress messages.
    total_epochs : int
        Total number of epochs (used for progress notifications).
    """
    thread = threading.Thread(
        target=_poll_loop,
        args=(run_id, output_folder, stop_event),
        kwargs={"notifier": notifier, "total_epochs": total_epochs},
        daemon=True,
        name="MLflowPoller",
    )
    thread.start()
    log.info(f"MLflow poller started — watching {output_folder / 'debug.json'}")
    return thread


def _poll_loop(
    run_id: str,
    output_folder: Path,
    stop_event: threading.Event,
    *,
    notifier=None,
    total_epochs: int = NNUNET_NUM_EPOCHS,
) -> None:
    """Polling loop — runs in a background daemon thread."""
    import time
    from mlflow import MlflowClient
    from mlflow.entities import Metric

    client = MlflowClient()
    last_logged_epoch: int = -1
    notify_at: set[int] = set(range(0, total_epochs, max(1, total_epochs // 10)))

    while not stop_event.is_set():
        try:
            all_epochs = read_training_log(output_folder)
            new_epochs = [e for e in all_epochs if e.epoch > last_logged_epoch]

            if new_epochs:
                # Batch all new metrics in a single API call per epoch
                ts = int(time.time() * 1000)
                batch: list[Metric] = []
                for ep in new_epochs:
                    for key, value in ep.as_mlflow_metrics().items():
                        batch.append(Metric(key=key, value=value, timestamp=ts, step=ep.epoch))

                client.log_batch(run_id, metrics=batch)
                last_logged_epoch = new_epochs[-1].epoch
                log.debug(f"Logged epochs {new_epochs[0].epoch}–{last_logged_epoch} to MLflow.")

                # Telegram progress notification at 10% milestones
                latest = new_epochs[-1]
                if notifier and latest.epoch in notify_at:
                    _notify_progress(notifier, latest, total_epochs)
                    notify_at.discard(latest.epoch)

        except Exception as exc:
            # Never let a tracking failure propagate into training.
            log.warning(f"Poller error (non-fatal): {exc}")

        stop_event.wait(_POLL_INTERVAL_SEC)

    log.info("MLflow poller stopped.")


def _notify_progress(notifier, ep: EpochMetrics, total_epochs: int) -> None:
    """Send a Telegram progress update, swallowing all exceptions."""
    try:
        notifier.send_progress_message(
            epoch=ep.epoch,
            total_epochs=total_epochs,
            train_loss=ep.train_loss,
            val_loss=ep.val_loss,
            val_metrics={
                f"dice_class_{cls_idx}": ep.dice_per_class.get(cls_name, float("nan"))
                for cls_idx, cls_name in CLASS_NAMES.items()
            },
        )
    except Exception as exc:
        log.warning(f"Telegram progress notification failed: {exc}")
