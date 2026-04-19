"""
Telegram notifier for HPC training jobs.

Design
------
* One Telegram Forum Topic per **MLflow experiment** (not per run).
  The thread_id is stored as an MLflow experiment tag ("telegram.thread_id"),
  so it persists across sessions and machines without any extra file.

* The class is fully decoupled from the Trainer — it only reads the summary
  dicts passed to its public methods.

* All public methods silently swallow exceptions. A Telegram outage or network
  hiccup will never interrupt training; it just prints a warning.

Usage
-----
Instantiate in ``scripts/train.py`` when ``--notify`` is passed, then hand the
instance to the Trainer::

    notifier = Notifier(
        experiment_name="pancreas_specialist",
        run_name="run_20260419_v1",
        config_path="configs/bot_config.json",
        mlflow_client=client,
        mlflow_experiment_id=experiment.experiment_id,
    )
    trainer = Trainer(..., notifier=notifier)

Configuration
-------------
``configs/bot_config.json`` (gitignored) must contain::

    {
        "TOKEN": "<bot-token>",
        "CHAT_ID": "<supergroup-chat-id>"
    }

Copy ``configs/bot_config.json.template`` and fill in your credentials.
"""

import json
import logging
import math
from datetime import datetime
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

# ── Label map ────────────────────────────────────────────────────────────────
# Maps class index → display label used in Telegram messages.
# Matches the dataset label ordering (background excluded from notifications).
CLASS_LABELS: dict[int, str] = {
    1: "🟢 Pancreas",
    2: "🟣 Tumor",
    3: "🔴 Arteries",
    4: "🔵 Veins",
}


class Notifier:
    """
    Telegram notifier for deep-learning training jobs.

    Parameters
    ----------
    experiment_name : str
        Name of the MLflow experiment. Used as the Telegram Forum Topic name
        (one topic per experiment, shared across all runs).
    run_name : str
        Specific run identifier shown in every Telegram message.
    config_path : str or Path, optional
        Path to ``bot_config.json`` containing TOKEN and CHAT_ID.
        Defaults to ``"configs/bot_config.json"``.
    mlflow_client : mlflow.MlflowClient, optional
        An instantiated MLflow client used to persist the Telegram thread_id
        as an experiment tag. If None, a new forum topic is created every
        time (topic IDs won't be reused across sessions).
    mlflow_experiment_id : str, optional
        The MLflow experiment ID corresponding to ``experiment_name``.
        Required for topic-ID persistence via MLflow tags.
    """

    def __init__(
        self,
        experiment_name: str,
        run_name: str,
        config_path: str | Path = "configs/bot_config.json",
        mlflow_client=None,
        mlflow_experiment_id: str | None = None,
    ) -> None:
        self.experiment_name = experiment_name
        self.run_name = run_name
        self._mlflow_client = mlflow_client
        self._mlflow_experiment_id = mlflow_experiment_id

        self._load_config(config_path)
        self._base_url = f"https://api.telegram.org/bot{self._token}"
        self._topic_id: int | None = self._get_or_create_topic(experiment_name)

    # ── Initialisation helpers ────────────────────────────────────────────────

    def _load_config(self, config_path: str | Path) -> None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(
                f"Telegram bot config not found at '{path}'. "
                "Copy configs/bot_config.json.template → configs/bot_config.json "
                "and fill in your credentials."
            )
        with open(path) as f:
            cfg = json.load(f)

        self._token = cfg.get("TOKEN", "").strip()
        self._chat_id = cfg.get("CHAT_ID", "").strip()

        if not self._token or not self._chat_id:
            raise ValueError(
                "bot_config.json must contain non-empty 'TOKEN' and 'CHAT_ID' fields."
            )

    def _get_or_create_topic(self, experiment_name: str) -> int | None:
        """
        Look up the Telegram thread_id for *experiment_name*.

        Priority:
        1. MLflow experiment tag ``telegram.thread_id`` (avoids duplicate topics).
        2. Create a new Telegram Forum Topic and store the ID in MLflow.

        If MLflow is not available, creates a new topic every time and returns
        its thread_id without persisting it.
        """
        # 1. Try MLflow first
        if self._mlflow_client and self._mlflow_experiment_id:
            try:
                exp = self._mlflow_client.get_experiment(self._mlflow_experiment_id)
                stored = exp.tags.get("telegram.thread_id")
                if stored:
                    logger.info(
                        f"Reusing existing Telegram topic (thread_id={stored}) "
                        f"for experiment '{experiment_name}'."
                    )
                    return int(stored)
            except Exception as exc:
                logger.warning(f"Could not query MLflow experiment tags: {exc}")

        # 2. Create a new forum topic
        thread_id = self._create_topic(experiment_name)

        # 3. Persist in MLflow so future runs reuse it
        if thread_id and self._mlflow_client and self._mlflow_experiment_id:
            try:
                self._mlflow_client.set_experiment_tag(
                    self._mlflow_experiment_id,
                    "telegram.thread_id",
                    str(thread_id),
                )
                logger.info(
                    f"Saved Telegram thread_id={thread_id} to MLflow experiment tag."
                )
            except Exception as exc:
                logger.warning(f"Could not save topic ID to MLflow: {exc}")

        return thread_id

    def _create_topic(self, topic_name: str) -> int | None:
        """Create a Telegram Supergroup Forum Topic and return its thread_id."""
        try:
            resp = requests.post(
                f"{self._base_url}/createForumTopic",
                json={"chat_id": self._chat_id, "name": topic_name},
                timeout=10,
            )
            if resp.status_code == 200:
                thread_id: int = resp.json()["result"]["message_thread_id"]
                logger.info(
                    f"Created Telegram topic '{topic_name}' (thread_id={thread_id})."
                )
                return thread_id
            else:
                # If it fails because the chat is not a forum, we just log it
                # and return None, the _send method will handle it.
                logger.info(
                    f"Telegram topic creation skipped for '{topic_name}' (Chat might not be a Forum). "
                    "Falling back to regular messages."
                )
                return None
        except Exception as exc:
            logger.warning(f"Telegram topic creation error: {exc}")
            return None

    # ── Formatting helpers ────────────────────────────────────────────────────

    @staticmethod
    def _esc(text: object) -> str:
        """Escape special characters for Telegram MarkdownV2."""
        escape_chars = r"_*[]()~`>#+-=|{}.!\\"
        return "".join(f"\\{c}" if c in escape_chars else c for c in str(text))

    @staticmethod
    def _progress_bar(current: int, total: int, length: int = 10) -> str:
        """Return a Unicode block progress bar with percentage."""
        filled = int((current / total) * length)
        bar = "█" * filled + "░" * (length - filled)
        return f"{bar} {current / total * 100:.0f}%"

    @staticmethod
    def _fmt_dice(metrics: dict, cls_idx: int) -> str:
        """Return a display string for a per-class Dice score (handles NaN)."""
        val = metrics.get(f"dice_class_{cls_idx}", float("nan"))
        return "N/A" if (isinstance(val, float) and math.isnan(val)) else f"{val:.4f}"

    def _class_dice_lines(self, metrics: dict) -> str:
        """Format all non-background class Dice scores as indented bullet lines."""
        esc = self._esc
        lines = ""
        for cls_idx, label in CLASS_LABELS.items():
            lines += f"      {label}: `{esc(self._fmt_dice(metrics, cls_idx))}`\n"
        return lines

    # ── Core send ────────────────────────────────────────────────────────────

    def _send(self, message: str) -> None:
        """
        Post a MarkdownV2 message to this experiment's Telegram topic (if available)
        or directly to the chat.

        Silently swallows all exceptions — a Telegram failure must never
        propagate into the training loop.
        """
        try:
            payload = {
                "chat_id": self._chat_id,
                "text": message,
                "parse_mode": "MarkdownV2",
            }
            if self._topic_id is not None:
                payload["message_thread_id"] = self._topic_id
                
            resp = requests.post(
                f"{self._base_url}/sendMessage",
                json=payload,
                timeout=10,
            )
            if resp.status_code != 200:
                logger.warning(f"Telegram sendMessage failed: {resp.text}")
        except Exception as exc:
            logger.warning(
                f"Telegram notification error (training continues unaffected): {exc}"
            )

    # ── Public API ───────────────────────────────────────────────────────────

    def send_start_message(self, summary: dict) -> None:
        """
        Send a training-started notification.

        Parameters
        ----------
        summary : dict
            Keys: ``experiment``, ``description``, ``config``, ``model_type``,
            ``epochs``, ``batch_size``, ``learning_rate``, ``loss_function``,
            ``start_time``.
        """
        esc = self._esc
        msg = (
            f"🚀 *TRAINING STARTED* 🚀\n"
            f"📌 *Run:* `{esc(self.run_name)}`\n"
            f"🧪 *Experiment:* `{esc(self.experiment_name)}`\n"
            f"📝 *Description:* `{esc(summary.get('description', 'N/A'))}`\n"
            f"⚙️ *Config:* `{esc(summary.get('config', 'N/A'))}`\n"
            f"   🔹 *Model:* `{esc(summary.get('model_type', 'N/A'))}`\n"
            f"   🔹 *Epochs:* `{esc(summary.get('epochs', 'N/A'))}`\n"
            f"   🔹 *Batch Size:* `{esc(summary.get('batch_size', 'N/A'))}`\n"
            f"   🔹 *LR:* `{esc(summary.get('learning_rate', 'N/A'))}`\n"
            f"   🔹 *Loss:* `{esc(summary.get('loss_function', 'N/A'))}`\n"
            f"📅 *Started:* `{esc(summary.get('start_time', 'N/A'))}`\n"
        )
        self._send(msg)

    def send_progress_message(
        self,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float,
        val_metrics: dict,
    ) -> None:
        """
        Send a mid-training progress update.

        Parameters
        ----------
        epoch : int
            Current epoch (1-indexed).
        total_epochs : int
            Total number of epochs.
        train_loss : float
            Training loss for this epoch.
        val_loss : float
            Validation loss for this epoch.
        val_metrics : dict
            Dict produced by ``SegmentationMetricsAccumulator.aggregate()``.
        """
        esc = self._esc
        bar = self._progress_bar(epoch, total_epochs)
        msg = (
            f"📢 *PROGRESS UPDATE* 📢\n"
            f"📌 *Run:* `{esc(self.run_name)}`\n"
            f"📊 {bar} \\[`{epoch}/{total_epochs}`\\]\n\n"
            f"📉 *Loss:* `{esc(f'{train_loss:.4f}')}` \\(Train\\)"
            f" \\| `{esc(f'{val_loss:.4f}')}` \\(Val\\)\n"
            f"🎯 *Val Dice \\(per class\\):*\n"
            f"{self._class_dice_lines(val_metrics)}"
        )
        self._send(msg)

    def send_end_message(self, summary: dict) -> None:
        """
        Send a training-complete notification.

        Parameters
        ----------
        summary : dict
            Keys: ``epochs``, ``completed_epochs``, ``training_time`` (seconds),
            ``val_loss``, ``best_model`` (dict with ``epoch``, ``loss``,
            ``metrics``).
        """
        esc = self._esc
        total_secs = summary.get("training_time", 0)
        h, rem = divmod(int(total_secs), 3600)
        m, s = divmod(rem, 60)
        duration = f"{h:02d}:{m:02d}:{s:02d}"

        completed = summary.get("completed_epochs", summary.get("epochs", "?"))
        total_epochs = summary.get("epochs", "?")
        early_stop_tag = (
            " \\(EARLY STOPPED\\)"
            if isinstance(completed, int)
            and isinstance(total_epochs, int)
            and completed < total_epochs
            else ""
        )

        best = summary.get("best_model", {})
        best_metrics = best.get("metrics", {})

        val_loss_str = esc(f"{summary.get('val_loss', 0):.4f}")
        best_loss_str = esc(f"{best.get('loss', 0):.4f}")
        best_epoch = best.get('epoch', '?')

        msg = (
            f"✅ *TRAINING COMPLETED*{early_stop_tag} ✅\n"
            f"📌 *Run:* `{esc(self.run_name)}`\n"
            f"⏳ *Duration:* `{esc(duration)}`\n"
            f"🏁 *Epochs:* `{completed}/{total_epochs}`\n"
            f"📉 *Final Val Loss:* `{val_loss_str}`\n"
            f"🏆 *Best \\(epoch {best_epoch}\\):*\n"
            f"   🔹 *Val Loss:* `{best_loss_str}`\n"
            f"   🔹 *Dice per class:*\n"
            f"{self._class_dice_lines(best_metrics)}"
        )
        self._send(msg)

    def send_error_message(
        self, error_msg: str, epoch: int | None = None
    ) -> None:
        """
        Send an error notification.

        Parameters
        ----------
        error_msg : str
            The exception message or description.
        epoch : int, optional
            Epoch at which the error occurred.
        """
        esc = self._esc
        epoch_tag = f" at epoch `{epoch}`" if epoch is not None else ""
        msg = (
            f"❌ *TRAINING ERROR*{epoch_tag} ❌\n"
            f"📌 *Run:* `{esc(self.run_name)}`\n"
            f"⚠️ {esc(error_msg)}"
        )
        self._send(msg)
