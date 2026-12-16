import torch
from utils import calculate_minDCF_EER_CLLR
from utils.checkpoint_utils import retain_best_checkpoint
import os, math
from tqdm import tqdm
from loguru import logger


class Trainer:
    def __init__(
        self,
        model,
        accelerator,
        checkpoint_dir,
        train_loader=None,
        loss_fn=None,
        val_loader=None,
        optimizer=None,
        scheduler=None,
        val_fn=None,
        steps_to_eval=5000,
        max_epochs=10,
        eval_after_epoch=False,
        eval_first=False,
        max_grad_norm=1.0,
        keep_best_only=True,
        early_stopping_patience_steps=None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.val_fn = val_fn
        self.accelerator = accelerator
        self.checkpoint_dir = checkpoint_dir
        self.steps_to_eval = int(steps_to_eval)
        self.max_epochs = int(max_epochs)
        self.eval_after_epoch = eval_after_epoch
        self.use_scheduler = self.scheduler is not None
        self.eval_first = eval_first
        self.max_grad_norm = max_grad_norm
        self.keep_best_only = keep_best_only
        self.early_stopping_patience_steps = (
            None if early_stopping_patience_steps is None
            else int(early_stopping_patience_steps)
        )
        if self.early_stopping_patience_steps is not None and self.early_stopping_patience_steps <= 0:
            raise ValueError("early_stopping_patience_steps must be positive")

        self.best_step = None
        self.best_eer = float("inf")
        self.current_eer = None

    def save_state(self, total_steps):
        """
        Save checkpoint with optimizer, dataloader state, and model weights.
        Saved as: step_<step>.pt (FSDP sharded state dict).
        """
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            os.makedirs(self.checkpoint_dir, exist_ok=True)

        self.accelerator.wait_for_everyone()

        filename = f"step_{total_steps}.pt"
        filepath = os.path.join(self.checkpoint_dir, filename)

        self.accelerator.save_state(filepath)
        self.accelerator.wait_for_everyone()

        if self.accelerator.is_main_process:
            logger.info(f"Checkpoint saved: {filepath}")

    def maybe_save_best(self, total_steps: int, overall_eer: float):
        import torch.distributed as dist

        if self.accelerator.is_main_process:
            if overall_eer is None or not math.isfinite(overall_eer):
                overall_eer = float("inf")
            should_save = overall_eer < self.best_eer
            if should_save:
                self.best_eer = overall_eer

        payload = torch.zeros(3, device=self.accelerator.device, dtype=torch.float64)
        if self.accelerator.is_main_process:
            payload[0] = 1.0 if should_save else 0.0
            payload[1] = overall_eer
            payload[2] = self.best_eer

        dist.broadcast(payload, src=0)

        should_save = payload[0].item() > 0.5
        self.current_eer = payload[1].item()
        self.best_eer = payload[2].item()

        if should_save:
            self.best_step = total_steps
            self.save_state(total_steps)

            if self.keep_best_only and self.accelerator.is_main_process:
                try:
                    removed = retain_best_checkpoint(self.checkpoint_dir, total_steps, self.best_eer)
                    logger.info(f"Keeping best checkpoint at step {total_steps}; removed {removed}")
                except OSError as exc:
                    # A cleanup error must not strand the other distributed ranks.
                    logger.warning(f"Best checkpoint saved, but retention failed: {exc}")
            self.accelerator.wait_for_everyone()

            if self.accelerator.is_main_process:
                logger.info(
                    f"New best overall EER: {self.best_eer:.6f} at step {total_steps}"
                )
                self.accelerator.log({"train_epoch/best_overall_eer": self.best_eer})

    def should_stop_early(self, total_steps: int) -> bool:
        """Stop after the configured number of training batches without EER improvement."""
        if (self.early_stopping_patience_steps is None or self.best_step is None
                or total_steps - self.best_step < self.early_stopping_patience_steps):
            return False
        if self.accelerator.is_main_process:
            logger.info(
                "Early stopping at step {}: overall validation EER has not improved "
                "for {} steps (best {:.6f} at step {}).",
                total_steps, total_steps - self.best_step, self.best_eer, self.best_step,
            )
        return True

    def train_one_batch(self, steps):
        self.train_one_batch_asserts()

        audio, label = next(iter(self.train_loader))
        for step in tqdm(range(steps)):
            with self.accelerator.accumulate(self.model):
                self.optimizer.zero_grad()

                out = self.model(audio)
                batch_loss = self.loss_fn(out, label)

                self.accelerator.backward(batch_loss)

                # Calculate gradient norm and clip
                total_norm = 0.0
                if self.accelerator.sync_gradients:
                    total_norm = self.accelerator.clip_grad_norm_(
                        self.model.parameters(), self.max_grad_norm
                    )
                    if total_norm is None:
                        total_norm = 0.0
                    elif hasattr(total_norm, "item"):
                        total_norm = total_norm.item()
                else:
                    # During gradient accumulation we don't clip; keep metric stable
                    total_norm = 0.0

                self.optimizer.step()

                if self.use_scheduler:
                    self.scheduler.step()

                print("Batch loss ", batch_loss.item())
                metrics = {
                    "train/loss": batch_loss.item(),
                    "train/grad_norm": total_norm,
                    "lr": self.optimizer.param_groups[0]["lr"],
                }

                self.accelerator.log(metrics)

    def train(self, total_steps=0):
        self.train_asserts()
        if self.accelerator.is_main_process:
            os.makedirs(self.checkpoint_dir, exist_ok=True)
        self.accelerator.wait_for_everyone()
        if self.eval_first:
            self.validate(total_steps)
        steps_per_epoch = len(self.train_loader)
        if steps_per_epoch == 0:
            raise ValueError("Training loader is empty")
        start_epoch, batches_to_skip = divmod(total_steps, steps_per_epoch)
        if total_steps:
            logger.info(f"Resuming at step {total_steps}, epoch {start_epoch + 1}, batch {batches_to_skip}")
        for epoch in range(start_epoch, self.max_epochs):
            epoch_loader = self.train_loader
            if hasattr(epoch_loader, "set_epoch"):
                epoch_loader.set_epoch(epoch)
            if epoch == start_epoch and batches_to_skip:
                epoch_loader = self.accelerator.skip_first_batches(epoch_loader, batches_to_skip)
            for audio, label in tqdm(epoch_loader):
                self.model.train()

                with self.accelerator.accumulate(self.model):
                    batch_loss, grad_norm = self.train_step(audio, label)
                    metrics = {
                        "train/loss": batch_loss.item(),
                        "train/grad_norm": grad_norm,
                        "lr": self.optimizer.param_groups[0]["lr"]
                    }

                    self.accelerator.log(metrics)
                    total_steps += 1

                    if total_steps % self.steps_to_eval == 0:
                        print("--- VALIDATION STAGE ---")
                        self.validate(total_steps)
                        if self.should_stop_early(total_steps):
                            return
                        # self.save_state(total_steps)

            if self.eval_after_epoch:
                self.validate(total_steps)
                if self.should_stop_early(total_steps):
                    return
            # self.save_state(total_steps)

    @torch.inference_mode()
    def validate(self, total_steps):
        self.accelerator.wait_for_everyone()
        if isinstance(self.val_loader, dict) and "__csv_union__" in self.val_loader:
            return self.validate_csv(total_steps)
        all_scores = []
        all_labels = []

        if isinstance(self.val_loader, dict):
            for name, val_loader in tqdm(self.val_loader.items()):
                scores, labels = self.val_fn(
                    val_loader,
                    self.model,
                    self.accelerator
                )

                all_scores.extend(scores)
                all_labels.extend(labels)

                dcf, eer, cllr = calculate_minDCF_EER_CLLR(scores, labels)

                if self.accelerator.is_main_process:
                    metrics = {
                        f"train_epoch/{name}/eer": eer,
                        f"train_epoch/{name}/dcf": dcf,
                        f"train_epoch/{name}/cllr": cllr
                    }
                    self.accelerator.log(metrics)

        else:
            scores, labels = self.val_fn(
                self.val_loader, self.model, self.accelerator
            )

            all_scores.extend(scores)
            all_labels.extend(labels)

            dcf, eer, cllr = calculate_minDCF_EER_CLLR(scores, labels)
            if self.accelerator.is_main_process:
                metrics = {
                    "train_epoch/eer": eer,
                    "train_epoch/dcf": dcf,
                    "train_epoch/cllr": cllr
                }
                self.accelerator.log(metrics)

        dcf, eer, cllr = calculate_minDCF_EER_CLLR(all_scores, all_labels)
        if self.accelerator.is_main_process:
            metrics = {
                "train_epoch/all_datasets/eer": eer,
                "train_epoch/all_datasets/dcf": dcf,
                "train_epoch/all_datasets/cllr": cllr
            }
            self.accelerator.log(metrics)

        self.accelerator.wait_for_everyone()
        self.maybe_save_best(total_steps, eer)
        self.accelerator.wait_for_everyone()

    @torch.inference_mode()
    def validate_csv(self, total_steps):
        loader = self.val_loader["__csv_union__"]
        dataset = loader.dataset
        scores, labels, indices, _ = self.val_fn(
            loader, self.model, self.accelerator,
            return_details=True, strict=True,
        )
        if len(indices) != len(dataset) or set(indices) != set(range(len(dataset))):
            raise RuntimeError("CSV validation did not score every unique sample exactly once")
        by_index = {idx: (score, label) for idx, score, label in zip(indices, scores, labels)}
        for name, members in dataset.csv_groups.items():
            group_scores, group_labels = zip(*(by_index[idx] for idx in members))
            metrics = {
                f"train_epoch/{name}/samples": len(members),
                f"train_epoch/{name}/bonafide": sum(group_labels),
                f"train_epoch/{name}/spoof": len(members) - sum(group_labels),
                f"train_epoch/{name}/metrics_defined": int(len(set(group_labels)) == 2),
            }
            if len(set(group_labels)) == 2:
                dcf, eer, cllr = calculate_minDCF_EER_CLLR(group_scores, group_labels)
                metrics.update({f"train_epoch/{name}/eer": eer,
                                f"train_epoch/{name}/dcf": dcf,
                                f"train_epoch/{name}/cllr": cllr})
            if self.accelerator.is_main_process:
                self.accelerator.log(metrics)
        dcf, eer, cllr = calculate_minDCF_EER_CLLR(scores, labels)
        if self.accelerator.is_main_process:
            self.accelerator.log({"train_epoch/all_datasets/eer": eer,
                                  "train_epoch/all_datasets/dcf": dcf,
                                  "train_epoch/all_datasets/cllr": cllr})
        self.accelerator.wait_for_everyone()
        self.maybe_save_best(total_steps, eer)
        self.accelerator.wait_for_everyone()

    def train_step(self, audio, label):

        if hasattr(self.model.module.ssl_encoder, 'extract_feats'):
            audio = self.model.module.ssl_encoder.extract_feats(audio)

        out = self.model(audio)
        batch_loss = self.loss_fn(out, label)

        self.accelerator.backward(batch_loss)

        # Calculate gradient norm and clip
        total_norm = 0.0
        if self.accelerator.sync_gradients:
            total_norm = self.accelerator.clip_grad_norm_(
                self.model.parameters(), self.max_grad_norm
            )
            if total_norm is None:
                total_norm = 0.0
            elif hasattr(total_norm, "item"):
                total_norm = total_norm.item()
        else:
            # During gradient accumulation we don't clip; keep metric stable
            total_norm = 0.0

        self.optimizer.step()

        if self.use_scheduler:
            self.scheduler.step()

        self.optimizer.zero_grad()

        return batch_loss, total_norm

    def test(self):
        raise NotImplementedError

    def train_one_batch_asserts(self):
        assert self.train_loader is not None
        assert self.loss_fn is not None
        assert self.optimizer is not None
        assert self.scheduler is not None

    def train_asserts(self):
        assert self.train_loader is not None
        assert self.loss_fn is not None
        assert self.optimizer is not None
        assert self.scheduler is not None
        assert self.val_loader is not None
        assert self.val_fn is not None
