import os
import sys
import torch  
from pathlib import Path
import hydra
import pytorch_lightning as pl
import omegaconf
from omegaconf import OmegaConf, DictConfig
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
    TQDMProgressBar,
)
import logging
from datetime import datetime

sys.path.append(str(Path(__file__).parent.parent / "src"))
from models import ContextAwareESPnetModel


class LoggingCallback(pl.Callback):
    """Write epoch metrics to the configured log handlers."""

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        epoch = trainer.current_epoch
        log_metrics = {
            k: v.item() if hasattr(v, "item") else v for k, v in metrics.items()
        }
        logging.info(f"Epoch {epoch} finished. Metrics: {log_metrics}")


class HealthCheckCallback(pl.Callback):
    """Report skipped batches and unusual training or validation losses."""

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if outputs is None:
            logging.warning(f"⚠️ Batch {batch_idx} skipped (returned None).")
            return

        loss = outputs["loss"] if isinstance(outputs, dict) else outputs

        if loss is not None and isinstance(loss, torch.Tensor):
            if loss.item() < 0:
                logging.error(f"❌ Negative Loss detected: {loss.item()}")

            if loss.item() > 100:
                logging.warning(f"⚠️ Abnormally high loss: {loss.item()}")

    def on_validation_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        val_loss = metrics.get("val_loss")

        if val_loss and val_loss > 100:
            logging.warning("⚠️ Validation Loss is extremely high.")


@hydra.main(config_path="..", config_name="config", version_base=None)
def main(cfg: DictConfig):
    print(f"Hydra config: {OmegaConf.to_yaml(cfg)}")

    # Override explicit weights_only arguments to allow checkpoint metadata loading.
    original_load = torch.load

    def safe_load(*args, **kwargs):
        if "weights_only" in kwargs:
            kwargs["weights_only"] = False
        return original_load(*args, **kwargs)

    torch.load = safe_load

    if "seed" in cfg:
        pl.seed_everything(cfg.seed)

    OmegaConf.set_struct(cfg, False)

    if "data_prep" in cfg:
        # Resolve manifest paths independently of Hydra working-directory changes.
        manifest_dir = hydra.utils.to_absolute_path(cfg.data_prep.output_dir)
        train_manifest = os.path.join(manifest_dir, cfg.data_prep.manifest_names.train)
        val_manifest = os.path.join(
            manifest_dir, cfg.data_prep.manifest_names.validation
        )

        if "train_ds" not in cfg.model:
            cfg.model.train_ds = {}
        if "validation_ds" not in cfg.model:
            cfg.model.validation_ds = {}

        cfg.model.train_ds.manifest_filepath = train_manifest
        cfg.model.validation_ds.manifest_filepath = val_manifest

        logging.info(f"Train manifest: {train_manifest}")
        logging.info(f"Val manifest: {val_manifest}")

    callbacks = []
    if cfg.exp_manager.create_checkpoint_callback:
        run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        ckpt_dir = os.path.join(
            hydra.utils.get_original_cwd(), "checkpoints", cfg.name, run_timestamp
        )
        callbacks.append(
            ModelCheckpoint(
                dirpath=ckpt_dir,
                filename=cfg.exp_manager.checkpoint_callback_params.filename,
                monitor=cfg.exp_manager.checkpoint_callback_params.monitor.replace(
                    "val_wer", "val_loss"
                ),  
                mode=cfg.exp_manager.checkpoint_callback_params.mode,
                save_top_k=cfg.exp_manager.checkpoint_callback_params.save_top_k,
                save_last=cfg.exp_manager.checkpoint_callback_params.save_last,
            )
        )

    if cfg.exp_manager.create_early_stopping_callback:
        callbacks.append(
            EarlyStopping(
                monitor=cfg.exp_manager.early_stopping_callback_params.monitor.replace(
                    "val_wer", "val_loss"
                ),
                mode=cfg.exp_manager.early_stopping_callback_params.mode,
                patience=cfg.exp_manager.early_stopping_callback_params.patience,
                min_delta=cfg.exp_manager.early_stopping_callback_params.min_delta,
                verbose=cfg.exp_manager.early_stopping_callback_params.verbose,
            )
        )

    callbacks.append(LearningRateMonitor(logging_interval="step"))

    callbacks.append(LoggingCallback())
    callbacks.append(HealthCheckCallback())

    callbacks.append(TQDMProgressBar(refresh_rate=20))

    trainer = pl.Trainer(callbacks=callbacks, **cfg.trainer)

    model_cfg = cfg.model
    model_cfg.audio = cfg.tuning.audio  
    model_cfg.trainer = cfg.trainer  

    model = ContextAwareESPnetModel(cfg=model_cfg)

    ckpt_path = cfg.get("ckpt_path", None)
    if ckpt_path:
        logging.info(f"Resuming training from checkpoint: {ckpt_path}")

    trainer.fit(model, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
