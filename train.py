import logging
import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.dataset import TracePhaseDataset

from src.trainer import create_trainer, get_model

log = logging.getLogger(__name__)


@hydra.main(config_name="config", config_path="conf", version_base="1.2")
def main(cfg: DictConfig):
    log.info("=" * 80)
    log.info(" " * 20 + "Deep Amplitude Swing (train)")
    log.info("=" * 80)

    log.info("Loading datasets and loaders...")
    # train = TraceDataset(cfg.dataset, "train", cfg.arch)
    # val = TraceDataset(cfg.dataset, "val", cfg.arch)

    train = TracePhaseDataset(cfg.dataset, "train", cfg.arch)
    val = TracePhaseDataset(cfg.dataset, "val", cfg.arch)

    train_loader = DataLoader(
        train,
        batch_size=cfg.dataset.batch_size,
        shuffle=True,
        num_workers=cfg.dataset.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val,
        batch_size=cfg.dataset.batch_size,
        shuffle=False,
        num_workers=cfg.dataset.num_workers,
        pin_memory=True,
    )

    log.info("Loading model...")
    network = get_model(cfg)
    log.info("Loading trainer...")
    trainer = create_trainer(cfg)

    log.info("Starting training...")
    trainer.fit(
        model=network, train_dataloaders=train_loader, val_dataloaders=val_loader
    )

    network.save_model()


if __name__ == "__main__":
    main()
