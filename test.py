import logging
import hydra
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table

from src.dataset import TraceDataset
from src.trainer import create_trainer, get_model

log = logging.getLogger(__name__)


@hydra.main(config_name="config", config_path="conf", version_base="1.2")
def main(cfg: DictConfig):
    log.info("="*80)
    log.info(" "*20 + "Deep Amplitude Swing (test)")
    log.info("="*80)

    log.info("Loading datasets and loaders...")

    if cfg.training_mode not in ["resume_training", "from_pretrained"]:
        raise ValueError(
            f"Training mode {cfg.training_mode} is incompatible with test mode. A pretrained model is required to perform a test!")
    test = TraceDataset(cfg.dataset, "test")

    test_loader = DataLoader(test, batch_size=cfg.dataset.batch_size, shuffle=False,
                             num_workers=cfg.dataset.num_workers, pin_memory=True)

    log.info("Loading model...")
    network = get_model(cfg)
    log.info("Loading trainer...")
    trainer = create_trainer(cfg)

    log.info("Starting training...")
    trainer.test(model=network, dataloaders=test_loader, verbose=True)


if __name__ == "__main__":
    main()
