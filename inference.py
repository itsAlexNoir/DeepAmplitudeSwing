import logging
import hydra
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
from rich.console import Console
from rich.table import Table

from src.dataset import TraceDataset

from src.trainer import create_trainer, get_model

log = logging.getLogger(__name__)


def print_table(output, y=None):
    table = Table(title="GDD and TDD")
    table.add_column("Calculated GDD", style="cyan", no_wrap=True)
    if y is not None:
        table.add_column("Real GDD", style="yellow")
    table.add_column("Calculated TOD", style="green")
    if y is not None:
        table.add_column("Real TOD", style="yellow")

    bs = output.shape[0]
    if y is not None:
        for sample in range(bs):
            table.add_row(f"{output[sample, 0].item()}", f"{y[sample, 0].item()}",
                          f"{output[sample, 1].item()}", f"{y[sample, 1].item()}")
    else:
        for sample in range(bs):
            table.add_row(f"{output[sample, 0].item()}",
                          f"{output[sample, 1].item()}")

    console = Console()
    console.print(table)


@hydra.main(config_name="config", config_path="conf", version_base="1.2")
def main(cfg: DictConfig):
    log.info("="*80)
    log.info(" "*20 + "Deep Amplitude Swing (test)")
    log.info("="*80)

    if cfg.training_mode not in ["resume_training", "from_pretrained"]:
        raise ValueError(
            f"Training mode {cfg.training_mode} is incompatible with test mode. A pretrained model is required to perform a test!")

    log.info("Loading datasets and loaders...")
    test = TraceDataset(cfg.dataset, "test")

    test_loader = DataLoader(test, batch_size=cfg.dataset.batch_size, shuffle=False,
                             num_workers=cfg.dataset.num_workers, pin_memory=True)

    log.info("Loading model...")

    network = get_model(cfg)
    log.info("Loading trainer...")
    trainer = create_trainer(cfg)

    results = trainer.predict(model=network, dataloaders=test_loader)
    output = torch.cat([res[0] for res in results], dim=0)

    if results[0][1] is not None:
        labels = torch.cat([res[1] for res in results], dim=0)
        print_table(output=output, y=labels)
    else:
        print_table(output=output)

    log.info("Inference finished!")


if __name__ == "__main__":
    main()
