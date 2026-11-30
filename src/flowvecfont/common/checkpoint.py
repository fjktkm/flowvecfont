from typing import TYPE_CHECKING

from lightning.pytorch.callbacks import ModelCheckpoint, WeightAveraging

if TYPE_CHECKING:
    from lightning.pytorch import Trainer


class EMAWeightsOnlyModelCheckpoint(ModelCheckpoint):
    def _save_checkpoint(self, trainer: Trainer, filepath: str) -> None:
        weight_averaging = next(
            callback
            for callback in trainer.callbacks  # ty: ignore[unresolved-attribute]
            if isinstance(callback, WeightAveraging)
        )
        weight_averaging._swap_models(trainer.lightning_module)  # noqa: SLF001
        super()._save_checkpoint(trainer, filepath)
        weight_averaging._swap_models(trainer.lightning_module)  # noqa: SLF001
