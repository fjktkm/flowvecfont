from functools import partial
from typing import TYPE_CHECKING, Literal

import torch
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchfont import CodepointData, ElementType, Outline
from torchfont import transforms as T
from torchfont.datasets import CodepointDataset

from flowvecfont.common.data import PATTERNS, DropCondition, split_indices
from flowvecfont.vae.data import get_transform as get_vae_transform

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


TEST_SPLITS = ("sfsc",)


def get_transform(
    mode: Literal["train", "eval"], max_len: int = 256, *, uncond_prob: float = 0.1
) -> T.Compose | T.RandomChoice:
    if mode == "eval":
        return get_vae_transform("eval", max_len)

    weak = T.Compose(
        [
            T.LoadGlyph(location="default"),
            T.QuadToCubic(merge_curves=True),
            T.RandomApply(
                T.RandomChoice(
                    [
                        T.Compose(
                            [
                                T.RemoveOverlaps(),
                                T.QuadToCubic(merge_curves=False),
                            ]
                        ),
                        T.Compose(
                            [
                                T.RandomRemoveOverlaps(),
                                T.QuadToCubic(merge_curves=False),
                            ]
                        ),
                    ]
                ),
                p=2 / 3,
            ),
            T.RandomApply(T.RandomScale(scale_x=(0.98, 1.02), scale_y=(0.98, 1.02))),
            T.RandomApply(
                T.RandomAffine(degrees=1.0, translate=(0.02, 0.02), shear=1.0), p=0.8
            ),
            T.RandomApply(T.RandomSplitSegments(split_probability=0.1), p=0.3),
            T.RandomApply(T.GaussianNoise(sigma=0.001), p=0.3),
            T.NormalizeWinding(),
            T.NormalizeSubpathStartPoints(),
            T.NormalizeSubpathOrder(),
            T.RandomTruncateSubpaths(max_length=max_len),
        ]
    )
    strong = T.Compose([get_vae_transform("train", max_len), DropCondition()])
    return T.RandomChoice([weak, strong], p=[1 - uncond_prob, uncond_prob])


def _collate_fn(
    batch: Sequence[CodepointData[Outline]], max_len: int
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    first = batch[0].data
    types = first.types.new_full((len(batch), max_len), ElementType.PAD.value)
    coords = first.coords.new_zeros((len(batch), max_len, first.coords.size(-1)))
    font_ids = torch.empty(len(batch), dtype=torch.long)
    char_ids = torch.empty(len(batch), dtype=torch.long)

    for i, sample in enumerate(batch):
        outline = sample.data
        end = min(outline.num_elements, max_len)
        types[i, :end] = outline.types[:end]
        coords[i, :end] = outline.coords[:end]
        font_ids[i] = sample.font_idx
        char_ids[i] = sample.character_idx

    return types, coords, font_ids, char_ids


def get_collate_fn(
    max_len: int = 256,
) -> Callable[
    [Sequence[CodepointData[Outline]]], tuple[Tensor, Tensor, Tensor, Tensor]
]:
    return partial(_collate_fn, max_len=max_len)


class GoogleFontsDataModule(LightningDataModule):
    def __init__(
        self,
        root: str = "third_party/google/fonts",
        max_len: int = 256,
        batch_size: int = 256,
        num_workers: int = 4,
        val_split: float = 0.01,
        test_split: float = 0.01,
        font_test_split: float = 0.05,
        char_test_split: float = 0.05,
        seed: int = 37414078,
        uncond_prob: float = 0.1,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        self.max_len = max_len
        self.batch_size = batch_size
        self.num_workers = num_workers

        train_full = CodepointDataset(
            root=root,
            max_length=max_len,
            patterns=PATTERNS,
            transform=get_transform("train", max_len, uncond_prob=uncond_prob),
        )
        eval_full = CodepointDataset(
            root=root,
            max_length=max_len,
            patterns=PATTERNS,
            transform=get_transform("eval", max_len),
        )

        self.num_fonts = len(train_full.font_classes)
        self.num_characters = len(train_full.character_classes)
        self.font_classes = train_full.font_classes
        self.character_classes = train_full.character_classes

        splits = split_indices(
            train_full,
            font_test_split=font_test_split,
            char_test_split=char_test_split,
            val_split=val_split,
            test_split=test_split,
            seed=seed,
        )
        self.train_dataset = Subset(train_full, splits["train"].tolist())
        self.test_datasets = {
            name: Subset(eval_full, splits[name].tolist()) for name in TEST_SPLITS
        }

        self.save_hyperparameters(
            {
                "dataset_len": len(train_full),
                "train_len": len(self.train_dataset),
                "test_len": {
                    name: len(dataset) for name, dataset in self.test_datasets.items()
                },
                "num_fonts": self.num_fonts,
                "num_characters": self.num_characters,
            }
        )

    def _dataloader(
        self, dataset: Dataset, *, shuffle: bool, drop_last: bool = False
    ) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            drop_last=drop_last,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=self.num_workers > 0,
            collate_fn=get_collate_fn(self.max_len),
        )

    def train_dataloader(self) -> DataLoader:
        return self._dataloader(self.train_dataset, shuffle=True, drop_last=True)

    def test_dataloader(self) -> list[DataLoader]:
        return [
            self._dataloader(self.test_datasets[name], shuffle=False)
            for name in TEST_SPLITS
        ]
