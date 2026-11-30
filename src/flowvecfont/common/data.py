import dataclasses
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.data import TensorDataset, random_split

if TYPE_CHECKING:
    from torchfont import CodepointData, Outline
    from torchfont.datasets import CodepointDataset

PATTERNS = (
    "apache/*/*.ttf",
    "ofl/*/*.ttf",
    "ufl/*/*.ttf",
    "!ofl/adobeblank/AdobeBlank-Regular.ttf",
)

TEST_SPLITS = ("sfsc", "sfuc", "ufsc", "ufuc")


class DropCondition(nn.Module):
    def forward(self, sample: CodepointData[Outline]) -> CodepointData[Outline]:  # ty: ignore[invalid-mutable-override]
        return dataclasses.replace(sample, font_idx=-1, character_idx=-1)


def split_indices(
    dataset: CodepointDataset,
    *,
    font_test_split: float,
    char_test_split: float,
    val_split: float,
    test_split: float,
    seed: int,
) -> dict[str, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    num_fonts = len(dataset.font_classes)
    num_chars = len(dataset.character_classes)
    _, unseen_fonts = random_split(
        TensorDataset(torch.arange(num_fonts)),
        [1 - font_test_split, font_test_split],
        generator=generator,
    )
    _, unseen_chars = random_split(
        TensorDataset(torch.arange(num_chars)),
        [1 - char_test_split, char_test_split],
        generator=generator,
    )
    seen_font_classes = torch.ones(num_fonts, dtype=torch.bool)
    seen_font_classes[unseen_fonts.indices] = False
    seen_char_classes = torch.ones(num_chars, dtype=torch.bool)
    seen_char_classes[unseen_chars.indices] = False
    font_targets = dataset.font_targets
    char_targets = dataset.character_targets
    seen_fonts = seen_font_classes[font_targets]
    seen_chars = seen_char_classes[char_targets]
    sfsc = torch.nonzero(seen_fonts & seen_chars).flatten()
    train, val, test = random_split(
        TensorDataset(sfsc),
        [1 - val_split - test_split, val_split, test_split],
        generator=generator,
    )
    splits = {
        "train": sfsc[train.indices],
        "val": sfsc[val.indices],
        "sfsc": sfsc[test.indices],
        "sfuc": torch.nonzero(seen_fonts & ~seen_chars).flatten(),
        "ufsc": torch.nonzero(~seen_fonts & seen_chars).flatten(),
        "ufuc": torch.nonzero(~seen_fonts & ~seen_chars).flatten(),
    }
    for name in ("sfuc", "ufsc", "ufuc"):
        indices = splits[name]
        splits[name] = indices[torch.randperm(len(indices), generator=generator)]
    return splits
