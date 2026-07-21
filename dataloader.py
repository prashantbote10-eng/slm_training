"""
dataloader.py - PyTorch DataLoader for streaming pretraining data.

Wraps StreamingDataset as a PyTorch IterableDataset and creates DataLoaders
for both training and validation splits.
"""

from torch.utils.data import IterableDataset, DataLoader


class PretrainingIterableDataset(IterableDataset):
    """Wraps a StreamingDataset split as a PyTorch IterableDataset."""

    def __init__(self, streaming_dataset, split: str = "train"):
        super().__init__()
        self.streaming_dataset = streaming_dataset
        self.split = split

    def __iter__(self):
        if self.split == "train":
            fw_ds, cosmo_ds = self.streaming_dataset.get_train_mixture()
            return self.streaming_dataset.token_generator_mixed(fw_ds, cosmo_ds)
        else:
            val_ds = self.streaming_dataset.get_val_dataset()
            return self.streaming_dataset.token_generator(val_ds)


def create_dataloader(
    streaming_dataset,
    batch_size: int,
    split: str = "train",
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create a DataLoader for the given split."""
    ds = PretrainingIterableDataset(streaming_dataset, split=split)
    return DataLoader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
