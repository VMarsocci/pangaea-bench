import torch.nn as nn

from pangaea.encoders.base import Encoder


class Decoder(nn.Module):
    """Base class for decoders."""

    def __init__(
        self,
        encoder: Encoder,
        num_classes: int,
        finetune: bool,
    ) -> None:
        """Initialize the decoder.

        Args:
            encoder (Encoder): encoder used.
            num_classes (int): number of classes of the task.
            finetune (bool): whether the encoder is finetuned.
        """
        super().__init__()
        self.encoder = encoder
        self.num_classes = num_classes
        self.finetune = finetune

    def train(self, mode: bool = True):
        """Set the decoder's mode, but keep a frozen encoder in eval mode.

        ``requires_grad=False`` and ``torch.no_grad()`` do not change a module's
        training flag, so without this ``model.train()`` would also enable
        Dropout/DropPath and BatchNorm statistic updates in a frozen encoder
        (issue #171).
        """
        super().train(mode)
        if not self.finetune:
            self.encoder.eval()
        return self
