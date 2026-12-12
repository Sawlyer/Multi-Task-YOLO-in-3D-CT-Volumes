"""Short nnU-Net v2 run with matched iteration budget and fixed organ laterality."""
from nnunetv2.training.nnUNetTrainer.variants.training_length.nnUNetTrainer_Xepochs_NoMirroring import (
    nnUNetTrainer_250epochs_NoMirroring,
)


class nnUNetTrainerPRJIAV(nnUNetTrainer_250epochs_NoMirroring):
    def __init__(self, plans, configuration, fold, dataset_json, device):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 20
        self.num_iterations_per_epoch = 43
        self.num_val_iterations_per_epoch = 12
