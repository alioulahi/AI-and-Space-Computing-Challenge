import segmentation_models_pytorch as smp
import torch

class SegmentationModel(torch.nn.Module):
    def __init__(self, encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1):
        super(SegmentationModel, self).__init__()
        
        self.model = smp.Unet(
            encoder_name=encoder_name, 
            encoder_weights=encoder_weights, 
            in_channels=in_channels, 
            classes=classes, 
            activation=None # We will use BCEWithLogitsLoss logic or explicit activation later
        )

    def forward(self, x):
        return self.model(x)

def get_model(encoder_name="resnet34", classes=1):
    model = SegmentationModel(encoder_name=encoder_name, classes=classes)
    return model
