import torch
from torch.nn import (
    Sequential,
    ModuleList,
    Linear,
    PReLU,
    BatchNorm1d,
    Dropout,
    Identity,
    LazyLinear,
    Flatten,
)
import timm


class TimmModelSimple(torch.nn.Module):
    """
    Timm model backbone with a single layer softmax classifier

    Parameters
    ----------
    name : str
        Name of the Timm model
    in_chans : int
        Input Channels
    num_classes : int
        Number of classes
    pretrained : bool
        Whether to pick pretrained Timm model or train from scratch. Default is True
    tune : bool
        Whether to tune the whole Timm model or just train the classifier layer. Default is True
    """

    def __init__(
        self,
        name,
        *args,
        in_chans=1,
        num_classes=3,
        pretrained=True,
        tune=True,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.backbone = timm.create_model(
            name, pretrained=pretrained, in_chans=in_chans, num_classes=num_classes
        )
        self.representation_features = self.backbone.get_classifier().in_features
        for param in self.backbone.parameters():
            param.requires_grad = tune
        if (
            type(self.backbone.get_classifier()) == tuple
            or type(self.backbone.get_classifier()) == list
        ):
            for component in self.backbone.get_classifier():
                for param in component.parameters():
                    param.requires_grad = True
        else:
            for param in self.backbone.get_classifier().parameters():
                param.requires_grad = True

        self.num_classes = num_classes

    def get_representation_features(self):
        return self.representation_features

    def forward(self, img):
        return self.backbone(img)


class TimmModelComplex(TimmModelSimple):
    """
    Timm model backbone with a multi-layer classifier appended to it.
    """

    def __init__(self, *args, dropout_rate=0.3, **kwargs):
        super().__init__(*args, **kwargs)

        in_features = self.get_representation_features()
        self.backbone.reset_classifier(0)

        self.classifier = Sequential(
            Linear(in_features, 1024),
            PReLU(),
            BatchNorm1d(1024),
            Dropout(p=dropout_rate),

            Linear(1024, 512),
            BatchNorm1d(512),
            PReLU(),
            Dropout(p=dropout_rate),

            Linear(512, 128),
            PReLU(),
            BatchNorm1d(128),

            Linear(128, self.num_classes)
        )

    def forward(self, img):
        representations = self.backbone(img)
        return self.classifier(representations)
