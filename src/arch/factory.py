from .simple_cnn import CNN1, CNN2
from .yet_simple_cnn import CNNmulti

from .resnet import ResNetRegression
from .convnext import ConvNeXtV2Regression
from .efficientnet import EfficientNetRegression
from .vit import ViTRegression


def build_model(hyperparams):
    model_name = hyperparams.arch.name
    if model_name == "simple_cnn":
        return CNN2()
    elif model_name == "yet_simple_cnn":
        return CNNmulti()
    elif model_name == "resnet":
        return ResNetRegression(hyperparams.arch.base_model)
    elif model_name == "convnext":
        return ConvNeXtV2Regression(hyperparams.arch.base_model)
    elif model_name == "efficientnet":
        return EfficientNetRegression(hyperparams.arch.base_model)
    elif model_name == "vit":
        return ViTRegression(hyperparams.arch.base_model)
    else:
        raise NotImplementedError("Model not implemented")
