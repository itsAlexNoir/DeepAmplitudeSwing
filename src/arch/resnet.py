from torch import nn
from transformers import ResNetModel


class ResNetRegression(nn.Module):
    def __init__(self, base_model: str = "microsoft/resnet-18"):
        super().__init__()
        self.base_model = base_model
        self.backbone = ResNetModel.from_pretrained(self.base_model)
        self.hidden_size = self.backbone.config.hidden_sizes[-1]

        self.fc1 = nn.Linear(self.hidden_size, 499)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        outputs = self.backbone(inputs)
        x = self.fc1(outputs.pooler_output.squeeze())
        return self.final_act(x)
