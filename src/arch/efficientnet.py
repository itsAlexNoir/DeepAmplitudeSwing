from torch import nn
from transformers import EfficientNetModel


class EfficientNetRegression(nn.Module):
    def __init__(self, base_model: str = "google/efficientnet-b0"):
        super().__init__()
        self.base_model = base_model
        self.backbone = EfficientNetModel.from_pretrained(self.base_model)
        self.hidden_size = self.backbone.config.hidden_dim

        self.fc1 = nn.Linear(self.hidden_size, 499)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        outputs = self.backbone(inputs)
        x = self.fc1(outputs.pooler_output)
        return self.final_act(x)
