from torch import nn
from transformers import ViTModel


class ViTRegression(nn.Module):
    def __init__(self, base_model: str = "google/vit-base-patch16-224-in21k"):
        super().__init__()
        self.base_model = base_model
        self.backbone = ViTModel.from_pretrained(self.base_model)
        self.hidden_size = self.backbone.config.hidden_size
        self.fc1 = nn.Linear(self.hidden_size, 2)
        # self.fc_act1 = nn.ReLU()

        # self.fc4 = nn.Linear(16, 2)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        outputs = self.backbone(inputs)
        x = self.fc1(outputs.pooler_output)
        return self.final_act(x)
