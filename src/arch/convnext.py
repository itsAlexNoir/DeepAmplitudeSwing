from torch import nn
from transformers import ConvNextV2Model


class ConvNeXtV2Regression(nn.Module):
    def __init__(self, base_model: str = "facebook/convnextv2-tiny-1k-224"):
        super().__init__()
        self.base_model = base_model
        self.backbone = ConvNextV2Model.from_pretrained(self.base_model)
        self.hidden_size = self.backbone.config.hidden_sizes[-1]

        self.fc1 = nn.Linear(self.hidden_size, 2)
        self.final_act = nn.Sigmoid()

    def forward(self, inputs):
        outputs = self.backbone(inputs)
        x = self.fc1(outputs.pooler_output)
        return self.final_act(x)
