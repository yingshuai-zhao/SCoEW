import torch.nn as nn

class G_Encoder(nn.Module):

    def __init__(self, msg_length=64, hidden_dim=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(msg_length, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(inplace=True),
            nn.Linear(hidden_dim, msg_length)
        )
    
    def forward(self, msg):
        return self.net(msg)