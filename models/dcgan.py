import torch
import torch.nn as nn
import torch.nn.init as init


class Generator(nn.Module):
    def __init__(self, z_dim, M=4, ch=64):
        super().__init__()
        self.M = M
        self.linear = nn.Linear(z_dim, M * M * ch * 8)
        self.main = nn.Sequential(
            nn.BatchNorm2d(ch * 8),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch * 8, ch * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(ch * 4),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch * 4, ch * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(ch * 2),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch * 2, ch, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(ch),
            nn.ReLU(True),
            nn.ConvTranspose2d(ch, 3, kernel_size=3, stride=1, padding=1),
            nn.Tanh())
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
                init.normal_(m.weight, std=0.02)
                init.zeros_(m.bias)

    def forward(self, z, *args, **kwargs):
        x = self.linear(z)
        x = x.view(x.size(0), -1, self.M, self.M)
        x = self.main(x)
        return x


class Discriminator(nn.Module):
    def __init__(self, M=32, ch=64):
        super().__init__()
        self.M = M

        self.main = nn.Sequential(
            # M
            nn.Conv2d(3, ch, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch, ch * 2, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            # M / 2
            nn.Conv2d(ch * 2, ch * 2, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch * 2, ch * 4, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            # M / 4
            nn.Conv2d(ch * 4, ch * 4, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(ch * 4, ch * 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            # M / 8
            nn.Conv2d(ch * 8, ch * 8, kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(0.1, inplace=True))

        self.linear = nn.Linear(M // 8 * M // 8 * ch * 8, 1)
        self.initialize()

    def initialize(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                init.normal_(m.weight, std=0.02)
                init.zeros_(m.bias)

    def rescale_weight(self, min_norm=1.0, max_norm=1.33):
        a = 1.0
        with torch.no_grad():
            for m in self.modules():
                if isinstance(m, (nn.Conv2d, nn.Linear)):
                    w_norm = m.weight.norm(p=2)
                    print(m, w_norm)
                    w_norm = max(w_norm, min_norm)
                    w_norm = min(w_norm, max_norm)
                    a = a * w_norm
                    m.weight.data.div_(w_norm)
                    m.bias.data.div_(a)

    def forward(self, x, *args, **kwargs):
        x = self.main(x)
        x = torch.flatten(x, start_dim=1)
        x = self.linear(x)
        return x


class Generator32(Generator):
    def __init__(self, z_dim, *args, ch=64):
        super().__init__(z_dim, M=4, ch=ch)


class Generator48(Generator):
    def __init__(self, z_dim, *args, ch=64):
        super().__init__(z_dim, M=6, ch=ch)


class Discriminator32(Discriminator):
    def __init__(self, *args, ch=64):
        super().__init__(M=32, ch=ch)


class Discriminator48(Discriminator):
    def __init__(self, *args, ch=64):
        super().__init__(M=48, ch=ch)
