
import torch
import torch.nn as nn


# ==========================================
# U-NET BUILDING BLOCK
# ==========================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


# ==========================================
# U-NET MODEL
# ==========================================

class UNet(nn.Module):

    def __init__(self, num_classes=10):
        super().__init__()

        self.pool = nn.MaxPool2d(2)

        self.enc1 = DoubleConv(3, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)
        self.enc4 = DoubleConv(128, 256)

        self.bottleneck = DoubleConv(256, 512)

        self.up4 = nn.ConvTranspose2d(
            512, 256, 2, stride=2
        )
        self.dec4 = DoubleConv(512, 256)

        self.up3 = nn.ConvTranspose2d(
            256, 128, 2, stride=2
        )
        self.dec3 = DoubleConv(256, 128)

        self.up2 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )
        self.dec2 = DoubleConv(128, 64)

        self.up1 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )
        self.dec1 = DoubleConv(64, 32)

        self.output = nn.Conv2d(
            32, num_classes, kernel_size=1
        )

    def forward(self, x):

        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))

        return self.output(d1)


# ==========================================
# GPU SMOKE TEST
# ==========================================

def main():

    print("\n===== FLOODNET U-NET GPU TEST =====")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable!")

    device = torch.device("cuda")

    print("GPU:", torch.cuda.get_device_name(0))

    model = UNet(num_classes=10).to(device)

    total_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Classes: 10")
    print("Parameters:", f"{total_parameters:,}")

    batch_size = 2
    patch_size = 512

    images = torch.randn(
        batch_size, 3, patch_size, patch_size,
        device=device
    )

    targets = torch.randint(
        0, 10,
        (batch_size, patch_size, patch_size),
        device=device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.0001
    )

    criterion = nn.CrossEntropyLoss()

    torch.cuda.reset_peak_memory_stats()

    optimizer.zero_grad(set_to_none=True)

    with torch.autocast(
        device_type="cuda",
        dtype=torch.float16
    ):
        predictions = model(images)

    loss = criterion(predictions.float(), targets)

    loss.backward()
    optimizer.step()

    torch.cuda.synchronize()

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 3)
    )

    print("\n===== TEST RESULTS =====")
    print("Input shape:", tuple(images.shape))
    print("Output shape:", tuple(predictions.shape))
    print("Loss:", round(loss.item(), 5))
    print("Peak GPU memory:", round(peak_memory, 2), "GB")

    print("\nGPU forward pass: PASSED")
    print("GPU backward pass: PASSED")
    print("Optimizer step: PASSED")

    print("\n===== U-NET GPU TEST COMPLETED =====")


if __name__ == "__main__":
    main()
