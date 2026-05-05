import random
from pathlib import Path

import torch
from torchvision import datasets, transforms

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from model import CNN


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    output_dir = project_root / "outputs"
    output_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.ToTensor()

    test_dataset = datasets.MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform
    )

    model = CNN().to(device)
    model.load_state_dict(torch.load(output_dir / "best_mnist_cnn.pth", map_location=device))
    model.eval()

    indices = random.sample(range(len(test_dataset)), 5)

    plt.figure(figsize=(10, 2.5))

    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, label = test_dataset[idx]
            image_input = image.unsqueeze(0).to(device)

            output = model(image_input)
            _, predicted = torch.max(output, 1)

            plt.subplot(1, 5, i + 1)
            plt.imshow(image.squeeze(), cmap="gray")
            plt.title(f"P:{predicted.item()}\nT:{label}")
            plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_dir / "prediction_examples.png", dpi=200, bbox_inches="tight")
    plt.show()
    plt.close()

    print(f"预测结果图已保存到: {output_dir / 'prediction_examples.png'}")


if __name__ == "__main__":
    main()