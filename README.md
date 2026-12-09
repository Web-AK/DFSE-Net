# DFSE-Net

Dynamic Local Discrepancy Meets Frequency-Guided Sparse Experts for
Infrared Small Target Detection

## Datasets

DFSE-Net is evaluated on four infrared small target detection
benchmarks:

1.  **SIRST3**: A combined benchmark constructed from SIRST, NUDT-SIRST,
    and IRSTD-1K. Dataset preparation and download instructions are
    available in the [LESPS
    repository](https://github.com/XinyiYing/LESPS).
2.  **NUAA-SIRST**: The paper uses the name NUAA-SIRST. The upstream
    dataset repository provides the dataset under the name
    [SIRST](https://github.com/YimianDai/sirst).
3.  **NUDT-SIRST**: [Download
    dataset](https://pan.baidu.com/s/1WdA_yOHDnIiyj4C9SbW_Kg?pwd=nudt)
    (extraction code: `nudt`).
4.  **IRSTD-1k**: [Download
    dataset](https://drive.google.com/file/d/1JoGDGF96v4CncKZprDnoIor0k1opaLZa/view).

### Dataset Preparation

-   Use the official training and testing splits for each dataset,
    following the experimental protocol in the paper.
-   Keep infrared images and their corresponding pixel-level masks
    correctly paired.
-   For SIRST3, refer to the dataset preparation instructions in the
    [LESPS repository](https://github.com/XinyiYing/LESPS).
-   Make sure the dataset paths in your data-loading code point to the
    directories containing the images, masks, and split files.

## Getting Started

### 1. Environment Setup

Create and activate a Python environment, then install a PyTorch build
compatible with your CUDA version. See the [official PyTorch
installation guide](https://pytorch.org/get-started/locally/) for the
appropriate command.

Install the additional dependencies:

``` bash
pip install numpy einops pytorch-wavelets thop
```

### 2. Project Structure

Place the three model files in the same project directory:

``` text
DFSE-Net/
├── DFEM.py       # Dynamic Feature Enhancement Module
├── FGSEF.py      # Frequency-Guided Sparse Expert Fusion
└── DFSENet.py    # Complete DFSE-Net architecture
```

### 3. Run the Model

The following example creates the model and performs a forward pass with
a batch of input images:

``` python
import torch
from DFSENet import DFSENet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DFSENet(
    num_experts=4,
    top_k=2
).to(device)

images = torch.randn(1, 3, 256, 256).to(device)

model.eval()
with torch.no_grad():
    logits = model(images)
    probabilities = torch.sigmoid(logits)

print("Logits shape:", logits.shape)
print("Probability map shape:", probabilities.shape)
```

The model returns segmentation logits. Apply `sigmoid` to obtain the
target probability map.

### 4. Training Configuration

The following settings are reported in the DFSE-Net paper and can be
used as a reference when implementing the training pipeline:

  Setting                          Value
  ----------------------- --------------
  Epochs                            1000
  Optimizer                        AdamW
  Batch size                          16
  Initial learning rate             1e-3
  Weight decay                      1e-2
  Random seed                         42
  Loss function             SoftIoU loss

The provided files define the model architecture. A dataset loader and
training, testing, and evaluation scripts should be connected to your
own experimental pipeline.
