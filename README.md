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
conda create -n PAL python=3.8 
conda activate PAL 
pip install torch==1.13.1+cu116 torchvision==0.14.1+cu116 torchaudio==0.13.1 --extra-index-url https://download.pytorch.org/whl/cu116
pip install segmentation_models_pytorch -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install PyWavelets -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install scikit-image -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install albumentations==1.3.0 -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install scikit-learn matplotlib thop h5py SimpleITK scikit-image medpy yacs torchinfo
```

### 2. Project Structure

Place the three model files in the same project directory:

``` text
model/DFSE/
```

### 3. Run the Model

The following example creates the model and performs a forward pass with
a batch of input images:

``` python
python train_model.py
python test_model.py
python cal_mIoU_and_nIoU.py
python cal_PD_and_Fa.py
```

### 4. Training Configuration

The following training settings are adopted in our experiments:

| Setting | Value |
|:---|:---:|
| Epochs | 1000 |
| Optimizer | AdamW |
| Batch size | 16 |
| Initial learning rate | 1e-3 |
| Weight decay | 1e-2 |
| Random seed | 42 |
| Loss function | SoftIoU loss |

The model is trained independently on each dataset using the official training and testing splits.
