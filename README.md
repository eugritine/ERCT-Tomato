<div align="center">

# ERCT-Tomato

**Channel-wise error correction for robust RGB–NIR fusion in tomato virus screening**

[Overview](#overview) · [Architecture](#architecture) · [Validation results](#validation-results) · [Reproduction guide](#reproduction-guide) · [Data and licenses](#data-and-licenses)

</div>

## Overview

An 800 nm near-infrared (NIR) image can show leaf outlines that blend into the greenhouse background in RGB. Noise can obscure leaf texture while leaving edges visible. Reducing the weight of the entire NIR branch also weakens those edges.

Evidence-Retaining Conditional Error Correction (ERCT) uses the paired RGB image and quality statistics from both images to estimate a correction for each NIR feature channel. The classifier learns separate weights for **the measured feature and its signed correction**.

We evaluated six fusion methods for tomato brown rugose fruit virus (ToBRFV) screening. On the validation set, only ERCT achieved a higher mean macro F1 than RGB alone on the original images and at **all 10 levels of NIR degradation**. At the highest noise level, ERCT scored **83.47%**, compared with **81.64%** for RGB alone and **70.35%** for direct concatenation.

## Architecture

[![ERCT architecture. A shared EfficientNet-B0 encodes the RGB and NIR images. The error model estimates a correction for each NIR channel. The classifier uses both the original measurement and its correction.](docs/erct-architecture-en.png)](docs/erct-architecture-en.png)

**Figure 2.** In the `full` model, blue arrows trace RGB features, orange arrows trace NIR measurements and corrections, and gray arrows show error estimation and classification.

### 1. Extract features from both images

The two cameras have different fields of view, so the same leaf may appear at different pixel positions. ERCT encodes each view independently and combines the resulting plant-level features.

- **Inputs.** Each pair shows the same plant on the same day. The preprocessing pipeline resizes each image while preserving its aspect ratio, centers it on a black 224 × 224 canvas, and replicates the grayscale NIR channel three times. It measures image quality before normalizing pixels with per-channel means and standard deviations from the original training images of each modality.
- **Shared encoder.** Both views pass through the same frozen EfficientNet-B0 pretrained on ImageNet. Global average pooling (GAP) reduces each 7 × 7 × 1,280 feature map to a vector of length 1,280. For each modality, the pipeline subtracts the global training feature mean and divides by the training feature range. The resulting vectors are the RGB features `r` and the measured NIR features `n`.

### 2. Estimate and correct NIR errors

ERCT computes five statistics over each padded image on a 0–1 intensity scale.

- **Brightness and contrast** are the mean and standard deviation of grayscale intensity.
- **Local variation** is the sum of two mean absolute differences, one between horizontally adjacent pixels and one between vertically adjacent pixels.
- **Dark and bright pixel fractions** count the proportions of pixels at or below 1/255 and at or above 254/255, respectively.

The pipeline standardizes these statistics using original, noisy, and blurred training images. The ten values from the two images form `q`. Two flags `m` indicate which images are available. Both flags are set to one for the complete pairs used in the study.

| Stage | Operation | Purpose |
|:--|:--|:--|
| Conditioning | Concatenate `[r, q, m]` into 1,292 values | Supply the error model and classifier with RGB features, image quality, and availability. |
| Parameter estimation | 1,292 → 128 → ReLU → 6,400 | Predict five parameters for each of the 1,280 NIR channels. |
| Error model | Reference μ, bias b, reference error variance P, measurement error variance R, and error correlation ρ | Apply Softplus and add 0.0001 to keep each variance positive. Scale the tanh output by 0.95 to bound the correlation. |
| Channel correction | Compute the gain K from the two variances and their covariance | Combine the reference with the bias-corrected measurement to obtain `estimate`. |

The [implementation](erct/model.py) splits the network output into `[μ, u_P, u_R, b, u_ρ]` before applying the transformations. NIR quality statistics enter the error model through `q`. The measured vector `n` enters the correction step and the classifier.

### 3. Classify the measurement and its correction together

The classifier receives both the measurement `n` and the signed correction `δ = estimate − n` (`transport` in the code). This distinguishes measurements that reach the same estimate from opposite directions.

A linear layer maps the **3,852** values in `[r, n, δ, q, m]` to two scores. The higher score determines the predicted class, healthy or infected. The model has **998,810 trainable parameters**, with 991,104 in the error model and 7,706 in the classifier.

During training, the original NIR features from the same observation serve as the target for the error model. The loss combines classification cross-entropy with the joint negative log-likelihood of the errors, weighted by 0.05. At inference, ERCT needs only the current RGB–NIR pair.

[Preprocessing](erct/pixels.py) · [Shared encoder](erct/encoder.py) · [Correction, fusion, and loss](erct/model.py) · [Training loop](erct/engine.py)

<details>
<summary><b>Check tensor shapes and correction direction</b></summary>

This example uses random tensors in place of encoder outputs. Run it from the repository root after [installing the dependencies](#install-the-dependencies).

```python
import torch
from erct.model import ConditionalErrorTransport

model = ConditionalErrorTransport(variant="full").eval()
r, n = torch.randn(2, 1280), torch.randn(2, 1280)
quality = [torch.randn(2, 5), torch.randn(2, 5)]
present = torch.ones(2, 2, dtype=torch.bool)

with torch.no_grad():
    out = model([r, n], quality, present)
    torch.testing.assert_close(out["transport"], out["estimate"] - n)
    fused = torch.cat([r, n, out["transport"], *quality, present.float()], dim=1)
    torch.testing.assert_close(model.classifier(fused), out["logits"])

print(fused.shape, out["logits"].shape)  # torch.Size([2, 3852]) torch.Size([2, 2])
```

</details>

## Validation results

The validation set contains **338 image pairs from 33 plants**. We kept RGB fixed and applied each degradation separately to the NIR image. The [evaluation code](erct/data.py) uses five standard deviations for Gaussian noise (0.02, 0.05, 0.10, 0.20, 0.30 on a 0–1 scale) and five for Gaussian blur (0.5, 1, 2, 3, 5 pixels).

The table summarizes **macro F1 (%)** from Figure 6 of the paper. Each score is the mean of three training runs. The degraded mean weights all ten levels equally and excludes the original images. The last column counts the levels at which a method's mean score exceeded the RGB-only baseline.

| Method | Original | Noise σ = 0.30 | Blur σ = 5 px | Degraded mean | Levels above RGB |
|:--|--:|--:|--:|--:|--:|
| RGB only | 81.64 | 81.64 | 81.64 | 81.64 | Baseline |
| Direct concatenation | **87.46** | 70.35 | 80.79 | 81.75 | 6/10 |
| QMF | 83.38 | 79.97 | 81.02 | 81.22 | 3/10 |
| PDF | 85.68 | 77.42 | 81.65 | 81.59 | 6/10 |
| CoRiM | 85.48 | 72.74 | 81.56 | 80.67 | 4/10 |
| TCVC | 85.94 | 80.73 | 68.15 | 80.55 | 5/10 |
| **ERCT** | 84.58 | **83.47** | **83.01** | **83.99** | **10/10** |

Direct concatenation scored highest on the original pairs. At the highest noise level, ERCT exceeded RGB alone by **1.83 percentage points**. Among the 188 validation pairs from infected plants, ERCT missed **58 fewer pairs per run** on average than direct concatenation.

Across the ten levels, ERCT gained **2.35 percentage points** over RGB alone. A paired bootstrap with 10,000 resamples at the plant level gave a 99% confidence interval of [−3.99, 9.31] percentage points for this mean gain.

<details>
<summary><b>Table 3. Validation accuracy, macro F1, and AUROC for five fusion methods</b></summary>

Accuracy and macro F1 are percentages. The drop in macro F1 is in percentage points (pp). Values after ± are sample standard deviations across three runs. Bold marks the best value in each column.

| Method | Original accuracy ↑ | Original F1 ↑ | Degraded accuracy ↑ | Degraded F1 ↑ | Drop (pp) ↓ | Degraded AUROC ↑ |
|:--|--:|--:|--:|--:|--:|--:|
| QMF (ICML 2023) | 83.43 | 83.38 ± 0.01 | 81.37 | 81.22 ± 0.13 | 2.16 | 0.9028 |
| PDF (ICML 2024) | 85.70 | 85.68 ± 0.61 | 81.79 | 81.59 ± 0.12 | 4.08 | 0.9085 |
| CoRiM (CVPR 2026) | 85.50 | 85.48 ± 0.30 | 80.94 | 80.67 ± 0.20 | 4.81 | 0.9027 |
| TCVC (Neurocomputing 2025) | **86.00** | **85.94 ± 0.54** | 80.78 | 80.55 ± 1.18 | 5.39 | 0.9105 |
| **ERCT** | 84.71 | 84.58 ± 0.56 | **84.14** | **83.99 ± 1.05** | **0.59** | **0.9195** |

</details>

## Reproduction guide

The CPU implementation supports ERCT and eight comparison configurations. The examples cover ERCT, RGB only, NIR only, and direct concatenation. The scores for QMF, PDF, CoRiM, and TCVC come from the paper and use separate implementations. CPU results may differ slightly from the paper's GPU runs.

### Install the dependencies

The experiments used Python 3.10.12. The tests use synthetic inputs and the bundled split file.

```bash
git clone https://github.com/eugritine/ERCT-Tomato.git
cd ERCT-Tomato
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### Prepare the images and encoder weights

```bash
mkdir -p data weights
```

Download `TOBRFV-LMID.zip` from [Zenodo](https://doi.org/10.5281/zenodo.17244968). Save the original archive as `data/TOBRFV-LMID.zip` without extracting or repacking it. Then download the pretrained EfficientNet-B0 weights and build the feature cache.

```bash
curl -fL https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth \
  -o weights/efficientnet_b0.pth
python -m erct prepare --archive data/TOBRFV-LMID.zip --weight weights/efficientnet_b0.pth
```

The preparation step verifies the SHA-256 checksums of the archive and weights, reads the [fixed split](erct/split.json), and saves the features to `runs/features.pt`. It fits all normalization parameters on the training set.

**Table 1.** Each plant belongs to one subset across all observation dates. Each image pair inherits the plant's healthy or infected label from the dataset.

| Subset | Plants | Healthy pairs | Infected pairs | Total pairs |
|:--|--:|--:|--:|--:|
| Training | 100 | 462 | 523 | 985 |
| Validation | 33 | 150 | 188 | 338 |
| Test | 34 | 151 | 187 | 338 |
| **Total** | **167** | **763** | **898** | **1,661** |

The split file and CLI cover training and validation. The paper reports the held-out test subset.

### Train and evaluate

Run three training steps on the cached features to check the pipeline.

```bash
python -m erct train --steps 3 --out runs/check
```

For the full comparison, train each model for 2,330 updates with each of the three seeds. Training cycles through original, noisy (σ = 0.10), and blurred (σ = 1 pixel) NIR images using Adam with AMSGrad.

```bash
python -m erct train --roles full RGB_only NIR_only raw_concat --seeds 17 29 43
python -m erct.summary --roles full RGB_only NIR_only raw_concat
```

Each run writes two files to `runs/experiments/<role>/seed<seed>_step<steps>/`.

- `model.pt` contains the learned weights and preprocessing statistics.
- `metrics.json` records accuracy, macro F1, class recall, and a confusion matrix for each condition. Rows represent true classes and columns represent predictions, with healthy first and infected second.

The summary command reads the three full runs for each requested model and reports macro F1 as a percentage. To repeat an experiment, pass the same new `--out` directory to both the training and summary commands.

<details>
<summary><b>All nine model configurations</b></summary>

| Argument to `--roles` | Configuration |
|:--|:--|
| `full` | ERCT with measured NIR features and signed corrections |
| `RGB_only` | Linear classifier on RGB features |
| `NIR_only` | Linear classifier on NIR features |
| `raw_concat` | Direct concatenation of both feature vectors, quality statistics, and availability flags |
| `mean_only` | Pass only the corrected NIR estimate from the NIR branch to the classifier |
| `zero_C_widened` | Fix the error covariance at zero and widen the hidden layer |
| `no_NLL` | Train the full architecture with classification loss alone |
| `raw_capacity` | Multilayer perceptron with a trainable parameter count similar to ERCT |
| `raw_shared_aux` | Use the same auxiliary error loss and classify the measured features together with the hidden representation of the conditioning network |

</details>

## Data and licenses

- **Code.** The source code is available under the [MIT License](LICENSE).
- **Images and split indices.** The input examples in Figure 2 come from the [ToBRFV-Longitudinal Multispectral Image Dataset](https://doi.org/10.5281/zenodo.17244968) by Yılmaz et al. (Zenodo, 2026, version 1). We resized the two examples for the diagram and derived the split indices by matching observations and grouping them by plant. The images and derived indices are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Please cite the original dataset when using these data.
- **Pretrained weights.** The preparation instructions use the [official PyTorch EfficientNet-B0 weights](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth). The dataset, weights, and generated feature cache stay on your machine.
