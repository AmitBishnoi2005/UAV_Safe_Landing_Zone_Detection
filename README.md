# AeroSafe UAV — Emergency Landing Zone Detection

![Python](https://img.shields.io/badge/Python-3.11-1EC888?style=flat-square&labelColor=4A1622)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-1EC888?style=flat-square&labelColor=4A1622)
![OpenCV](https://img.shields.io/badge/OpenCV-Image%20Processing-1EC888?style=flat-square&labelColor=4A1622)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-1EC888?style=flat-square&labelColor=4A1622)

An end-to-end computer vision and classical image processing system that identifies safe emergency landing zones for Unmanned Aerial Vehicles (UAVs) from aerial imagery—combining **4× Super-Resolution**, **UNet++ semantic segmentation**, **frequency/spatial enhancement**, and **Euclidean Distance Transform** post-processing inside an interactive Streamlit dashboard.

---

## Live Dashboard Preview

![AeroSafe UAV Streamlit Dashboard](results/05_webapp_dashboard.png)

*Example run on dataset frame `000.jpg` with 4× Super-Resolution, LAB-CLAHE, and Bilateral filtering enabled (Morphological Kernel: `7 px`, Minimum Safe Radius: `22 px`):*
- **Decision:** `SAFE TO LAND`
- **Max Safe Radius:** `103 px`
- **Optimal Landing Coordinates (X, Y):** `(117, 113)`
- **Safe Area Ratio:** `87.5%` (cleaned binary mask)
- **2D DFT Sharpness (High-Frequency Energy):** `1314`

---

## Problem Statement

Commercial UAVs flying over urban environments face crash risks during system failures or loss of control. Depth sensors and LiDAR are often too heavy or expensive for lightweight drones, while standard single-camera models struggle with low-resolution aerial frames captured at high altitudes.

**AeroSafe UAV** addresses this with a single-camera software pipeline that enhances low-resolution inputs, classifies every pixel as **safe** or **unsafe** for landing, removes segmentation noise morphologically, and computes the largest unobstructed circular touchdown zone along with its exact center coordinates.

---

## Pipeline Overview

```text
Low-Resolution Aerial Frame (80×80)
          │
          ▼
Stage 1: Preprocessing & 4× Super-Resolution
  • Fast-SRGAN upscaling (80×80 → 320×320)
  • Bilateral edge-preserving filter
  • LAB color space + CLAHE contrast enhancement
  • 2D DFT magnitude spectrum inspection (sharpness / high-frequency energy)
          │
          ▼
Stage 2: Semantic Segmentation
  • UNet++ binary segmentation (Safe vs. Not Safe pixel mask)
          │
          ▼
Stage 3: Morphological Cleanup & Target Localization
  • Morphological Closing & Opening (removes holes and isolated noise)
  • Euclidean Distance Transform to find the largest inscribable circle
  • Threshold check against minimum required safe landing radius
          │
          ▼
Output: Landing Decision + Optimal (X, Y) Coordinates + Safe Radius (px)
```

---

## Key Results

### Implementation Metrics (`semantic_drone_dataset`, 400 images)

| Metric | Value | Notes |
| --- | --- | --- |
| **Best Validation IoU** | `67.32%` | UNet++ binary safe/unsafe mask |
| **Super-Resolution PSNR** | `24.76 dB` | Fast-SRGAN 4× upscaling (`80×80 → 320×320`) |
| **Super-Resolution SSIM** | `0.7144` | Structural similarity vs. HR ground truth |

### Generated Result Visuals

| Dataset Binary Mapping | Preprocessing & 2D FFT Spectrum |
| :---: | :---: |
| ![Dataset Binary Mapping](results/01_dataset_binary_mapping.png) | ![Preprocessing and FFT](results/02_ip_preprocessing_fft.png) |

| Training Curves | Final Pipeline & Ablation Results |
| :---: | :---: |
| ![Training Curves](results/03_training_curves.png) | ![Final Pipeline Results](results/04_final_pipeline_results.png) |

---

## Interactive Web App (`app.py`)

The Streamlit dashboard provides real-time inspection and tuning across four synchronized diagnostic panels:

- **Input Sources:** Pick any frame from the local 400-image dataset or switch to **Upload Custom Image** to test your own aerial photos (works without downloading the dataset).
- **Toggleable Processing Stages:**
  - `4x Super-Resolution (80x80 → 320x320)`
  - `LAB Color Space + CLAHE`
  - `Bilateral Edge-Preserving Filter`
- **Adjustable Post-Processing Sliders:**
  - `Morphological Kernel Size (px)` — controls noise-removal strength
  - `Minimum Safe Radius Threshold (px)` — sets the `SAFE TO LAND` cutoff
- **4-Panel Visual Diagnostics:**
  1. **Stage 1: 4× Super-Resolution** (`Bilateral + LAB-CLAHE + SR`)
  2. **2D DFT Spectrum** (centered magnitude & high-frequency energy readout)
  3. **Stage 2+3: Morph Safe Mask** (`UNet++` + closing/opening cleanup)
  4. **Stage 3: Optimal Landing Zone** (largest inscribable circle & landing crosshair)

---

## Repository Structure

```text
UAV_Safe_Landing_Zone_Detection/
├── app.py                               # Interactive Streamlit web dashboard
├── UAV_Safe_Landing_Zone_Detection.ipynb# Training, evaluation & ablation notebook
├── about dataset and more.txt           # Dataset notes
├── Safe_Landing_Zone_Detection_for_UAVs_using_Image_Segmentation_and_Super_Resolution.pdf
├── .gitignore                           # Excludes raw dataset/ folder
├── models/
│   ├── uav_sr_model.pth                 # Trained 4× Super-Resolution weights
│   └── uav_unetpp_model.pth             # Trained UNet++ segmentation weights
└── results/
    ├── 01_dataset_binary_mapping.png
    ├── 02_ip_preprocessing_fft.png
    ├── 03_training_curves.png
    ├── 04_final_pipeline_results.png
    └── 05_webapp_dashboard.png
```

---

## Dataset

The raw `dataset/` directory is excluded via `.gitignore` to keep the repository lightweight. This implementation uses the **Semantic Drone Dataset** (400 aerial images) arranged locally as:

```text
dataset/
└── semantic_drone_dataset/
    ├── original_images/                 # 400 RGB aerial images
    ├── label_images_semantic/           # 400 pixel-wise semantic label masks
    └── RGB_color_image_masks/           # 400 colorized segmentation masks
```

> **Note:** Trained `.pth` weights are included in `models/`, so you can launch the Streamlit app and test **Upload Custom Image** immediately without downloading the dataset. See `about dataset and more.txt` for dataset notes.

---

## How to Run Locally

1. **Clone the repository**
   ```bash
   git clone https://github.com/AmitBishnoi2005/UAV_Safe_Landing_Zone_Detection.git
   cd UAV_Safe_Landing_Zone_Detection
   ```

2. **Install dependencies** (Python 3.11)
   ```bash
   pip install streamlit torch torchvision opencv-python numpy matplotlib
   ```

3. **Launch the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```
   Open `http://localhost:8501` in your browser if it does not open automatically.

4. **Explore training & evaluation (optional)**
   ```bash
   jupyter notebook UAV_Safe_Landing_Zone_Detection.ipynb
   ```

---

## Reference Paper

This project builds on the three-stage architecture introduced in:

> A. Benjwala, P. Uday, A. Vadduri, and A. Paid, *"Safe Landing Zone Detection for UAVs using Image Segmentation and Super Resolution,"* **18th International Conference on Machine Vision Applications (MVA)**, Hamamatsu, Japan, July 23–25, 2023. *(PDF included in this repository.)*

*(Note: The original paper evaluated on a custom-annotated 990-image subset of the UAVid dataset, reporting 21.55 dB PSNR / 0.6584 SSIM for Fast-SRGAN and 93.33% accuracy / 91.75% IoU for UNet++. Our repository adapts and evaluates the pipeline on the 400-image Semantic Drone Dataset with added classical image processing stages and 2D DFT sharpness analysis.)*

---

## Author

**Amit Bishnoi**  
B.E. Artificial Intelligence & Machine Learning — Thapar Institute of Engineering and Technology, Patiala  
Course Project: **UAI501 — Image Processing**  
GitHub: [@AmitBishnoi2005](https://github.com/AmitBishnoi2005)