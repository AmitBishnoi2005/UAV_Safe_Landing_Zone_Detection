<p align="center">
  <img src="assets/banner.svg" alt="AeroSafe UAV — Emergency Landing Zone Detection" width="100%" />
</p>

<p align="center">
  <a href="#-live-flight-hud"><kbd>&nbsp;LIVE HUD&nbsp;</kbd></a>
  &nbsp;
  <a href="#-how-it-works"><kbd>&nbsp;PIPELINE&nbsp;</kbd></a>
  &nbsp;
  <a href="#-visual-results"><kbd>&nbsp;RESULTS&nbsp;</kbd></a>
  &nbsp;
  <a href="#-quick-launch"><kbd>&nbsp;LAUNCH APP&nbsp;</kbd></a>
  &nbsp;
  <a href="#-technical-details"><kbd>&nbsp;SPECS &amp; PAPER&nbsp;</kbd></a>
</p>

<p align="center">
  <b>Single-camera emergency landing zone finder for UAVs — turning blurry 80×80 aerial frames into verified touchdown coordinates in three stages.</b>
</p>

---

### Mission Telemetry (Frame `000.jpg`)

| Decision | Max Safe Radius | Landing Coordinates | Safe Area Ratio | 2D DFT Sharpness |
| :---: | :---: | :---: | :---: | :---: |
| **`SAFE TO LAND`** | **`103 px`** | **`(117, 113)`** | **`87.5%`** | **`1314`** |
| <sub>Threshold: 22 px</sub> | <sub>Largest inscribable circle</sub> | <sub>Center (X, Y)</sub> | <sub>Cleaned binary mask</sub> | <sub>High-freq energy</sub> |

---

## Live Flight HUD

<p align="center">
  <img src="results/05_webapp_dashboard.png" alt="AeroSafe UAV Interactive Streamlit Dashboard" width="100%" />
</p>

> **Real-time controls built into `app.py`:** Switch between any of the 400 dataset frames or upload your own aerial image — toggle **4× Super-Resolution**, **LAB-CLAHE**, and **Bilateral Filtering** live, and dial in the **Morphological Kernel** (`7 px`) and **Minimum Safe Radius** (`22 px`) to watch the safe zone update instantly.

---

## Why This Exists

| Without AeroSafe | With AeroSafe |
| :--- | :--- |
| LiDAR and depth cameras are too expensive and heavy for commercial drones. | Runs purely on a **single RGB camera feed** with lightweight software. |
| High-altitude aerial frames turn blurry, breaking standard segmentation models. | **4× Super-Resolution** sharpens `80×80` frames to `320×320` before segmentation. |
| Raw neural masks leave pinholes, stray pixels, and unsafe tiny gaps. | **Morphological Cleanup + Distance Transform** locks onto the **single largest safe circle**. |

---

## How It Works

```mermaid
flowchart LR
    A["80×80 Aerial Frame<br/>(Low-Res Input)"] --> B["Stage 1<br/>Fast-SRGAN 4× SR<br/>Bilateral + LAB-CLAHE"]
    B --> C["2D DFT Spectrum<br/>(Sharpness Check)"]
    B --> D["Stage 2<br/>UNet++ Segmentation<br/>(Safe vs. Unsafe)"]
    D --> E["Stage 3<br/>Morph Closing/Opening<br/>+ Distance Transform"]
    E --> F["SAFE TO LAND<br/>Center (X, Y) + Max Radius"]

    classDef input fill:#240810,stroke:#F2D7D3,stroke-width:1.5px,color:#F2D7D3
    classDef stage fill:#4A1622,stroke:#1EC888,stroke-width:2px,color:#FFFFFF
    classDef diag fill:#2D0B15,stroke:#F2D7D3,stroke-width:1.2px,color:#F2D7D3
    classDef out fill:#1EC888,stroke:#240810,stroke-width:2px,color:#1A080D

    class A input
    class B,D,E stage
    class C diag
    class F out
```

---

## Visual Results

<table width="100%">
  <tr>
    <td width="50%" align="center">
      <img src="results/01_dataset_binary_mapping.png" width="100%" alt="Dataset Binary Mapping" />
      <br /><sub><b>01</b> · Dataset Semantic → Binary Safe/Unsafe Mapping</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/02_ip_preprocessing_fft.png" width="100%" alt="Preprocessing and FFT Spectrum" />
      <br /><sub><b>02</b> · Spatial Enhancement &amp; 2D DFT Frequency Spectrum</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="results/03_training_curves.png" width="100%" alt="Training Curves" />
      <br /><sub><b>03</b> · Training &amp; Validation Curves (Best IoU: 67.32%)</sub>
    </td>
    <td width="50%" align="center">
      <img src="results/04_final_pipeline_results.png" width="100%" alt="Final Pipeline Results" />
      <br /><sub><b>04</b> · Final Pipeline &amp; Ablation Study Comparisons</sub>
    </td>
  </tr>
</table>

---

## Quick Launch

Pre-trained model weights ship right inside `models/` — you can launch the HUD and test **Upload Custom Image** without downloading the dataset.

```bash
git clone [https://github.com/AmitBishnoi2005/UAV_Safe_Landing_Zone_Detection.git](https://github.com/AmitBishnoi2005/UAV_Safe_Landing_Zone_Detection.git)
cd UAV_Safe_Landing_Zone_Detection
pip install streamlit torch torchvision opencv-python numpy matplotlib
streamlit run app.py
```

---

## Technical Details

<details>
  <summary><b>Benchmark Comparison — Our Implementation vs. Reference Paper</b></summary>
  <br />

  | Metric | Our Implementation (`semantic_drone_dataset`, 400 imgs) | Reference Paper (UAVid subset, 990 imgs) |
  | :--- | :---: | :---: |
  | **Best Validation IoU** | **`67.32%`** | `91.75%` *(UNet++)* |
  | **Validation Accuracy** | — | `93.33%` *(UNet++)* |
  | **Super-Res PSNR** | **`24.76 dB`** | `21.55 dB` *(Fast-SRGAN)* |
  | **Super-Res SSIM** | **`0.7144`** | `0.6584` *(Fast-SRGAN)* |

  <sub>Reference paper (PDF included in repo): A. Benjwala, P. Uday, A. Vadduri, and A. Paid, <i>"Safe Landing Zone Detection for UAVs using Image Segmentation and Super Resolution,"</i> 18th International Conference on Machine Vision Applications (MVA), Hamamatsu, Japan, July 23–25, 2023.</sub>
</details>

<details>
  <summary><b>Dataset Layout (Excluded from Git via <code>.gitignore</code>)</b></summary>
  <br />

  Place the 400-image **Semantic Drone Dataset** locally at:

  ```text
  dataset/
  └── semantic_drone_dataset/
      ├── original_images/          # 400 RGB aerial images
      ├── label_images_semantic/    # 400 pixel-wise semantic masks
      └── RGB_color_image_masks/    # 400 colorized masks
  ```
</details>

<details>
  <summary><b>Repository Map</b></summary>
  <br />

  ```text
  UAV_Safe_Landing_Zone_Detection/
  ├── assets/banner.svg                       # Animated Flight-HUD README banner
  ├── app.py                                  # Interactive Streamlit dashboard
  ├── UAV_Safe_Landing_Zone_Detection.ipynb   # Training, FFT & ablation notebook
  ├── about dataset and more.txt              # Dataset notes
  ├── models/
  │   ├── uav_sr_model.pth                    # Trained 4× Fast-SRGAN weights
  │   └── uav_unetpp_model.pth                # Trained UNet++ weights
  └── results/
      ├── 01_dataset_binary_mapping.png
      ├── 02_ip_preprocessing_fft.png
      ├── 03_training_curves.png
      ├── 04_final_pipeline_results.png
      └── 05_webapp_dashboard.png
  ```
</details>

---

<p align="center">
  Built for <b>UAI501 — Image Processing</b> · Thapar Institute of Engineering and Technology, Patiala<br />
  <a href="https://github.com/AmitBishnoi2005"><b>@AmitBishnoi2005</b></a>
</p>