# Mine-DiffIR
Diffusion-model-based Image Restoration for Reliable Perception of Autonomous Bulldozers in Complex Mining Environments

## 📋 Overview

**Mine-DiffIR** is an enhanced diffusion-based image restoration model built upon the foundation of [DiffUIR](https://github.com/iSEE-Laboratory/DiffUIR). Reliable image restoration under adverse visual conditions such as dust, fog, sunlight, and rain is essential for reliable perception of autonomous bulldozer in open-pit mines. However, universal, high-quality image restoration remains challenging because different degradations vary substantially and often occur in coupled, spatially non-uniform forms. To address this problem, this study proposes Mine-DiffIR.

## 📁 Project Structure

```
Mine-DiffIR/
├── mine_diffir/                    # Core module
│   ├── core/                       # Proposed innovations
│   │   ├── gcf_module.py           # Gate-Controlled Fusion 
│   │   ├── sdaf_module.py          # Spatial Degradation-Aware Features
│   │   ├── diffusion_scheduler.py  # Custom noise scheduler
│   │   └── unet_mine.py            # Enhanced UNet
│   ├── visualization/              # Visualization tools
│   └── utils/                      # Utility functions
├── configs/                        # Configuration files
├── scripts/                        # Experiment scripts
├── data/                           # Data loading
├── metrics/                        # Evaluation metrics
├── train.py                        # Training script
├── test.py                         # Testing script
└── README.md

## 📝 Citation

If you use Mine-DiffIR in your research, please cite our paper

---

## 🔗 Acknowledgements
Our code framework is built upon [DiffUIR](https://github.com/iSEE-Laboratory/DiffUIR) and [RDDM](https://github.com/nachifur/RDDM) . We would like to express our sincere gratitude to the authors.
