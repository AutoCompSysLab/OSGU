<div align="center">

# OSGU: Object-Centric Dynamic 3D Scene Graph Update

**Chan-Young Park**<sup>1†</sup>, **Su-Ji Jang**<sup>1†</sup>, and **Ue-Hwan Kim**<sup>1,2*</sup>

<sup>1</sup>Department of AI, Gwangju Institute of Science and Technology (GIST), Gwangju, Republic of Korea<br>
<sup>2</sup>GIST InnoCORE AI-Nano Convergence Institute for Early Detection of Neurodegenerative Diseases, GIST, Gwangju, Republic of Korea<br>
<sub><sup>†</sup>Equal contribution &nbsp;&nbsp; <sup>*</sup>Corresponding author: <code>uehwan@gist.ac.kr</code></sub>

*14th International Conference on Robot Intelligence Technology and Applications (RiTA 2026)*

[![Conference](https://img.shields.io/badge/RiTA-2026-1f6feb?style=flat-square)](#citation)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](#setup)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

<br>

<img src="assets/Framework_overview.png" alt="Overview of OSGU" width="880"/>

</div>

## Overview

Official implementation of **OSGU**, an object-centric framework that formulates dynamic 3D scene graph (3DSG) update as object-level graph editing. Instead of rebuilding a dense map and comparing frames, OSGU associates objects across views and edits only the nodes and relations affected by a change. This repository contains the two stages evaluated on AI2-THOR FloorPlan scenes:

- **Initial scene graph generation** ([`run_initial_scene_graph.py`](run_initial_scene_graph.py), [`mapping/`](mapping)): Builds an open-vocabulary 3DSG from an RGB-D sequence. Per-pixel instance features from IGGT give multi-view consistent object association; objects are detected on selected keyframes, merged in 3D, labeled, and connected by relation edges.
- **Scene graph update** ([`run_scene_graph_update.py`](run_scene_graph_update.py), [`scene_update/`](scene_update)): Takes the initial 3DSG and a new observation sequence, matches new detections against existing nodes, and reports which objects **disappeared** and which **appeared**, leaving unchanged nodes untouched.

## Setup

```bash
git clone https://github.com/AutoCompSysLab/OSGU.git
cd OSGU

conda env create -f environment.yml
conda activate OSGU

# Fetch IGGT and Alpha-CLIP (not redistributed here) and apply patches/iggt.patch
bash scripts/setup_third_party.sh
```

Download the pretrained weights into `checkpoint/`:

| File | Source |
|---|---|
| `checkpoint/iggt_checkpoint.pth` | [IGGT](https://huggingface.co/lifuguan/IGGT_official) |
| `checkpoint/sam2.1_hiera_large.pt` | [SAM 2.1](https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt) |
| `checkpoint/clip_l14_grit20m_fultune_2xe.pth` | [Alpha-CLIP model zoo](https://github.com/SunzeY/AlphaCLIP/blob/main/model-zoo.md) |

[LLMDet](https://huggingface.co/iSEE-Laboratory/llmdet_large) and OpenCLIP ViT-H-14 weights are downloaded automatically on first use.

The pipeline calls the OpenAI API for keyframe tagging and object classification:

```bash
export OPENAI_API_KEY=<your key>
```

## Dataset

Experiments use RGB-D sequences rendered from [AI2-THOR](https://github.com/allenai/ai2thor) FloorPlan scenes: one sequence of the original scene and one captured after objects are removed, added, or relocated. Please follow the AI2-THOR guide to render the sequences, then arrange them as:

```text
data/
├── cam_params_AI2THOR.json        # {"camera": {"w", "h", "fx", "fy", "cx", "cy", "scale"}}
└── FloorPlan/
    ├── results/                   # initial sequence:  frame000000.jpg, depth000000.png, ...
    ├── traj.txt                   # one camera-to-world pose per line (16 floats, row-major 4x4)
    ├── next_results/              # sequence after the scene change (same naming)
    └── next_traj.txt
```

Depth images are 16-bit PNGs; `scale` converts stored values to meters (e.g. `1000` for millimeters). The dataset root defaults to `./data` and can be changed with:

```bash
export OSGU_DATA_ROOT=/path/to/data
```

## Usage

**1. Initial scene graph generation**

```bash
bash scripts/run_initial.sh                 # -> outputs/initial/FloorPlan
# or
python run_initial_scene_graph.py --dataset ai2thor --save_dir outputs/initial/FloorPlan
```

Main outputs: `FloorPlan_nodes_classified.json` (object nodes), `FloorPlan_semantic_edges.json` (relations), `FloorPlan_objects_final.glb` (colored object point cloud), and `RGB_D_for_next/` (keyframes reused by the update stage).

**2. Scene graph update**

```bash
bash scripts/run_update.sh                  # -> outputs/update/FloorPlan
# or
python run_scene_graph_update.py \
    --before_scene_dir outputs/initial/FloorPlan \
    --new_target_dir   $OSGU_DATA_ROOT/FloorPlan \
    --save_dir         outputs/update/FloorPlan
```

Main outputs: `disappeared_summary.json`, `appeared_3d_objects/summary.json`, `alive_flags.json`, and `FloorPlan_change_combined.glb` for visualization.

Both scripts take `GPU=<id>` to select a device (default `0`). Thresholds live in [`mapping/pipeline_config.py`](mapping/pipeline_config.py) and [`scene_update/config.py`](scene_update/config.py). Because keyframe tagging and classification use a VLM, results can vary slightly between runs.

## Citation

If you find this code useful in your research, please consider citing:

```bibtex
@inproceedings{park2026osgu,
  title     = {Object-Centric Dynamic 3D Scene Graph Update},
  author    = {Park, Chan-Young and Jang, Su-Ji and Kim, Ue-Hwan},
  booktitle = {Proceedings of the 14th International Conference on Robot Intelligence Technology and Applications (RiTA)},
  year      = {2026},
  address   = {Daejeon, Republic of Korea}
}
```

## Acknowledgements & License

Built upon [IGGT](https://github.com/lifuguan/IGGT_official), [VGGT](https://github.com/facebookresearch/vggt), [SAM 2](https://github.com/facebookresearch/sam2), [LLMDet](https://github.com/iSEE-Laboratory/LLMDet), [Alpha-CLIP](https://github.com/SunzeY/AlphaCLIP), [ConceptGraphs](https://github.com/concept-graphs/concept-graphs), and [AI2-THOR](https://github.com/allenai/ai2thor).  
The code in this repository is released under the [MIT License](LICENSE). Third-party code and pretrained weights fetched during setup (IGGT, VGGT, SAM 2, Alpha-CLIP, LLMDet) are not part of this repository and remain subject to their own licenses; `patches/iggt.patch` is a derivative of IGGT and follows the IGGT license.
