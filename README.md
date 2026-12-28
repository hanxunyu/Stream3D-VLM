**Note:**
Due to an error in the M-RoPE positional encoding implementation in our original inference code, we failed to detect signs of test-set leakage in our initial experimental results. After concerns were raised in a GitHub issue, we found that the model achieved unusually high scores on the Forward test set. Upon further investigation, we confirmed that an oversight in our data splitting and management process had led to the inadvertent inclusion of Forward test data in the training set.

In light of this issue, we have decided to retract our paper from ECCV 2026. We will fix the inference code, thoroughly review our data splitting procedures, and ensure strict separation between the training and test sets.

<h1 align="center">
  <img src="assets/logo.png" height="48" alt="Stream3D-VLM Logo" align="absmiddle">
  &nbsp;Stream3D-VLM: Online 3D Spatial Understanding with Incremental Geometry Priors
  
</h1>

<p align="center">
    <a href="https://hanxunyu.github.io/" target="_blank">Hanxun Yu<sup>1,2*</sup></a>,
    <a href="https://openreview.net/profile?id=%7EXuan_Qu1" target="_blank">Xuan Qu<sup>1,2*</sup></a>,
    <a href="https://www.kelei.site/" target="_blank">Lei Ke<sup>2</sup></a>,
    <a href="https://cyrilsterling.github.io/" target="_blank">Boqiang Zhang<sup>2</sup></a>,
    <a href="https://w-ted.github.io/" target="_blank">Yuxin Wang<sup>2,3</sup></a>,
    <a href="https://person.zju.edu.cn/en/jkzhu" target="_blank">Jianke Zhu<sup>1,4</sup></a>,
    <a href="https://dongyu888.github.io/" target="_blank">Dong Yu<sup>2</sup></a>
    <br>
    <sup>1</sup>Zhejiang University,
    <sup>2</sup>Tencent Hunyuan,
    <sup>3</sup>HKUST,
    <sup>4</sup>Shenzhen Loop Area Institute
</p>

<div align="center">
    <a href='https://arxiv.org/abs/2606.06891' target="_blank"><img src='https://img.shields.io/badge/arXiv-2606.06891-b31b1b?logo=arxiv&logoColor=red'></a>  
    <a href='https://stream3d-vlm.github.io/' target="_blank"><img src='https://img.shields.io/badge/Project-Home%20Page-Green?logo=safari&logoColor=white'></a>  
    </a>
    <a href='https://huggingface.co/datasets/JonnyYu828/Stream3D-1M-Dataset' target="_blank">
    <img src='https://img.shields.io/badge/%F0%9F%93%9A%20Hugging%20Face-Dataset-blue'>
</a>
<a href='https://huggingface.co/datasets/JonnyYu828/Stream3D-Bench' target="_blank">
    <img src='https://img.shields.io/badge/%F0%9F%8F%86%20Hugging%20Face-Benchmark-blueviolet'>
</a>
</div>


https://github.com/user-attachments/assets/41888813-b040-4305-9188-ceb010ad84d1



## 🔍 Overview

<div align="left">
<img src="assets/pipeline.png" width="99%" alt="model">
</div>

**Stream3D-VLM** is an online 3D vision-language model that supports real-time spatial understanding and interaction directly from streaming video. By incrementally integrating geometry priors and employing geometry-adaptive voxel compression, our approach enables efficient and continuous 3D scene comprehension without requiring offline processing or complete scene observations.


## 📰 News

- [2026-06-08] 🔥 We release [Stream3D-1M Dataset](https://huggingface.co/datasets/JonnyYu828/Stream3D-1M-Dataset) and [Stream3D-Bench](https://huggingface.co/datasets/JonnyYu828/Stream3D-Bench) in Hugging Face 🤗.
- [2026-06-08] 🔥 We release the training and inference code.
- [2026-06-05] 🔥 We release the [paper](https://arxiv.org/abs/2606.06891) of Stream3D-VLM.


## 🛠️ Installation

```
git clone https://github.com/hanxunyu/Stream3D-VLM.git
cd Stream3D-VLM
export PYTHONPATH=$(pwd)/src:$PYTHONPATH

conda create -n stream3d-llm python=3.10 -y
conda activate stream3d-llm
pip install -r requirements.txt
pip install flash-attn==2.7.4.post1 --no-build-isolation
```
## 📊 Datasets and Benchmark
<div align="left">
<img src="assets/data_generation.png" width="99%" alt="data_generation">
</div>

**Illustration of our data generation pipeline.** Guided by a comprehensive task taxonomy spanning five cognitive competencies and three temporal interaction modes, the pipeline leverages detailed metadata from RGB-D video streams and a hybrid generation strategy to construct a large-scale spatio-temporal 3D QA dataset and the Stream3D-Bench for evaluating online 3D spatial understanding.

- Due to licensing restrictions, we are unable to directly release the source media. Instead, we provide annotations for the [Stream3D-1M Dataset](https://huggingface.co/datasets/JonnyYu828/Stream3D-1M-Dataset) and [Stream3D-Bench](https://huggingface.co/datasets/JonnyYu828/Stream3D-Bench). Please refer to [dataset_description.md](./dataset_description.md) for detailed dataset information.


## 🤖 Inference Examples
Run our example inference script:
```bash
bash scripts/eval/eval_examples.sh
```

To evaluate on [Stream3D-Bench](https://huggingface.co/datasets/JonnyYu828/Stream3D-Bench), set `--data_path` to the benchmark annotation file and `--image_root` to the directory containing the source media, then run:
```bash
bash scripts/eval/eval_bench.sh
```

After inference, set `input_file` in the corresponding metric script to the generated result file and compute the metrics:
```bash
# NA and MCA metrics
python scripts/comput_metrics/compute_score-NA+MCA.py

# OEA metric
# Set `api_key` and `base_url` before running.
python scripts/comput_metrics/compute_score-OEA.py

# Answer-Timing Accuracy (ATA)
python scripts/comput_metrics/compute_answer-timing-accuracy.py

# Response latency (TTFT and end-to-end latency)
python scripts/comput_metrics/compute_response-latency.py
```
<!-- > *Due to further refinements and updates to the dataset and benchmark, the model’s actual performance may differ slightly from the results reported in the paper.* -->
## 🚀 Training

Configure the datasets in `src/qwen_vl/data/__init__.py`, set `DATASETS` in the training script, and run:
```bash
bash scripts/train/train_stream3d-vlm.sh
```

## 🎥 Visualization

### 🌐 Incremental 3D Reconstruction

We use [StreamVGGT](https://github.com/wzzheng/StreamVGGT) to generate point clouds that visualize the streaming 3D perception process. Two output formats are supported:

- **GLB** — incremental step-by-step point clouds viewable in any 3D viewer
- **RRD** — [Rerun](https://rerun.io/) recording with camera poses and point clouds

#### Setup

```bash
# For GLB output:
pip install roma trimesh scipy matplotlib

# For RRD output:
pip install roma rerun-sdk

# Checkpoint will be auto-downloaded from HuggingFace on first run,
# or specify a local path via --ckpt.
```

#### Usage

**GLB (incremental point clouds):**
```bash
bash visualization/run_incremental_reconstruction.sh
```

**RRD (Rerun recording):**
```bash
bash visualization/run_incremental_reconstruction_rrd.sh
```

Edit the scripts to configure input/output paths and parameters (e.g., `INPUT_DIR`, `CKPT_PATH`, `STEP`).

#### Output

- **GLB**: `incremental_steps/step_XXXX.glb` (each incremental step) and `scene_final_conf{thres}.glb` (final full reconstruction)
- **RRD**: `scene_final_conf{thres}.rrd` (final reconstruction with camera poses and point clouds), viewable via:
  ```bash
  rerun output/scene_final_conf50.0.rrd
  ```

### 🕘 Demo 1-Backward Tracing (Memory)

https://github.com/user-attachments/assets/dadc7fd2-58f6-420d-ab13-592be3821d64

### 👁️ Demo 2-Realtime Perception (Observation)

https://github.com/user-attachments/assets/57ac71fc-6c3f-4d24-86a2-4d9847f95039

### ⏩ Demo 3-Forward Response (Monitoring)

https://github.com/user-attachments/assets/715b8136-84a1-4c5d-b653-771d5162337b


## 👏 Acknowledgements
We are grateful for the open-source contributions of other projects:
- [StreamVGGT](https://github.com/wzzheng/StreamVGGT)
- [VG-LLM](https://github.com/LaVi-Lab/VG-LLM)
- [VLM-3R](https://github.com/VITA-Group/VLM-3R)

## 📑 License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## 🖊️ Citation

```BibTeX
@article{yu2026stream3d,
    title={Stream3D-VLM: Online 3D Spatial Understanding with Incremental Geometry Priors},
    author={Hanxun Yu and Xuan Qu and Lei Ke and Boqiang Zhang and Yuxin Wang and Jianke Zhu and Dong Yu},
    journal={arXiv preprint arXiv:2606.06891},
    year={2026}
}
```
