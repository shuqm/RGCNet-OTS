# RGCNet-OTS

This repository contains the official PyTorch implementation for **RGCNet-OTS** ( Feature Visualization and Classification). 

The model relies on Graph Convolutional Networks (GCN) and Episodic Meta-Training to classify unseen categories.

## 🛠️ Environmental Setup

It is highly recommended to use a virtual environment (e.g., Conda) to avoid dependency conflicts.

```bash
# Create and activate a conda environment
conda create -n rgcnet python=3.8
conda activate rgcnet

# Install PyTorch (Please match your CUDA version)
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install other requirements
pip install pandas matplotlib numpy
```

## 📂 Data Preparation

For privacy reasons, the original dataset is not included in this repository. To run the code on your own dataset, please structure your images and create split files:

1. Put your images organized by class.
2. Ensure you have the `.txt` split files (e.g., `train.txt`, `test.txt`) representing your Base (Training) and Novel (Testing) classes.
3. Generate the data mapping `.json` files using the provided script before training:

```bash
python filelists/cifar/make_json.py
```
*Note: Make sure your data directories logic matches the paths expected in the `make_json.py` script.*

## 🚀 Training & Testing

The main pipeline uses an episodic training mechanism (Support set + Query set). To start the full Meta-Training and Meta-Testing process, simply run:

```bash
python run_css.py
```

### Pipeline Overview
- **Training Phase:** Extracts meta-knowledge from the **Base classes**.
- **Testing Phase:** Evaluates the model on **Novel classes** using an N-way K-shot setting.
- **Output:** The script will automatically log the testing accuracy and output the related visualization charts (e.g., Confusion Matrix) into the designated output folder.

## 📝 Citation
If you find this code useful for your research, please consider citing our work:
```bibtex
@article{your_paper_id,
  title={Your Paper Title},
  author={Your Name and Co-authors},
  journal={Journal Name},
  year={2026}
}
```
