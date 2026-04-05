# Compact Hypercube Embeddings for Fast Text-based Wildlife Observation Retrieval (IJCNN 2026)

[![arXiv](https://img.shields.io/badge/arXiv-2601.22783-b31b1b.svg)](https://arxiv.org/abs/2601.22783)

## 👩‍💻 Authors

<sup>1</sup> Ilyass Moummad, <sup>2</sup> Marius Miron, <sup>2</sup> David Robinson, <sup>1,3</sup> Kawtar Zaher, <sup>4</sup> Hervé Goëau, <sup>2</sup> Olivier Pietquin, <sup>4</sup> Pierre Bonnet, <sup>2</sup> Emmanuel Chemla, <sup>2</sup> Matthieu Geist, <sup>1</sup> Alexis Joly

<sup>1</sup> INRIA, LIRMM, Université de Montpellier <br>
<sup>2</sup> Earth Species Project <br>
<sup>3</sup> Institut National de l'Audiovisuel <br>
<sup>4</sup> CIRAD, AMAP

---

**Keywords:** Biodiversity Monitoring · Cross-Modal Retrieval · Multimodal Hashing · Hypercube Embeddings · Wildlife Foundation Models

---

## ⚡ Overview

This repository implements a simple hashing framework for cross-modal retrieval based on [CroVCA (Cross-View Code Alignment)](https://github.com/ilyassmoummad/CroVCA). Our method enables fast and scalable retrieval of wildlife observations from text queries by learning compact hypercube embeddings across modalities (audio-text and image-text).

---

## 📂 Data Preparation

Download the required datasets:

- **iNatSounds 2024** :  
  https://github.com/visipedia/inat_sounds/tree/main/2024

- **iNaturalist 2021** :  
  https://github.com/visipedia/inat_comp/tree/master/2021

---

## 💻 Installation

```bash
git clone https://github.com/ilyassmoummad/wildlifehashing.git
```

Install required packages (see `requirements.txt`):

```bash
pip install -r requirements.txt
```

---

## 🚀 Training

Learn to Hash BioLingual using iNatSounds 2024:

```bash 
python train_audio.py --device cuda --data_dir path_to_inatsounds24 --n_workers 64 --epochs 100 --bitdim 256 --ckpt_dir path_to_save_hashingnetwork
```

Learn to Hash BioCLIP2 using iNaturalist 2021:

```bash 
python train_image.py --device cuda --data_dir path_to_inaturalist21 --n_workers 64 --epochs 5 --bitdim 256 --ckpt_dir path_to_save_hashingnetwork
```

---

## 🔍 Evaluation

Evaluate BioLingual Hashing on iNatSounds2024 (Aves):

```bash 
python eval_audio.py --data_dir path_to_inatsounds24 --evaldataset inat24-aves --n_workers 32 --bitdim 256 --ckpt path_to_hashingnetwork.pth
```

Evaluate BioCLIP-2 Hashing on iNaturalist2021 (Birds):

```bash 
python eval_image.py --data_dir path_to_inaturalist21 --evaldataset inat21-birds --n_workers 32 --bitdim 256 --ckpt path_to_hashingnetwork.pth
```

---

## 📝 To cite this work:

```
@misc{wildlifehashing,
      title={Compact Hypercube Embeddings for Fast Text-based Wildlife Observation Retrieval}, 
      author={Ilyass Moummad and Marius Miron and David Robinson and Kawtar Zaher and Hervé Goëau and Olivier Pietquin and Pierre Bonnet and Emmanuel Chemla and Matthieu Geist and Alexis Joly},
      year={2026},
      eprint={2601.22783},
      archivePrefix={arXiv},
      primaryClass={cs.IR},
      url={https://arxiv.org/abs/2601.22783}, 
}
```