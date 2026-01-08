## 📋 Project Overview

This project implements an **unsupervised learning pipeline** using **Variational Autoencoders (VAEs)** for clustering hybrid language music tracks. The system extracts latent representations from audio and/or lyrics data and performs clustering analysis. Three difficulty levels are implemented, comparing VAE-based approaches with baseline methods (K-Means, DBSCAN).

| Task | Difficulty | Data Type | Model | Description |
|------|------------|-----------|-------|-------------|
| **Task 1** | Easy | Text (English + Bangla lyrics) | LinearVAE | Hybrid language text clustering using BERT embeddings |
| **Task 2** | Medium | Audio (.wav files) | ConvVAE | Spectrogram-based clustering of guitar notes |
| **Task 3** | Hard | Multi-modal (Audio features + Lyrics) | Beta-VAE | Disentangled multi-modal fusion clustering |

---

## 📁 Project Structure

```
project/
├── data/
│   ├── spotify/                  # Spotify songs CSV (English lyrics + audio features)
│   │   └── spotify_songs.csv
│   ├── bangla/                   # Bangla lyrics CSV
│   │   └── bangla_lyrics.csv
│   └── guitar/                   # Guitar audio .wav files (organized by note)
│       ├── A2/, A3/, A4/
│       ├── B2/, B3/, B4/
│       ├── C3/, C4/, C5/
│       └── ... (all chromatic notes)
├── src/
│   ├── __init__.py               # Package initialization
│   ├── dataset.py                # Data loading (Synthetic + Real modes)
│   ├── vae.py                    # VAE models (LinearVAE, ConvVAE, BetaVAE)
│   ├── clustering.py             # K-Means, DBSCAN, visualization utilities
│   └── evaluation.py             # All clustering metrics implementation
├── notebooks/
│   └── exploratory.ipynb         # Main analysis notebook with all experiments
├── results/
│   ├── latent_visualization/     # All visualizations (t-SNE, training curves, etc.)
│   │   ├── easy_*.png            # Easy task visualizations
│   │   ├── medium_*.png          # Medium task visualizations
│   │   ├── hard_*.png            # Hard task visualizations
│   │   └── summary_comparison.png
│   └── clustering_metrics.csv    # Saved evaluation metrics
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download the project
cd project

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### 2. Run the Notebook

```bash
cd notebooks
jupyter notebook exploratory.ipynb
```

The notebook is pre-configured to work with **real data** from the `data/` folder. It will:
1. Load datasets for each task
2. Train VAE models
3. Extract latent representations
4. Apply clustering algorithms (K-Means, DBSCAN)
5. Compute all evaluation metrics
6. Generate visualizations and save results

---

## 🧠 Models

### LinearVAE (Easy Task)
- **Input**: Text embeddings (384-dim BERT)
- **Architecture**: FC → BatchNorm → ReLU → Dropout
- **Hidden Layers**: [256, 128, 64]
- **Latent Space**: 32 dimensions
- **Use Case**: Hybrid language text clustering (English + Bangla)

### ConvVAE (Medium Task)
- **Input**: Mel-spectrograms (128×128 grayscale images)
- **Architecture**: Conv2D → BatchNorm → LeakyReLU (encoder) / ConvTranspose2D (decoder)
- **Hidden Channels**: [32, 64, 128, 256]
- **Latent Space**: 64 dimensions
- **Use Case**: Audio spectrogram clustering (guitar notes)

### Beta-VAE (Hard Task)
- **Input**: Concatenated audio features + text embeddings
- **Architecture**: FC with LayerNorm and residual connections
- **Hidden Layers**: [512, 256, 128]
- **Beta (β)**: 4.0 (weighted KL divergence for disentanglement)
- **Latent Space**: 32 dimensions
- **Use Case**: Multi-modal fusion with disentangled representations

---

## 📊 Evaluation Metrics

### Internal Metrics (No Ground Truth Required)

| Metric | Range | Interpretation | Formula |
|--------|-------|----------------|---------|
| **Silhouette Score** | [-1, 1] | Higher is better | `s(i) = (b(i) - a(i)) / max(a(i), b(i))` |
| **Calinski-Harabasz Index** | [0, ∞) | Higher is better | `CH = [tr(Bk)/(k-1)] / [tr(Wk)/(n-k)]` |
| **Davies-Bouldin Index** | [0, ∞) | Lower is better | `DB = (1/k) Σ max(σi + σj) / dij` |

### External Metrics (Require Ground Truth)

| Metric | Range | Interpretation | Formula |
|--------|-------|----------------|---------|
| **Adjusted Rand Index (ARI)** | [-1, 1] | 1 = perfect match | `ARI = (RI - E[RI]) / (max(RI) - E[RI])` |
| **Normalized Mutual Info (NMI)** | [0, 1] | 1 = perfect correlation | `NMI = 2I(U;V) / (H(U) + H(V))` |
| **Cluster Purity** | [0, 1] | 1 = single class per cluster | `Purity = (1/n) Σk max_j |ck ∩ tj|` |

---

## 📈 Results Summary

### Final Metrics Comparison (K-Means Clustering)

| Task | Data Type | Silhouette | Calinski-Harabasz | Davies-Bouldin | ARI | NMI | Purity | Clusters |
|------|-----------|------------|-------------------|----------------|-----|-----|--------|----------|
| **LinearVAE** | Text Embeddings | 0.9244 | 113,242.86 | 0.3042 | 0.3773 | 0.3197 | 0.8771 | 2 |
| **ConvVAE** | Spectrograms | 0.0819 | 60.18 | 2.6511 | 0.1830 | 0.5683 | 0.2121 | 9 |
| **Beta-VAE** | Audio+Text Fusion | 0.3395 | 12,904.22 | 1.0528 | 0.0301 | 0.0401 | 0.2404 | 2 |

### Key Observations

1. **LinearVAE (Easy Task)**: Achieved excellent silhouette score (0.9244) and purity (0.8771), indicating well-separated clusters for hybrid language text embeddings. The very high Calinski-Harabasz index (113,242.86) confirms strong cluster separation.

2. **ConvVAE (Medium Task)**: Spectrogram clustering shows high NMI (0.5683) with 9 clusters corresponding to guitar note categories. DBSCAN performed exceptionally well on this task, achieving perfect scores (ARI=1.0, NMI=1.0, Purity=1.0).

3. **Beta-VAE (Hard Task)**: Multi-modal fusion presents inherent challenges with lower external metrics. However, the silhouette score (0.3395) indicates reasonable internal cluster structure. The beta-disentanglement helps separate modality-specific features.

### Clustering Algorithm Comparison

| Task | Method | Silhouette | ARI | NMI | Purity |
|------|--------|------------|-----|-----|--------|
| **Easy** | K-Means | 0.9244 | 0.3773 | 0.3197 | 0.8771 |
| Easy | DBSCAN | 0.0000 | 0.0000 | 0.0000 | 0.8159 |
| **Medium** | K-Means | 0.0819 | 0.1830 | 0.5683 | 0.2121 |
| Medium | DBSCAN | **0.7473** | **1.0000** | **1.0000** | **1.0000** |
| **Hard** | K-Means | 0.3395 | 0.0301 | 0.0401 | 0.2404 |
| Hard | DBSCAN | 0.0000 | 0.0000 | 0.0000 | 0.2175 |

---

## 📸 Generated Visualizations

The pipeline generates the following visualizations in `results/latent_visualization/`:

| Visualization | Description |
|---------------|-------------|
| `*_silhouette_scores.png` | Silhouette score vs K for optimal cluster selection |
| `*_cluster_visualization.png` | t-SNE plots showing predicted vs true clusters |
| `medium_sample_spectrograms.png` | Sample Mel-spectrograms from guitar audio |
| `medium_reconstructions.png` | Original vs VAE-reconstructed spectrograms |
| `hard_confusion_matrix.png` | Cluster-to-class assignment confusion matrix |
| `summary_comparison.png` | Bar chart comparing metrics across all tasks |

---

## 🔧 Code Usage Examples

### Loading Datasets

```python
from src.dataset import HybridMusicDataset

# Easy Task: Text embeddings (English + Bangla)
text_dataset = HybridMusicDataset(mode='easy_text', data_dir='./data', use_bert=True)
data, labels = text_dataset.get_data_for_task('easy')

# Medium Task: Audio spectrograms (Guitar notes)
audio_dataset = HybridMusicDataset(mode='medium_audio', data_dir='./data', 
                                    spectrogram_shape=(128, 128), sr=22050)
spectrograms, labels = audio_dataset.get_data_for_task('medium')

# Hard Task: Multi-modal fusion (Audio features + Lyrics)
fusion_dataset = HybridMusicDataset(mode='hard_fusion', data_dir='./data', use_bert=True)
fused_data, labels = fusion_dataset.get_data_for_task('hard')
```

### Training a VAE

```python
from src.vae import LinearVAE, ConvVAE, BetaVAE, VAETrainer
import torch

# Create model
model = LinearVAE(input_dim=384, hidden_dims=[256, 128, 64], latent_dim=32, dropout=0.1)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Train
trainer = VAETrainer(model, optimizer, device='cuda', beta=1.0, use_conv_loss=False)
history = trainer.fit(train_loader, epochs=50, verbose=True)

# Extract latent representations for clustering
latent_vectors, labels = trainer.get_latent_representations(train_loader)
```

### Clustering and Evaluation

```python
from src.clustering import KMeansClustering, DBSCANClustering, plot_clusters
from src.clustering import find_optimal_k_silhouette, plot_silhouette_scores
from src.evaluation import ClusteringMetrics, compare_clustering_methods

# Find optimal number of clusters using silhouette analysis
result = find_optimal_k_silhouette(latent_vectors, k_range=(2, 10))
optimal_k = result['optimal_k']
plot_silhouette_scores(result['k_values'], result['silhouette_scores'], optimal_k=optimal_k)

# Apply clustering algorithms
kmeans = KMeansClustering(n_clusters=optimal_k, random_state=42)
kmeans_labels = kmeans.fit_predict(latent_vectors)

dbscan = DBSCANClustering(eps=1.0, min_samples=5)
dbscan_labels = dbscan.fit_predict(latent_vectors)

# Evaluate clustering performance
evaluator = ClusteringMetrics()
metrics = evaluator.evaluate(latent_vectors, kmeans_labels, true_labels)
evaluator.print_report()

# Compare methods
comparison_df = compare_clustering_methods(latent_vectors, true_labels, {
    'K-Means': kmeans_labels,
    'DBSCAN': dbscan_labels
})
print(comparison_df)

# Visualize clusters with t-SNE
plot_clusters(latent_vectors, kmeans_labels, true_labels=true_labels, 
              method='tsne', title='K-Means Clustering Results')
```

---

## 📦 Dependencies

```
torch>=1.10.0
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.5.0
seaborn>=0.11.0
librosa>=0.9.0
sentence-transformers>=2.2.0
tqdm>=4.62.0
jupyter>=1.0.0
soundfile>=0.10.0
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

---

## 📚 References

- **VAE**: Kingma & Welling, "Auto-Encoding Variational Bayes" (2013)
- **Beta-VAE**: Higgins et al., "beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework" (2017)
- **Mel-Spectrograms**: McFee et al., "librosa: Audio and Music Signal Analysis in Python" (2015)
- **BERT Embeddings**: Reimers & Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks" (2019)

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| CUDA out of memory | Reduce `batch_size` in notebook or use `device='cpu'` |
| librosa import error | Install soundfile: `pip install soundfile` |
| No .wav files found | Ensure audio files are in `data/guitar/[NoteName]/` subdirectories |
| BERT model download fails | Check internet connection or use `use_bert=False` for TF-IDF |
| Kernel dies during training | Reduce dataset size or batch size |

---

## ✅ Deliverables Checklist

### Implementation
- [x] **Easy Task**: LinearVAE for hybrid language text clustering
- [x] **Medium Task**: ConvVAE for audio spectrogram clustering  
- [x] **Hard Task**: Beta-VAE for multi-modal fusion clustering

### Clustering Algorithms
- [x] K-Means with optimal K selection (silhouette analysis)
- [x] DBSCAN for density-based clustering

### Evaluation Metrics
- [x] Silhouette Score
- [x] Calinski-Harabasz Index
- [x] Davies-Bouldin Index
- [x] Adjusted Rand Index (ARI)
- [x] Normalized Mutual Information (NMI)
- [x] Cluster Purity

### Visualizations
- [x] Training loss curves (Total, Reconstruction, KL)
- [x] t-SNE cluster visualizations
- [x] Silhouette score analysis plots
- [x] VAE reconstruction examples (spectrograms)
- [x] Confusion matrix (cluster vs true labels)
- [x] Summary comparison bar charts

### Outputs
- [x] `results/clustering_metrics.csv` - All metrics saved
- [x] `results/latent_visualization/` - All visualizations saved

### Documentation
- [x] Comprehensive README with usage examples
- [x] Well-documented source code

---

## 📝 License

This project is for educational purposes (CSE 425 - Neural Networks Course Project).
