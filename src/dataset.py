"""
Hybrid Music Dataset Module
============================
Handles data loading for all three tasks:
- Easy: Hybrid Language Text (English + Bangla lyrics)
- Medium: Audio Spectrograms (Guitar .wav files)
- Hard: Multi-Modal Fusion (Audio features + Lyrics embeddings)

Supports both Synthetic Data (for testing) and Real Data modes.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, Optional, List, Dict, Union
from pathlib import Path
import warnings

# Audio processing
try:
    import librosa
    import librosa.display
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False
    warnings.warn("librosa not installed. Audio loading will not work.")

# Text processing
try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    warnings.warn("sentence-transformers not installed. BERT embeddings will not work.")


class HybridMusicDataset(Dataset):
    """
    Unified dataset class for all three tasks in the VAE Music Clustering pipeline.
    
    Modes:
    ------
    - 'synthetic': Generate fake data for testing (default)
    - 'easy_text': Load English (Spotify) + Bangla lyrics CSVs
    - 'medium_audio': Load guitar .wav files and convert to spectrograms
    - 'hard_fusion': Load Spotify CSV with audio features + lyrics for fusion
    
    Parameters:
    -----------
    mode : str
        One of ['synthetic', 'easy_text', 'medium_audio', 'hard_fusion']
    data_dir : str
        Base directory containing data folders
    synthetic_size : int
        Number of synthetic samples to generate (only for synthetic mode)
    spectrogram_shape : tuple
        Shape of spectrograms (height, width) for audio tasks
    embedding_dim : int
        Dimension of text embeddings
    use_bert : bool
        Whether to use BERT embeddings (True) or TF-IDF (False) for text
    device : str
        Device to load data onto ('cpu' or 'cuda')
    """
    
    VALID_MODES = ['synthetic', 'easy_text', 'medium_audio', 'hard_fusion']
    
    def __init__(
        self,
        mode: str = 'synthetic',
        data_dir: str = './data',
        synthetic_size: int = 1000,
        spectrogram_shape: Tuple[int, int] = (128, 128),
        embedding_dim: int = 384,
        use_bert: bool = True,
        n_mels: int = 128,
        sr: int = 22050,
        duration: float = 2.0,
        device: str = 'cpu'
    ):
        super().__init__()
        
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got '{mode}'")
        
        self.mode = mode
        self.data_dir = Path(data_dir)
        self.synthetic_size = synthetic_size
        self.spectrogram_shape = spectrogram_shape
        self.embedding_dim = embedding_dim
        self.use_bert = use_bert
        self.n_mels = n_mels
        self.sr = sr
        self.duration = duration
        self.device = device
        
        # Data storage
        self.data = None
        self.labels = None
        self.metadata = {}
        
        # Load data based on mode
        self._load_data()
    
    def _load_data(self):
        """Load data based on the specified mode."""
        if self.mode == 'synthetic':
            self._generate_synthetic_data()
        elif self.mode == 'easy_text':
            self._load_easy_text_data()
        elif self.mode == 'medium_audio':
            self._load_medium_audio_data()
        elif self.mode == 'hard_fusion':
            self._load_hard_fusion_data()
    
    # =========================================================================
    # SYNTHETIC DATA GENERATION
    # =========================================================================
    
    def _generate_synthetic_data(self):
        """
        Generate synthetic data for testing all three task types.
        Creates data that mimics the real data distributions.
        """
        print(f"[Synthetic Mode] Generating {self.synthetic_size} synthetic samples...")
        
        # Generate clustered synthetic data (3-5 clusters)
        n_clusters = np.random.randint(3, 6)
        samples_per_cluster = self.synthetic_size // n_clusters
        
        self.metadata['n_clusters'] = n_clusters
        self.metadata['task_type'] = 'synthetic'
        
        # Generate labels
        self.labels = np.repeat(np.arange(n_clusters), samples_per_cluster)
        actual_size = len(self.labels)
        
        # Generate feature data based on what would be needed for each task
        # For flexibility, we generate multiple data types
        
        # 1. Vector data (for LinearVAE / text embeddings)
        vector_data = self._generate_clustered_vectors(
            n_samples=actual_size,
            n_features=self.embedding_dim,
            n_clusters=n_clusters
        )
        
        # 2. Image data (for ConvVAE / spectrograms)
        image_data = self._generate_clustered_images(
            n_samples=actual_size,
            height=self.spectrogram_shape[0],
            width=self.spectrogram_shape[1],
            n_clusters=n_clusters
        )
        
        # 3. Fusion data (audio features + text embeddings for BetaVAE)
        audio_features = self._generate_clustered_vectors(
            n_samples=actual_size,
            n_features=10,  # Spotify has ~10 audio features
            n_clusters=n_clusters
        )
        text_embeddings = vector_data  # Reuse text embeddings
        fusion_data = np.concatenate([audio_features, text_embeddings], axis=1)
        
        # Store all data types
        self.data = {
            'vectors': torch.FloatTensor(vector_data),
            'images': torch.FloatTensor(image_data).unsqueeze(1),  # Add channel dim
            'fusion': torch.FloatTensor(fusion_data),
            'audio_features': torch.FloatTensor(audio_features),
            'text_embeddings': torch.FloatTensor(text_embeddings)
        }
        
        self.labels = torch.LongTensor(self.labels)
        
        print(f"[Synthetic] Generated data shapes:")
        print(f"  - Vectors: {self.data['vectors'].shape}")
        print(f"  - Images: {self.data['images'].shape}")
        print(f"  - Fusion: {self.data['fusion'].shape}")
        print(f"  - Labels: {self.labels.shape} ({n_clusters} clusters)")
    
    def _generate_clustered_vectors(
        self, 
        n_samples: int, 
        n_features: int, 
        n_clusters: int
    ) -> np.ndarray:
        """Generate clustered vector data with distinct cluster centers."""
        data = []
        samples_per_cluster = n_samples // n_clusters
        
        for i in range(n_clusters):
            # Create distinct cluster centers
            center = np.random.randn(n_features) * 3
            # Add noise around the center
            cluster_data = center + np.random.randn(samples_per_cluster, n_features) * 0.5
            data.append(cluster_data)
        
        data = np.vstack(data)
        # Normalize to [0, 1] range
        data = (data - data.min()) / (data.max() - data.min() + 1e-8)
        return data.astype(np.float32)
    
    def _generate_clustered_images(
        self, 
        n_samples: int, 
        height: int, 
        width: int, 
        n_clusters: int
    ) -> np.ndarray:
        """Generate clustered image data (synthetic spectrograms)."""
        data = []
        samples_per_cluster = n_samples // n_clusters
        
        for i in range(n_clusters):
            # Each cluster has a distinctive pattern
            for _ in range(samples_per_cluster):
                # Create base pattern for this cluster
                img = np.zeros((height, width))
                
                # Add horizontal bands at cluster-specific positions
                band_start = (i * height // n_clusters) % height
                band_width = height // (n_clusters + 2)
                img[band_start:band_start + band_width, :] = 0.8
                
                # Add some frequency-like patterns
                freq = (i + 1) * 2
                for j in range(width):
                    img[:, j] += 0.3 * np.sin(np.linspace(0, freq * np.pi, height))
                
                # Add noise
                img += np.random.randn(height, width) * 0.1
                
                # Normalize
                img = np.clip(img, 0, 1)
                data.append(img)
        
        return np.array(data, dtype=np.float32)
    
    # =========================================================================
    # EASY TASK: TEXT DATA (English + Bangla Lyrics)
    # =========================================================================
    
    def _load_easy_text_data(self):
        """
        Load hybrid language text data (English + Bangla lyrics).
        
        Expected file structure:
        - data/spotify/spotify_songs.csv (English lyrics)
        - data/bangla/bangla_lyrics.csv (Bangla lyrics)
        """
        print("[Easy Task] Loading Hybrid Language Text Data...")
        
        spotify_path = self.data_dir / 'spotify' / 'spotify_songs.csv'
        bangla_path = self.data_dir / 'bangla' / 'bangla_lyrics.csv'
        
        if not spotify_path.exists() or not bangla_path.exists():
            print(f"[WARNING] Data files not found. Falling back to synthetic mode.")
            print(f"  Expected: {spotify_path}")
            print(f"  Expected: {bangla_path}")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        # Load English lyrics (Spotify)
        print("  Loading English lyrics from Spotify dataset...")
        spotify_df = pd.read_csv(spotify_path)
        
        # Try to find lyrics column (common names)
        lyrics_col = None
        for col in ['lyrics', 'lyric', 'text', 'Lyrics', 'LYRICS']:
            if col in spotify_df.columns:
                lyrics_col = col
                break
        
        if lyrics_col is None:
            raise ValueError(f"No lyrics column found in Spotify CSV. Columns: {spotify_df.columns.tolist()}")
        
        english_lyrics = spotify_df[lyrics_col].dropna().tolist()
        english_labels = [0] * len(english_lyrics)  # Label 0 for English
        
        # Load Bangla lyrics
        print("  Loading Bangla lyrics...")
        bangla_df = pd.read_csv(bangla_path, encoding='utf-8')
        
        # Try to find lyrics column
        bangla_lyrics_col = None
        for col in ['lyrics', 'lyric', 'text', 'Lyrics', 'গান', 'গানের কথা']:
            if col in bangla_df.columns:
                bangla_lyrics_col = col
                break
        
        if bangla_lyrics_col is None:
            raise ValueError(f"No lyrics column found in Bangla CSV. Columns: {bangla_df.columns.tolist()}")
        
        bangla_lyrics = bangla_df[bangla_lyrics_col].dropna().tolist()
        bangla_labels = [1] * len(bangla_lyrics)  # Label 1 for Bangla (Binary: English=0, Bangla=1)
        
        # Combine data
        all_lyrics = english_lyrics + bangla_lyrics
        all_labels = english_labels + bangla_labels
        
        print(f"  Total samples: {len(all_lyrics)} (English: {len(english_lyrics)}, Bangla: {len(bangla_lyrics)})")
        
        # Generate embeddings
        embeddings = self._get_text_embeddings(all_lyrics)
        
        self.data = {
            'vectors': torch.FloatTensor(embeddings),
            'raw_text': all_lyrics
        }
        self.labels = torch.LongTensor(all_labels)
        
        self.metadata['task_type'] = 'easy_text'
        self.metadata['n_english'] = len(english_lyrics)
        self.metadata['n_bangla'] = len(bangla_lyrics)
        self.metadata['label_map'] = {0: 'English', 1: 'Bangla'}
        self.metadata['clustering_type'] = 'binary'  # Professor approved: English vs Bangla binary clustering
        
        print(f"[Easy Task] Loaded! Embedding shape: {self.data['vectors'].shape}")
        print(f"  Binary clustering: English (0) vs Bangla (1)")
    
    def _get_text_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate text embeddings using BERT or TF-IDF.
        
        Parameters:
        -----------
        texts : List[str]
            List of text strings to embed
            
        Returns:
        --------
        np.ndarray
            Array of embeddings with shape (n_samples, embedding_dim)
        """
        if self.use_bert and SENTENCE_TRANSFORMERS_AVAILABLE:
            print("  Using BERT embeddings (sentence-transformers)...")
            model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
            embeddings = model.encode(texts, show_progress_bar=True)
            return embeddings.astype(np.float32)
        
        elif SKLEARN_AVAILABLE:
            print("  Using TF-IDF embeddings...")
            vectorizer = TfidfVectorizer(max_features=self.embedding_dim)
            embeddings = vectorizer.fit_transform(texts).toarray()
            return embeddings.astype(np.float32)
        
        else:
            raise ImportError("Neither sentence-transformers nor sklearn available for text embedding.")
    
    # =========================================================================
    # MEDIUM TASK: AUDIO DATA (Guitar Spectrograms)
    # =========================================================================
    
    def _load_medium_audio_data(self):
        """
        Load audio data from .wav files and convert to Mel-Spectrograms.
        
        Expected file structure:
        - data/guitar/ (contains .wav files, possibly in subfolders by class)
        """
        print("[Medium Task] Loading Audio Data (Guitar Notes)...")
        
        guitar_path = self.data_dir / 'guitar'
        
        if not guitar_path.exists():
            print(f"[WARNING] Guitar data folder not found: {guitar_path}")
            print("  Falling back to synthetic mode.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        if not LIBROSA_AVAILABLE:
            raise ImportError("librosa is required for audio processing. Install with: pip install librosa")
        
        # Find all .wav files
        wav_files = list(guitar_path.rglob('*.wav'))
        
        if len(wav_files) == 0:
            print(f"[WARNING] No .wav files found in {guitar_path}")
            print("  Falling back to synthetic mode.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        print(f"  Found {len(wav_files)} .wav files")
        
        spectrograms = []
        labels = []
        filenames = []
        
        # Try to infer labels from folder structure or filename
        # Guitar notes are organized in folders like A2, A3, Asharp2, B2, etc.
        label_map = {}
        current_label = 0
        
        # First pass: collect all unique note names from folder structure
        for wav_file in wav_files:
            parent_name = wav_file.parent.name
            if parent_name != 'guitar' and parent_name not in label_map:
                label_map[parent_name] = current_label
                current_label += 1
        
        print(f"  Found {len(label_map)} note classes: {list(label_map.keys())[:10]}...")
        
        for wav_file in wav_files:
            # Get label from parent folder name (note name like A2, B3, Csharp4, etc.)
            parent_name = wav_file.parent.name
            if parent_name != 'guitar' and parent_name in label_map:
                label = label_map[parent_name]
            else:
                # Fallback: extract from filename (e.g., "A2-1-spn.wav")
                parts = wav_file.stem.split('-')
                if len(parts) > 0:
                    class_name = parts[0]
                    if class_name not in label_map:
                        label_map[class_name] = current_label
                        current_label += 1
                    label = label_map[class_name]
                else:
                    label = 0  # Default label
            
            # Load and convert to spectrogram
            try:
                spec = self._wav_to_spectrogram(str(wav_file))
                spectrograms.append(spec)
                labels.append(label)
                filenames.append(str(wav_file))
            except Exception as e:
                print(f"  [WARNING] Failed to load {wav_file}: {e}")
                continue
        
        if len(spectrograms) == 0:
            print("[WARNING] No spectrograms could be generated. Falling back to synthetic.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        # Stack and convert to tensors
        spectrograms = np.stack(spectrograms)
        
        self.data = {
            'images': torch.FloatTensor(spectrograms).unsqueeze(1),  # (N, 1, H, W)
            'filenames': filenames
        }
        self.labels = torch.LongTensor(labels)
        
        self.metadata['task_type'] = 'medium_audio'
        self.metadata['n_samples'] = len(spectrograms)
        self.metadata['label_map'] = {v: k for k, v in label_map.items()}
        self.metadata['spectrogram_shape'] = spectrograms[0].shape
        self.metadata['audio_type'] = 'short_clips'  # Professor approved: short audio clips are valid
        
        print(f"[Medium Task] Loaded! Spectrogram shape: {self.data['images'].shape}")
        print(f"  Note classes ({len(label_map)}): {list(label_map.keys())[:5]}...")
        print(f"  Using short audio clips (~{self.duration}s) - Professor approved")
    
    def _wav_to_spectrogram(self, wav_path: str) -> np.ndarray:
        """
        Convert a .wav file to a Mel-Spectrogram.
        
        Parameters:
        -----------
        wav_path : str
            Path to the .wav file
            
        Returns:
        --------
        np.ndarray
            Mel-spectrogram with shape (n_mels, time_frames)
        """
        # Load audio
        y, sr = librosa.load(wav_path, sr=self.sr, duration=self.duration)
        
        # Pad or truncate to fixed length
        target_length = int(self.sr * self.duration)
        if len(y) < target_length:
            y = np.pad(y, (0, target_length - len(y)), mode='constant')
        else:
            y = y[:target_length]
        
        # Compute Mel-spectrogram
        mel_spec = librosa.feature.melspectrogram(
            y=y, 
            sr=sr, 
            n_mels=self.n_mels,
            fmax=sr // 2
        )
        
        # Convert to dB scale
        mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
        
        # Normalize to [0, 1]
        mel_spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-8)
        
        # Resize to target shape
        mel_spec_resized = self._resize_spectrogram(mel_spec_norm, self.spectrogram_shape)
        
        return mel_spec_resized.astype(np.float32)
    
    def _resize_spectrogram(self, spec: np.ndarray, target_shape: Tuple[int, int]) -> np.ndarray:
        """Resize spectrogram to target shape using interpolation."""
        from PIL import Image
        
        # Convert to PIL Image for resizing
        spec_img = Image.fromarray((spec * 255).astype(np.uint8))
        spec_img = spec_img.resize((target_shape[1], target_shape[0]), Image.BILINEAR)
        
        # Convert back to numpy and normalize
        spec_resized = np.array(spec_img).astype(np.float32) / 255.0
        
        return spec_resized
    
    # =========================================================================
    # HARD TASK: MULTI-MODAL FUSION (Audio Features + Lyrics)
    # =========================================================================
    
    def _load_hard_fusion_data(self):
        """
        Load multi-modal fusion data (audio features + lyrics embeddings).
        
        Expected file structure:
        - data/spotify/spotify_songs.csv (with audio feature columns + lyrics)
        """
        print("[Hard Task] Loading Multi-Modal Fusion Data...")
        
        spotify_path = self.data_dir / 'spotify' / 'spotify_songs.csv'
        
        if not spotify_path.exists():
            print(f"[WARNING] Spotify CSV not found: {spotify_path}")
            print("  Falling back to synthetic mode.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        # Load CSV
        print("  Loading Spotify CSV...")
        df = pd.read_csv(spotify_path)
        
        # Define audio feature columns (typical Spotify audio features)
        audio_feature_cols = [
            'danceability', 'energy', 'key', 'loudness', 'mode',
            'speechiness', 'acousticness', 'instrumentalness',
            'liveness', 'valence', 'tempo', 'duration_ms'
        ]
        
        # Find available audio feature columns
        available_cols = [col for col in audio_feature_cols if col in df.columns]
        
        if len(available_cols) == 0:
            # Try alternative column names
            alt_cols = [col for col in df.columns if any(
                term in col.lower() for term in ['dance', 'energy', 'valence', 'tempo', 'acoustic']
            )]
            if alt_cols:
                available_cols = alt_cols
            else:
                print(f"[WARNING] No audio feature columns found. Available: {df.columns.tolist()}")
                print("  Falling back to synthetic mode.")
                self.mode = 'synthetic'
                self._generate_synthetic_data()
                return
        
        print(f"  Using audio features: {available_cols}")
        
        # Find lyrics column
        lyrics_col = None
        for col in ['lyrics', 'lyric', 'text', 'Lyrics', 'LYRICS']:
            if col in df.columns:
                lyrics_col = col
                break
        
        if lyrics_col is None:
            print("[WARNING] No lyrics column found. Falling back to synthetic mode.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        # Filter rows with valid audio features and lyrics
        valid_mask = df[available_cols].notna().all(axis=1) & df[lyrics_col].notna()
        df_clean = df[valid_mask].reset_index(drop=True)
        
        print(f"  Valid samples: {len(df_clean)}")
        
        if len(df_clean) == 0:
            print("[WARNING] No valid samples found. Falling back to synthetic mode.")
            self.mode = 'synthetic'
            self._generate_synthetic_data()
            return
        
        # Extract and normalize audio features
        audio_features = df_clean[available_cols].values.astype(np.float32)
        audio_features = (audio_features - audio_features.mean(axis=0)) / (audio_features.std(axis=0) + 1e-8)
        
        # Extract and embed lyrics
        lyrics = df_clean[lyrics_col].tolist()
        text_embeddings = self._get_text_embeddings(lyrics)
        
        # Concatenate audio features and text embeddings
        fusion_data = np.concatenate([audio_features, text_embeddings], axis=1)
        
        # Try to find genre/playlist labels
        label_col = None
        for col in ['playlist_genre', 'genre', 'playlist_name', 'track_genre', 'category']:
            if col in df_clean.columns:
                label_col = col
                break
        
        if label_col:
            labels_raw = df_clean[label_col].values
            unique_labels = list(set(labels_raw))
            label_map = {label: idx for idx, label in enumerate(unique_labels)}
            labels = [label_map[l] for l in labels_raw]
        else:
            # No labels available, use dummy labels
            labels = [0] * len(df_clean)
            label_map = {0: 'Unknown'}
        
        self.data = {
            'fusion': torch.FloatTensor(fusion_data),
            'audio_features': torch.FloatTensor(audio_features),
            'text_embeddings': torch.FloatTensor(text_embeddings),
            'raw_text': lyrics
        }
        self.labels = torch.LongTensor(labels)
        
        self.metadata['task_type'] = 'hard_fusion'
        self.metadata['n_samples'] = len(df_clean)
        self.metadata['audio_feature_cols'] = available_cols
        self.metadata['audio_feature_dim'] = len(available_cols)
        self.metadata['text_embedding_dim'] = text_embeddings.shape[1]
        self.metadata['fusion_dim'] = fusion_data.shape[1]
        self.metadata['label_map'] = {v: k for k, v in label_map.items()}
        
        self.metadata['language'] = 'english'  # Professor approved: English-only is valid for multi-modal fusion
        
        print(f"[Hard Task] Loaded!")
        print(f"  Audio features: {audio_features.shape}")
        print(f"  Text embeddings: {text_embeddings.shape}")
        print(f"  Fusion data: {fusion_data.shape}")
        print(f"  Using English Spotify data - Professor approved")
    
    # =========================================================================
    # DATASET INTERFACE METHODS
    # =========================================================================
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        if self.labels is not None:
            return len(self.labels)
        return 0
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample from the dataset.
        
        Returns a dictionary with available data types and the label.
        """
        sample = {'label': self.labels[idx]}
        
        if isinstance(self.data, dict):
            for key, value in self.data.items():
                if isinstance(value, torch.Tensor):
                    sample[key] = value[idx]
        else:
            sample['data'] = self.data[idx]
        
        return sample
    
    def get_data_for_task(self, task: str) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get the appropriate data tensor for a specific task.
        
        Parameters:
        -----------
        task : str
            One of ['easy', 'medium', 'hard', 'linear', 'conv', 'beta']
            
        Returns:
        --------
        Tuple[torch.Tensor, torch.Tensor]
            (data_tensor, labels_tensor)
        """
        task_mapping = {
            'easy': 'vectors',
            'linear': 'vectors',
            'text': 'vectors',
            'medium': 'images',
            'conv': 'images',
            'audio': 'images',
            'spectrogram': 'images',
            'hard': 'fusion',
            'beta': 'fusion',
            'fusion': 'fusion',
            'multimodal': 'fusion'
        }
        
        data_key = task_mapping.get(task.lower(), 'vectors')
        
        if data_key in self.data:
            return self.data[data_key], self.labels
        else:
            raise KeyError(f"Data key '{data_key}' not found. Available: {list(self.data.keys())}")
    
    def get_dataloader(
        self, 
        task: str, 
        batch_size: int = 32, 
        shuffle: bool = True,
        num_workers: int = 0
    ) -> DataLoader:
        """
        Get a DataLoader for a specific task.
        
        Parameters:
        -----------
        task : str
            Task type ('easy', 'medium', 'hard')
        batch_size : int
            Batch size
        shuffle : bool
            Whether to shuffle data
        num_workers : int
            Number of worker processes
            
        Returns:
        --------
        DataLoader
            PyTorch DataLoader
        """
        data, labels = self.get_data_for_task(task)
        
        # Create a simple TensorDataset
        from torch.utils.data import TensorDataset
        tensor_dataset = TensorDataset(data, labels)
        
        return DataLoader(
            tensor_dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def create_synthetic_dataset(
    task: str = 'all',
    n_samples: int = 1000,
    **kwargs
) -> HybridMusicDataset:
    """
    Convenience function to create a synthetic dataset.
    
    Parameters:
    -----------
    task : str
        Task type (used for metadata only in synthetic mode)
    n_samples : int
        Number of samples to generate
    **kwargs
        Additional arguments passed to HybridMusicDataset
        
    Returns:
    --------
    HybridMusicDataset
        Dataset with synthetic data
    """
    return HybridMusicDataset(
        mode='synthetic',
        synthetic_size=n_samples,
        **kwargs
    )


def load_real_dataset(task: str, data_dir: str = './data', **kwargs) -> HybridMusicDataset:
    """
    Convenience function to load real dataset for a specific task.
    
    Parameters:
    -----------
    task : str
        One of ['easy', 'medium', 'hard']
    data_dir : str
        Base data directory
    **kwargs
        Additional arguments passed to HybridMusicDataset
        
    Returns:
    --------
    HybridMusicDataset
        Dataset with real data
    """
    mode_map = {
        'easy': 'easy_text',
        'medium': 'medium_audio',
        'hard': 'hard_fusion'
    }
    
    mode = mode_map.get(task.lower())
    if mode is None:
        raise ValueError(f"task must be one of {list(mode_map.keys())}, got '{task}'")
    
    return HybridMusicDataset(mode=mode, data_dir=data_dir, **kwargs)


if __name__ == '__main__':
    # Test synthetic data generation
    print("=" * 60)
    print("Testing HybridMusicDataset")
    print("=" * 60)
    
    # Test synthetic mode
    dataset = HybridMusicDataset(mode='synthetic', synthetic_size=500)
    print(f"\nDataset length: {len(dataset)}")
    print(f"Sample keys: {list(dataset[0].keys())}")
    
    # Test data retrieval for each task
    for task in ['easy', 'medium', 'hard']:
        data, labels = dataset.get_data_for_task(task)
        print(f"\n{task.upper()} task data shape: {data.shape}")
    
    # Test DataLoader
    loader = dataset.get_dataloader('medium', batch_size=32)
    batch_data, batch_labels = next(iter(loader))
    print(f"\nBatch shape: {batch_data.shape}")
    print(f"Batch labels shape: {batch_labels.shape}")
