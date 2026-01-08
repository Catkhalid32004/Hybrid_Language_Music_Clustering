"""
Clustering Module
==================
Implements clustering algorithms for VAE latent space analysis:
- K-Means Clustering
- DBSCAN (Density-Based Spatial Clustering)

Also provides utilities for finding optimal cluster numbers
and visualizing clusters.
"""

import numpy as np
from typing import Tuple, Dict, List, Optional, Union
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import warnings


# =============================================================================
# K-MEANS CLUSTERING
# =============================================================================

class KMeansClustering:
    """
    K-Means clustering wrapper with additional utilities.
    
    Parameters:
    -----------
    n_clusters : int
        Number of clusters
    random_state : int
        Random seed for reproducibility
    n_init : int
        Number of initializations
    max_iter : int
        Maximum iterations
    """
    
    def __init__(
        self,
        n_clusters: int = 5,
        random_state: int = 42,
        n_init: int = 10,
        max_iter: int = 300
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state
        
        self.model = KMeans(
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=n_init,
            max_iter=max_iter
        )
        
        self.labels_ = None
        self.cluster_centers_ = None
        self.inertia_ = None
    
    def fit(self, X: np.ndarray) -> 'KMeansClustering':
        """
        Fit K-Means to data.
        
        Parameters:
        -----------
        X : np.ndarray
            Data matrix of shape (n_samples, n_features)
            
        Returns:
        --------
        self
        """
        self.model.fit(X)
        self.labels_ = self.model.labels_
        self.cluster_centers_ = self.model.cluster_centers_
        self.inertia_ = self.model.inertia_
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict cluster labels for new data."""
        return self.model.predict(X)
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_
    
    def get_labels(self) -> np.ndarray:
        """Get cluster labels."""
        return self.labels_
    
    def get_cluster_centers(self) -> np.ndarray:
        """Get cluster centers."""
        return self.cluster_centers_


class DBSCANClustering:
    """
    DBSCAN clustering wrapper.
    
    DBSCAN is density-based and doesn't require specifying number of clusters.
    Good for discovering clusters of arbitrary shape.
    
    Parameters:
    -----------
    eps : float
        Maximum distance between points in a cluster
    min_samples : int
        Minimum points to form a dense region
    metric : str
        Distance metric
    """
    
    def __init__(
        self,
        eps: float = 0.5,
        min_samples: int = 5,
        metric: str = 'euclidean'
    ):
        self.eps = eps
        self.min_samples = min_samples
        self.metric = metric
        
        self.model = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric=metric
        )
        
        self.labels_ = None
        self.n_clusters_ = None
        self.n_noise_ = None
    
    def fit(self, X: np.ndarray) -> 'DBSCANClustering':
        """
        Fit DBSCAN to data.
        
        Parameters:
        -----------
        X : np.ndarray
            Data matrix of shape (n_samples, n_features)
            
        Returns:
        --------
        self
        """
        self.model.fit(X)
        self.labels_ = self.model.labels_
        
        # Count clusters (excluding noise labeled as -1)
        self.n_clusters_ = len(set(self.labels_)) - (1 if -1 in self.labels_ else 0)
        self.n_noise_ = list(self.labels_).count(-1)
        
        return self
    
    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Fit and return cluster labels."""
        self.fit(X)
        return self.labels_
    
    def get_labels(self) -> np.ndarray:
        """Get cluster labels."""
        return self.labels_
    
    def get_n_clusters(self) -> int:
        """Get number of clusters found."""
        return self.n_clusters_
    
    def get_n_noise(self) -> int:
        """Get number of noise points."""
        return self.n_noise_


# =============================================================================
# OPTIMAL CLUSTER SELECTION
# =============================================================================

def find_optimal_k_elbow(
    X: np.ndarray,
    k_range: Tuple[int, int] = (2, 11),
    random_state: int = 42
) -> Dict[str, Union[List[float], int]]:
    """
    Find optimal K using Elbow Method.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    k_range : Tuple[int, int]
        Range of K values to try (min, max)
    random_state : int
        Random seed
        
    Returns:
    --------
    Dict containing:
        - k_values: List of K values
        - inertias: List of inertia values
        - optimal_k: Suggested optimal K
    """
    k_values = list(range(k_range[0], k_range[1]))
    inertias = []
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        kmeans.fit(X)
        inertias.append(kmeans.inertia_)
    
    # Find elbow using rate of change
    # Simplified: find where the second derivative is maximum
    if len(inertias) > 2:
        first_diff = np.diff(inertias)
        second_diff = np.diff(first_diff)
        optimal_idx = np.argmax(second_diff) + 2  # +2 to account for diff shifts
        optimal_k = k_values[min(optimal_idx, len(k_values) - 1)]
    else:
        optimal_k = k_values[0]
    
    return {
        'k_values': k_values,
        'inertias': inertias,
        'optimal_k': optimal_k
    }


def find_optimal_k_silhouette(
    X: np.ndarray,
    k_range: Tuple[int, int] = (2, 11),
    random_state: int = 42
) -> Dict[str, Union[List[float], int]]:
    """
    Find optimal K using Silhouette Score.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    k_range : Tuple[int, int]
        Range of K values to try
    random_state : int
        Random seed
        
    Returns:
    --------
    Dict containing:
        - k_values: List of K values
        - silhouette_scores: List of silhouette scores
        - optimal_k: K with highest silhouette score
    """
    from sklearn.metrics import silhouette_score
    
    k_values = list(range(k_range[0], k_range[1]))
    silhouette_scores = []
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = kmeans.fit_predict(X)
        # Check if we have at least 2 unique labels for silhouette
        n_unique = len(np.unique(labels))
        if n_unique < 2:
            score = -1.0  # Invalid score for single cluster
        else:
            try:
                score = silhouette_score(X, labels)
            except ValueError:
                score = -1.0
        silhouette_scores.append(score)
    
    # If all scores are -1, default to k=2
    if max(silhouette_scores) == -1.0:
        optimal_k = 2
    else:
        optimal_k = k_values[np.argmax(silhouette_scores)]
    
    return {
        'k_values': k_values,
        'silhouette_scores': silhouette_scores,
        'optimal_k': optimal_k
    }


def find_optimal_dbscan_params(
    X: np.ndarray,
    eps_range: Tuple[float, float] = (0.1, 2.0),
    n_eps: int = 20,
    min_samples_range: Tuple[int, int] = (3, 10)
) -> Dict[str, Union[float, int]]:
    """
    Find optimal DBSCAN parameters using silhouette score.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    eps_range : Tuple[float, float]
        Range of eps values
    n_eps : int
        Number of eps values to try
    min_samples_range : Tuple[int, int]
        Range of min_samples values
        
    Returns:
    --------
    Dict containing optimal parameters
    """
    from sklearn.metrics import silhouette_score
    
    best_score = -1
    best_params = {'eps': 0.5, 'min_samples': 5}
    
    eps_values = np.linspace(eps_range[0], eps_range[1], n_eps)
    min_samples_values = range(min_samples_range[0], min_samples_range[1] + 1)
    
    for eps in eps_values:
        for min_samples in min_samples_values:
            dbscan = DBSCAN(eps=eps, min_samples=min_samples)
            labels = dbscan.fit_predict(X)
            
            # Skip if only one cluster or all noise
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            if n_clusters < 2:
                continue
            
            # Calculate silhouette (excluding noise points)
            mask = labels != -1
            if mask.sum() < 2:
                continue
            
            try:
                score = silhouette_score(X[mask], labels[mask])
                if score > best_score:
                    best_score = score
                    best_params = {
                        'eps': eps,
                        'min_samples': min_samples,
                        'n_clusters': n_clusters,
                        'silhouette': score
                    }
            except:
                continue
    
    return best_params


# =============================================================================
# VISUALIZATION UTILITIES
# =============================================================================

def reduce_dimensions(
    X: np.ndarray,
    method: str = 'tsne',
    n_components: int = 2,
    random_state: int = 42,
    **kwargs
) -> np.ndarray:
    """
    Reduce dimensionality for visualization.
    
    Parameters:
    -----------
    X : np.ndarray
        High-dimensional data
    method : str
        'tsne' or 'pca'
    n_components : int
        Number of components (2 or 3)
    random_state : int
        Random seed
    **kwargs
        Additional arguments for the method
        
    Returns:
    --------
    np.ndarray
        Reduced data of shape (n_samples, n_components)
    """
    if method.lower() == 'tsne':
        # For t-SNE, first reduce with PCA if dimensions are high
        if X.shape[1] > 50:
            pca = PCA(n_components=50, random_state=random_state)
            X = pca.fit_transform(X)
        
        perplexity = kwargs.get('perplexity', min(30, X.shape[0] - 1))
        tsne = TSNE(
            n_components=n_components,
            random_state=random_state,
            perplexity=perplexity,
            max_iter=kwargs.get('max_iter', 1000)
        )
        return tsne.fit_transform(X)
    
    elif method.lower() == 'pca':
        pca = PCA(n_components=n_components, random_state=random_state)
        return pca.fit_transform(X)
    
    else:
        raise ValueError(f"Unknown method: {method}. Use 'tsne' or 'pca'")


def plot_clusters(
    X: np.ndarray,
    labels: np.ndarray,
    true_labels: Optional[np.ndarray] = None,
    method: str = 'tsne',
    title: str = 'Cluster Visualization',
    figsize: Tuple[int, int] = (12, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot cluster visualization.
    
    Parameters:
    -----------
    X : np.ndarray
        Data (high-dimensional or already reduced)
    labels : np.ndarray
        Predicted cluster labels
    true_labels : np.ndarray, optional
        Ground truth labels for comparison
    method : str
        Dimensionality reduction method if X is high-dimensional
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Path to save the figure
        
    Returns:
    --------
    plt.Figure
        Matplotlib figure
    """
    # Reduce dimensions if needed
    if X.shape[1] > 2:
        X_reduced = reduce_dimensions(X, method=method)
    else:
        X_reduced = X
    
    n_plots = 2 if true_labels is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=figsize)
    
    if n_plots == 1:
        axes = [axes]
    
    # Plot predicted clusters
    scatter = axes[0].scatter(
        X_reduced[:, 0], X_reduced[:, 1],
        c=labels, cmap='tab10', alpha=0.7, s=30
    )
    axes[0].set_title(f'{title} (Predicted)')
    axes[0].set_xlabel('Component 1')
    axes[0].set_ylabel('Component 2')
    plt.colorbar(scatter, ax=axes[0], label='Cluster')
    
    # Plot true labels if available
    if true_labels is not None:
        scatter2 = axes[1].scatter(
            X_reduced[:, 0], X_reduced[:, 1],
            c=true_labels, cmap='tab10', alpha=0.7, s=30
        )
        axes[1].set_title(f'{title} (True Labels)')
        axes[1].set_xlabel('Component 1')
        axes[1].set_ylabel('Component 2')
        plt.colorbar(scatter2, ax=axes[1], label='True Label')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_elbow_curve(
    k_values: List[int],
    inertias: List[float],
    optimal_k: int = None,
    title: str = 'Elbow Method',
    figsize: Tuple[int, int] = (8, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot elbow curve for K selection.
    
    Parameters:
    -----------
    k_values : List[int]
        K values tested
    inertias : List[float]
        Inertia values
    optimal_k : int, optional
        Optimal K to highlight
    title : str
        Plot title
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Path to save
        
    Returns:
    --------
    plt.Figure
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
    
    if optimal_k is not None:
        idx = k_values.index(optimal_k)
        ax.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
        ax.plot(optimal_k, inertias[idx], 'r*', markersize=15)
    
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Inertia')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


def plot_silhouette_scores(
    k_values: List[int],
    scores: List[float],
    optimal_k: int = None,
    title: str = 'Silhouette Score vs K',
    figsize: Tuple[int, int] = (8, 5),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot silhouette scores for K selection.
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    ax.plot(k_values, scores, 'go-', linewidth=2, markersize=8)
    
    if optimal_k is not None:
        idx = k_values.index(optimal_k)
        ax.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal K={optimal_k}')
        ax.plot(optimal_k, scores[idx], 'r*', markersize=15)
    
    ax.set_xlabel('Number of Clusters (K)')
    ax.set_ylabel('Silhouette Score')
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# =============================================================================
# CLUSTERING PIPELINE
# =============================================================================

class ClusteringPipeline:
    """
    End-to-end clustering pipeline.
    
    Combines preprocessing, clustering, and evaluation.
    """
    
    def __init__(
        self,
        algorithm: str = 'kmeans',
        n_clusters: int = None,
        scale_data: bool = True,
        random_state: int = 42
    ):
        self.algorithm = algorithm.lower()
        self.n_clusters = n_clusters
        self.scale_data = scale_data
        self.random_state = random_state
        
        self.scaler = StandardScaler() if scale_data else None
        self.clusterer = None
        self.labels_ = None
    
    def fit(self, X: np.ndarray) -> 'ClusteringPipeline':
        """
        Fit the clustering pipeline.
        
        Parameters:
        -----------
        X : np.ndarray
            Data matrix
            
        Returns:
        --------
        self
        """
        # Scale data
        if self.scale_data:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = X
        
        # Initialize clusterer
        if self.algorithm == 'kmeans':
            if self.n_clusters is None:
                # Auto-select K using silhouette
                result = find_optimal_k_silhouette(X_scaled, random_state=self.random_state)
                self.n_clusters = result['optimal_k']
                print(f"Auto-selected K={self.n_clusters}")
            
            self.clusterer = KMeansClustering(
                n_clusters=self.n_clusters,
                random_state=self.random_state
            )
        
        elif self.algorithm == 'dbscan':
            # Auto-select parameters
            params = find_optimal_dbscan_params(X_scaled)
            print(f"Auto-selected DBSCAN params: eps={params['eps']:.3f}, min_samples={params['min_samples']}")
            
            self.clusterer = DBSCANClustering(
                eps=params['eps'],
                min_samples=params['min_samples']
            )
        
        else:
            raise ValueError(f"Unknown algorithm: {self.algorithm}")
        
        # Fit and get labels
        self.labels_ = self.clusterer.fit_predict(X_scaled)
        
        return self
    
    def get_labels(self) -> np.ndarray:
        """Get cluster labels."""
        return self.labels_
    
    def visualize(
        self,
        X: np.ndarray,
        true_labels: np.ndarray = None,
        method: str = 'tsne',
        **kwargs
    ) -> plt.Figure:
        """Visualize clustering results."""
        return plot_clusters(
            X, self.labels_,
            true_labels=true_labels,
            method=method,
            **kwargs
        )


if __name__ == '__main__':
    # Test clustering
    print("=" * 60)
    print("Testing Clustering Module")
    print("=" * 60)
    
    # Generate test data
    from sklearn.datasets import make_blobs
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=10, random_state=42)
    
    # Test K-Means
    print("\n--- K-Means Clustering ---")
    kmeans = KMeansClustering(n_clusters=4)
    labels = kmeans.fit_predict(X)
    print(f"Cluster labels: {np.unique(labels)}")
    
    # Test DBSCAN
    print("\n--- DBSCAN Clustering ---")
    dbscan = DBSCANClustering(eps=1.5, min_samples=5)
    labels_db = dbscan.fit_predict(X)
    print(f"Clusters found: {dbscan.get_n_clusters()}")
    print(f"Noise points: {dbscan.get_n_noise()}")
    
    # Test optimal K finding
    print("\n--- Finding Optimal K ---")
    elbow_result = find_optimal_k_elbow(X)
    print(f"Optimal K (Elbow): {elbow_result['optimal_k']}")
    
    silhouette_result = find_optimal_k_silhouette(X)
    print(f"Optimal K (Silhouette): {silhouette_result['optimal_k']}")
    
    # Test pipeline
    print("\n--- Clustering Pipeline ---")
    pipeline = ClusteringPipeline(algorithm='kmeans', scale_data=True)
    pipeline.fit(X)
    print(f"Pipeline labels: {np.unique(pipeline.get_labels())}")
