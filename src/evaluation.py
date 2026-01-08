"""
Evaluation Metrics Module
==========================
Implements comprehensive clustering evaluation metrics:

Internal Metrics (no ground truth required):
- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index

External Metrics (require ground truth):
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Cluster Purity

Also provides utilities for generating evaluation reports.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
    confusion_matrix
)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# INTERNAL CLUSTERING METRICS (No Ground Truth Required)
# =============================================================================

def compute_silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Silhouette Score.
    
    Measures how similar an object is to its own cluster compared to other clusters.
    Range: [-1, 1], higher is better.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix (n_samples, n_features)
    labels : np.ndarray
        Cluster labels
        
    Returns:
    --------
    float
        Silhouette score
    """
    # Filter out noise points (label == -1) if present
    mask = labels != -1
    if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
        return 0.0
    
    try:
        return silhouette_score(X[mask], labels[mask])
    except:
        return 0.0


def compute_calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Calinski-Harabasz Index (Variance Ratio Criterion).
    
    Ratio of between-cluster dispersion to within-cluster dispersion.
    Higher is better (no upper bound).
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    labels : np.ndarray
        Cluster labels
        
    Returns:
    --------
    float
        Calinski-Harabasz score
    """
    mask = labels != -1
    if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
        return 0.0
    
    try:
        return calinski_harabasz_score(X[mask], labels[mask])
    except:
        return 0.0


def compute_davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Davies-Bouldin Index.
    
    Average similarity between each cluster and its most similar cluster.
    Lower is better (minimum 0).
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    labels : np.ndarray
        Cluster labels
        
    Returns:
    --------
    float
        Davies-Bouldin score
    """
    mask = labels != -1
    if mask.sum() < 2 or len(np.unique(labels[mask])) < 2:
        return float('inf')
    
    try:
        return davies_bouldin_score(X[mask], labels[mask])
    except:
        return float('inf')


# =============================================================================
# EXTERNAL CLUSTERING METRICS (Ground Truth Required)
# =============================================================================

def compute_adjusted_rand_index(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """
    Compute Adjusted Rand Index (ARI).
    
    Measures similarity between two clusterings, adjusted for chance.
    Range: [-1, 1], 1 is perfect match, 0 is random labeling.
    
    Parameters:
    -----------
    true_labels : np.ndarray
        Ground truth cluster labels
    pred_labels : np.ndarray
        Predicted cluster labels
        
    Returns:
    --------
    float
        ARI score
    """
    # Filter out noise points
    mask = pred_labels != -1
    if mask.sum() < 2:
        return 0.0
    
    return adjusted_rand_score(true_labels[mask], pred_labels[mask])


def compute_normalized_mutual_info(
    true_labels: np.ndarray, 
    pred_labels: np.ndarray,
    average_method: str = 'arithmetic'
) -> float:
    """
    Compute Normalized Mutual Information (NMI).
    
    Measures mutual information between two clusterings, normalized to [0, 1].
    1 is perfect correlation.
    
    Parameters:
    -----------
    true_labels : np.ndarray
        Ground truth cluster labels
    pred_labels : np.ndarray
        Predicted cluster labels
    average_method : str
        Normalization method ('arithmetic', 'geometric', 'min', 'max')
        
    Returns:
    --------
    float
        NMI score
    """
    mask = pred_labels != -1
    if mask.sum() < 2:
        return 0.0
    
    return normalized_mutual_info_score(
        true_labels[mask], 
        pred_labels[mask],
        average_method=average_method
    )


def compute_cluster_purity(true_labels: np.ndarray, pred_labels: np.ndarray) -> float:
    """
    Compute Cluster Purity.
    
    Measures the extent to which clusters contain a single class.
    Range: [0, 1], higher is better.
    
    Purity = (1/N) * sum over clusters of max class count in each cluster
    
    Parameters:
    -----------
    true_labels : np.ndarray
        Ground truth labels
    pred_labels : np.ndarray
        Predicted cluster labels
        
    Returns:
    --------
    float
        Purity score
    """
    # Filter out noise
    mask = pred_labels != -1
    true_labels_filtered = true_labels[mask]
    pred_labels_filtered = pred_labels[mask]
    
    if len(true_labels_filtered) == 0:
        return 0.0
    
    # Build contingency matrix
    contingency = confusion_matrix(true_labels_filtered, pred_labels_filtered)
    
    # Purity is sum of maximum counts in each column, divided by total
    purity = np.sum(np.max(contingency, axis=0)) / len(true_labels_filtered)
    
    return purity


def compute_homogeneity_completeness_vmeasure(
    true_labels: np.ndarray,
    pred_labels: np.ndarray
) -> Dict[str, float]:
    """
    Compute Homogeneity, Completeness, and V-measure.
    
    - Homogeneity: Each cluster contains only members of a single class
    - Completeness: All members of a class are assigned to the same cluster
    - V-measure: Harmonic mean of homogeneity and completeness
    
    Parameters:
    -----------
    true_labels : np.ndarray
        Ground truth labels
    pred_labels : np.ndarray
        Predicted cluster labels
        
    Returns:
    --------
    Dict[str, float]
        Dictionary with homogeneity, completeness, v_measure
    """
    from sklearn.metrics import homogeneity_completeness_v_measure
    
    mask = pred_labels != -1
    if mask.sum() < 2:
        return {'homogeneity': 0.0, 'completeness': 0.0, 'v_measure': 0.0}
    
    h, c, v = homogeneity_completeness_v_measure(
        true_labels[mask], 
        pred_labels[mask]
    )
    
    return {
        'homogeneity': h,
        'completeness': c,
        'v_measure': v
    }


# =============================================================================
# COMPREHENSIVE METRICS CLASS
# =============================================================================

class ClusteringMetrics:
    """
    Comprehensive clustering evaluation class.
    
    Computes all internal and external metrics and provides
    formatted reports.
    """
    
    def __init__(self):
        self.results = {}
    
    def evaluate(
        self,
        X: np.ndarray,
        pred_labels: np.ndarray,
        true_labels: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Evaluate clustering with all available metrics.
        
        Parameters:
        -----------
        X : np.ndarray
            Data matrix
        pred_labels : np.ndarray
            Predicted cluster labels
        true_labels : np.ndarray, optional
            Ground truth labels (enables external metrics)
            
        Returns:
        --------
        Dict[str, float]
            Dictionary of all computed metrics
        """
        self.results = {}
        
        # Internal metrics (always computed)
        self.results['silhouette'] = compute_silhouette(X, pred_labels)
        self.results['calinski_harabasz'] = compute_calinski_harabasz(X, pred_labels)
        self.results['davies_bouldin'] = compute_davies_bouldin(X, pred_labels)
        
        # Cluster statistics
        unique_labels = np.unique(pred_labels)
        n_clusters = len(unique_labels) - (1 if -1 in unique_labels else 0)
        n_noise = np.sum(pred_labels == -1)
        
        self.results['n_clusters'] = n_clusters
        self.results['n_noise'] = n_noise
        self.results['n_samples'] = len(pred_labels)
        
        # External metrics (if ground truth available)
        if true_labels is not None:
            self.results['adjusted_rand_index'] = compute_adjusted_rand_index(
                true_labels, pred_labels
            )
            self.results['normalized_mutual_info'] = compute_normalized_mutual_info(
                true_labels, pred_labels
            )
            self.results['cluster_purity'] = compute_cluster_purity(
                true_labels, pred_labels
            )
            
            # Homogeneity, Completeness, V-measure
            hcv = compute_homogeneity_completeness_vmeasure(true_labels, pred_labels)
            self.results.update(hcv)
        
        return self.results
    
    def get_results(self) -> Dict[str, float]:
        """Get the last computed results."""
        return self.results
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to a pandas DataFrame."""
        df = pd.DataFrame([self.results])
        return df.T.rename(columns={0: 'Value'})
    
    def print_report(self):
        """Print a formatted evaluation report."""
        print("\n" + "=" * 50)
        print("CLUSTERING EVALUATION REPORT")
        print("=" * 50)
        
        # Cluster statistics
        print(f"\n📊 Cluster Statistics:")
        print(f"  • Number of clusters: {self.results.get('n_clusters', 'N/A')}")
        print(f"  • Number of samples: {self.results.get('n_samples', 'N/A')}")
        print(f"  • Noise points: {self.results.get('n_noise', 'N/A')}")
        
        # Internal metrics
        print(f"\n📈 Internal Metrics (no ground truth required):")
        print(f"  • Silhouette Score: {self.results.get('silhouette', 0):.4f}")
        print(f"    (Range: [-1, 1], higher is better)")
        print(f"  • Calinski-Harabasz Index: {self.results.get('calinski_harabasz', 0):.4f}")
        print(f"    (Higher is better)")
        print(f"  • Davies-Bouldin Index: {self.results.get('davies_bouldin', 0):.4f}")
        print(f"    (Lower is better)")
        
        # External metrics (if available)
        if 'adjusted_rand_index' in self.results:
            print(f"\n📐 External Metrics (with ground truth):")
            print(f"  • Adjusted Rand Index (ARI): {self.results['adjusted_rand_index']:.4f}")
            print(f"    (Range: [-1, 1], 1 is perfect)")
            print(f"  • Normalized Mutual Info (NMI): {self.results['normalized_mutual_info']:.4f}")
            print(f"    (Range: [0, 1], 1 is perfect)")
            print(f"  • Cluster Purity: {self.results['cluster_purity']:.4f}")
            print(f"    (Range: [0, 1], 1 is perfect)")
            
            if 'homogeneity' in self.results:
                print(f"\n  Additional V-measure metrics:")
                print(f"  • Homogeneity: {self.results['homogeneity']:.4f}")
                print(f"  • Completeness: {self.results['completeness']:.4f}")
                print(f"  • V-measure: {self.results['v_measure']:.4f}")
        
        print("\n" + "=" * 50)
    
    def plot_confusion_matrix(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
        title: str = 'Cluster-Class Confusion Matrix',
        figsize: Tuple[int, int] = (10, 8),
        save_path: Optional[str] = None
    ) -> plt.Figure:
        """
        Plot confusion matrix between clusters and true classes.
        
        Parameters:
        -----------
        true_labels : np.ndarray
            Ground truth labels
        pred_labels : np.ndarray
            Predicted cluster labels
        title : str
            Plot title
        figsize : Tuple[int, int]
            Figure size
        save_path : str, optional
            Path to save the figure
            
        Returns:
        --------
        plt.Figure
        """
        # Filter noise
        mask = pred_labels != -1
        cm = confusion_matrix(true_labels[mask], pred_labels[mask])
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues',
            ax=ax,
            cbar_kws={'label': 'Count'}
        )
        
        ax.set_xlabel('Predicted Cluster')
        ax.set_ylabel('True Class')
        ax.set_title(title)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        return fig


# =============================================================================
# COMPARISON UTILITIES
# =============================================================================

def compare_clustering_methods(
    X: np.ndarray,
    true_labels: np.ndarray,
    methods: Dict[str, np.ndarray]
) -> pd.DataFrame:
    """
    Compare multiple clustering methods.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    true_labels : np.ndarray
        Ground truth labels
    methods : Dict[str, np.ndarray]
        Dictionary of method name -> predicted labels
        
    Returns:
    --------
    pd.DataFrame
        Comparison table of all metrics
    """
    evaluator = ClusteringMetrics()
    results = []
    
    for method_name, pred_labels in methods.items():
        metrics = evaluator.evaluate(X, pred_labels, true_labels)
        metrics['method'] = method_name
        results.append(metrics)
    
    df = pd.DataFrame(results)
    df = df.set_index('method')
    
    return df


def plot_metrics_comparison(
    comparison_df: pd.DataFrame,
    metrics: List[str] = ['silhouette', 'adjusted_rand_index', 'normalized_mutual_info', 'cluster_purity'],
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot comparison of metrics across methods.
    
    Parameters:
    -----------
    comparison_df : pd.DataFrame
        DataFrame from compare_clustering_methods
    metrics : List[str]
        Metrics to plot
    figsize : Tuple[int, int]
        Figure size
    save_path : str, optional
        Path to save
        
    Returns:
    --------
    plt.Figure
    """
    available_metrics = [m for m in metrics if m in comparison_df.columns]
    
    fig, axes = plt.subplots(1, len(available_metrics), figsize=figsize)
    
    if len(available_metrics) == 1:
        axes = [axes]
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(comparison_df)))
    
    for ax, metric in zip(axes, available_metrics):
        values = comparison_df[metric].values
        methods = comparison_df.index.tolist()
        
        bars = ax.bar(methods, values, color=colors)
        ax.set_ylabel(metric.replace('_', ' ').title())
        ax.set_title(metric.replace('_', ' ').title())
        ax.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f'{val:.3f}',
                ha='center',
                va='bottom',
                fontsize=9
            )
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    return fig


# =============================================================================
# EVALUATION REPORT GENERATOR
# =============================================================================

def generate_full_report(
    X: np.ndarray,
    pred_labels: np.ndarray,
    true_labels: Optional[np.ndarray] = None,
    task_name: str = "Clustering Task",
    show_plots: bool = True
) -> Dict:
    """
    Generate a comprehensive evaluation report.
    
    Parameters:
    -----------
    X : np.ndarray
        Data matrix
    pred_labels : np.ndarray
        Predicted cluster labels
    true_labels : np.ndarray, optional
        Ground truth labels
    task_name : str
        Name of the task for the report
    show_plots : bool
        Whether to display plots
        
    Returns:
    --------
    Dict
        Complete evaluation results
    """
    print(f"\n{'#' * 60}")
    print(f"# {task_name.upper()}")
    print(f"{'#' * 60}")
    
    # Compute metrics
    evaluator = ClusteringMetrics()
    results = evaluator.evaluate(X, pred_labels, true_labels)
    
    # Print report
    evaluator.print_report()
    
    # Visualizations
    if show_plots and true_labels is not None:
        # Confusion matrix
        fig_cm = evaluator.plot_confusion_matrix(
            true_labels, pred_labels,
            title=f'{task_name} - Confusion Matrix'
        )
        plt.show()
    
    return {
        'metrics': results,
        'evaluator': evaluator
    }


if __name__ == '__main__':
    # Test evaluation metrics
    print("=" * 60)
    print("Testing Evaluation Metrics")
    print("=" * 60)
    
    # Generate test data
    from sklearn.datasets import make_blobs
    from sklearn.cluster import KMeans
    
    X, y_true = make_blobs(n_samples=300, centers=4, n_features=10, random_state=42)
    
    # Cluster with K-Means
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    y_pred = kmeans.fit_predict(X)
    
    # Evaluate
    evaluator = ClusteringMetrics()
    results = evaluator.evaluate(X, y_pred, y_true)
    
    # Print report
    evaluator.print_report()
    
    # Test individual metrics
    print("\n--- Individual Metric Tests ---")
    print(f"Silhouette: {compute_silhouette(X, y_pred):.4f}")
    print(f"Calinski-Harabasz: {compute_calinski_harabasz(X, y_pred):.4f}")
    print(f"Davies-Bouldin: {compute_davies_bouldin(X, y_pred):.4f}")
    print(f"ARI: {compute_adjusted_rand_index(y_true, y_pred):.4f}")
    print(f"NMI: {compute_normalized_mutual_info(y_true, y_pred):.4f}")
    print(f"Purity: {compute_cluster_purity(y_true, y_pred):.4f}")
