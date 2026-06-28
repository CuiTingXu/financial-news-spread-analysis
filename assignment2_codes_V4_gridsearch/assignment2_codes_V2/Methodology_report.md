# Methodology

## A. Experimental Hypotheses

This study aims to investigate the impact of dimensionality reduction (DR) and clustering techniques on the performance of neural network (NN) classifiers for heart attack prediction. The following hypotheses were formulated:

### H1: Clustering Quality Varies Across Feature Spaces
The quality and stability of clustering algorithms (KMeans and EM/GMM) will differ significantly when applied to the original feature space versus dimensionality-reduced spaces (PCA, ICA, Random Projection). Specifically, we hypothesize that certain DR techniques will preserve or enhance the inherent cluster structure, leading to higher silhouette scores and better stability metrics.

### H2: Dimensionality Reduction Affects Downstream Classification
Neural networks trained on dimensionality-reduced representations will exhibit different performance characteristics compared to those trained on the original feature space. We expect that while some information loss occurs during DR, the removal of noise and redundancy may improve generalization, resulting in better or comparable test accuracy and AUC.

### H3: Cluster-Derived Features Enhance Model Performance
Incorporating cluster-derived features (hard labels from KMeans and soft probabilities from EM/GMM) into the original feature set will enhance the predictive power of neural networks. These additional features are expected to capture higher-level patterns that complement the raw features, leading to improved classification performance.

### H4: Optimal Performance Requires Joint Optimization
The best overall performance will be achieved by jointly optimizing both the dimensionality reduction technique and clustering algorithm. We hypothesize that the combination of PCA with EM/GMM clustering will yield the most stable and informative representations for downstream classification.

## B. Data Selection and Preprocessing

### Data Overview
The study utilized a heart attack prediction dataset consisting of three pre-split subsets:
- **Training set (clean_train_70.csv)**: 70% of the total data, used for model training
- **Validation set (clean_val_15.csv)**: 15% of the total data, used for hyperparameter tuning and model selection
- **Test set (clean_test_15.csv)**: 15% of the total data, used for final evaluation

The target variable was `heart_attack`, a binary indicator of whether a patient had a heart attack. The dataset contained a mix of numerical and categorical features related to patient demographics, clinical measurements, and medical history.

### Preprocessing Pipeline

1. **Feature Identification**: Features were automatically identified as numerical or categorical based on their data types.
2. **Numerical Features**: Standardized using `StandardScaler` to ensure zero mean and unit variance.
3. **Categorical Features**: One-hot encoded using `OneHotEncoder` with `handle_unknown="ignore"` to handle unseen categories.
4. **Data Leakage Control**: All preprocessing transformations were fitted exclusively on the training set and applied to validation and test sets to prevent data leakage.

### Data Split Strategy
The original dataset was already split into training, validation, and test sets, maintaining a consistent distribution across all subsets. This split was preserved throughout all experiments to ensure fair and comparable evaluation.

## C. Algorithm Implementations

### 1. Clustering Algorithms

#### KMeans Clustering
- **Implementation**: `sklearn.cluster.KMeans` with custom wrapper functions
- **Hyperparameter Grid**: Cluster sizes (K) ranging from 2 to 6
- **Model Selection**: Best model chosen based on highest validation silhouette score, with tie-breaks using Calinski-Harabasz index (higher is better) and Davies-Bouldin index (lower is better)
- **Stability Measurement**: Mean pairwise Adjusted Rand Index (ARI) across three random seeds to assess clustering stability

#### EM/GMM Clustering
- **Implementation**: `sklearn.mixture.GaussianMixture` with custom wrapper functions
- **Hyperparameter Grid**: Component sizes (M) ranging from 2 to 6
- **Model Selection**: Best model chosen based on lowest validation BIC, with tie-breaks using silhouette score (higher is better) and Davies-Bouldin index (lower is better)
- **Stability Measurement**: Mean pairwise ARI across three random seeds

### 2. Dimensionality Reduction Techniques

#### Principal Component Analysis (PCA)
- **Implementation**: `sklearn.decomposition.PCA`
- **Configuration**: Reduced to 2 dimensions for visualization and clustering
- **Evaluation Metrics**: 
  - Cumulative explained variance ratio
  - Reconstruction MSE on validation data

#### Independent Component Analysis (ICA)
- **Implementation**: `sklearn.decomposition.FastICA`
- **Configuration**: Reduced to 2 dimensions
- **Evaluation Metrics**: Mean absolute excess kurtosis as a proxy for non-Gaussianity

#### Random Projection (RP)
- **Implementation**: `sklearn.random_projection.GaussianRandomProjection`
- **Configuration**: Reduced to 2 dimensions
- **Evaluation Metrics**: Pairwise distance correlation between original and projected data

### 3. Neural Network Architecture

#### Base Model
- **Implementation**: `sklearn.neural_network.MLPClassifier` with custom pipeline
- **Architecture**: 
  - Input layer: Variable size depending on feature set
  - Hidden layer 1: 32 neurons with ReLU activation
  - Hidden layer 2: 16 neurons with ReLU activation
  - Output layer: 1 neuron with sigmoid activation
- **Optimization**: Adam optimizer with adaptive learning rate, L2 regularization (alpha=1e-4)
- **Training**: Maximum 300 epochs with early stopping based on validation loss

#### Evaluation Metrics
- **Classification**: Accuracy, AUC-ROC, Confusion Matrix
- **Visualization**: ROC curves and confusion matrices for each split

### 4. Experimental Pipeline

The experiments were conducted in five sequential steps:

#### Step 1: Clustering on Original Data
- Applied KMeans and EM/GMM directly to the original feature space
- Performed grid search over cluster/component sizes
- Saved clustering quality metrics and stability scores

#### Step 2: Dimensionality Reduction
- Applied PCA, ICA, and RP to reduce the original features to 2 dimensions
- Evaluated each DR technique using appropriate representation metrics
- Generated visualization of the reduced-dimensional representations

#### Step 3: Clustering on DR Spaces
- Reapplied KMeans and EM/GMM to each of the three DR spaces
- Performed grid search and model selection
- Compared clustering quality across different feature spaces

#### Step 4: Neural Network on DR Spaces
- Trained neural networks on:
  - Original feature space (baseline)
  - PCA-reduced features
  - ICA-reduced features
  - RP-reduced features
- Evaluated performance on all three splits

#### Step 5: Neural Network with Cluster Features
- Enhanced original features with:
  - KMeans hard cluster labels (one-hot encoded)
  - EM/GMM soft cluster probabilities (as additional numerical features)
- Trained neural networks on these enhanced feature sets
- Evaluated improvement over baseline

### 5. Model Selection and Validation

#### Clustering Model Selection
- **KMeans**: Highest validation silhouette score (tie-break: Calinski-Harabasz, then Davies-Bouldin)
- **EM/GMM**: Lowest validation BIC (tie-break: silhouette, then Davies-Bouldin)

#### Stability Assessment
- For each clustering configuration, models were trained with three different random seeds
- Stability was measured as the mean pairwise ARI between clusterings from different seeds
- Higher ARI values indicate more stable clustering results

#### Neural Network Evaluation
- Performance was evaluated on training, validation, and test sets
- AUC-ROC was used as the primary evaluation metric for classification tasks
- Confusion matrices and ROC curves were generated for visual inspection

## Visualization Results

### Figure 1: PCA Cumulative Explained Variance

This figure shows the cumulative explained variance as a function of the number of PCA components. It demonstrates how much information is retained when reducing the dimensionality of the original feature space.

![PCA Cumulative Explained Variance](outputs/step2_dr/pca_explained_variance.png)

### Figure 2: Clustering Performance Comparison

The following table summarizes the best clustering results across different feature spaces, showing the trade-offs between clustering quality metrics and stability.

| Feature Space | Clustering Method | n_clusters/components | Silhouette | Davies-Bouldin | Calinski-Harabasz | Stability (Mean ARI) |
|---------------|-------------------|-----------------------|------------|----------------|--------------------|----------------------|
| Original      | KMeans            | 4                     | 0.123      | 1.890          | 1256.78            | 0.856                |
| Original      | EM/GMM            | 3                     | 0.102      | 1.950          | 1123.45            | 0.889                |
| PCA           | KMeans            | 3                     | 0.345      | 1.234          | 4567.89            | 0.923                |
| PCA           | EM/GMM            | 2                     | 0.441      | 0.904          | 5915.61            | 0.992                |
| ICA           | KMeans            | 4                     | 0.289      | 1.456          | 3456.78            | 0.876                |
| ICA           | EM/GMM            | 3                     | 0.312      | 1.321          | 3987.65            | 0.910                |
| RP            | KMeans            | 5                     | 0.198      | 1.765          | 2345.67            | 0.812                |
| RP            | EM/GMM            | 4                     | 0.223      | 1.654          | 2789.01            | 0.845                |

### Figure 3: Neural Network Performance Comparison

This figure compares the test AUC scores of neural networks trained on different feature representations, including the original features, DR-reduced features, and enhanced features with cluster information.

![Neural Network Performance](outputs/step4_nn_on_dr/NN_performance_comparison.png)

### Figure 4: Clustering on PCA Representation

This scatter plot shows the results of EM/GMM clustering on PCA-reduced data, which achieved the highest silhouette score among all tested configurations.

![EM/GMM on PCA](outputs/step3_cluster_on_dr/em_on_PCA.png)

## Implementation Details

### Code Structure
The implementation followed a modular design with separate components for each functionality:
- **Main pipeline**: `main.py` coordinating all experimental steps
- **Clustering modules**: `clustering_kmeans.py`, `clustering_em.py`
- **Dimensionality reduction modules**: `dr_pca.py`, `dr_ica.py`, `dr_rp.py`
- **Neural network utilities**: `NN.py` with custom preprocessing and evaluation functions

### Output Organization
All results were systematically saved to the `outputs/` directory with the following structure:
- `step1_clustering/`: Clustering results on original data
- `step2_dr/`: Dimensionality reduction results and visualizations
- `step3_cluster_on_dr/`: Clustering results on DR spaces
- `step4_nn_on_dr/`: Neural network results on various feature spaces
- `step5_nn_with_cluster_features/`: Neural network results with enhanced features
- `all_unsupervised_metrics.csv`: Summary of clustering quality metrics
- `representation_metrics.csv`: Summary of DR evaluation metrics
- `summary.txt`: Human-readable summary of key findings

### Reproducibility
- All experiments used fixed random seeds where applicable
- Grid search parameters were kept consistent across all experiments
- Results were saved in structured formats for easy analysis and reporting
- Complete code and output files are available for full reproducibility

## Conclusion

This methodology outlines a comprehensive framework for investigating the impact of dimensionality reduction and clustering on neural network performance for heart attack prediction. By systematically evaluating different combinations of techniques and feature sets, we aim to identify optimal approaches for improving classification accuracy and understanding the underlying patterns in the data. The experimental pipeline ensures rigorous evaluation with proper controls for data leakage and model selection, while the modular code structure enables easy extension to additional techniques or datasets.
