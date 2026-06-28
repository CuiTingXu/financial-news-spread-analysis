How to run (Assignment 2 pipeline)

1) Ensure you are inside this folder (same folder contains):
   - main.py
   - NN.py
   - clean_train_70.csv, clean_val_15.csv, clean_test_15.csv
   - clustering_kmeans.py, clustering_em.py, dr_rp.py, dr_pca.py, dr_ica.py

2) Run:
   python main.py

3) Outputs will be written to:
   outputs/

Key outputs (for your 8-page report):
- outputs/all_unsupervised_metrics.csv
    * Step 1 & Step 3: clustering quality metrics on the SELECTED (best) settings.
- outputs/representation_metrics.csv
    * Step 2: representation/embedding metrics (PCA variance + recon MSE, ICA kurtosis proxy, RP distance preservation).
- outputs/step1_cluster_original/grid_kmeans_original.csv
- outputs/step1_cluster_original/grid_em_original.csv
    * Full grid-search tables on ORIGINAL space (validation metrics + stability + selected flag).
- outputs/step3_cluster_on_dr/grid_kmeans_on_PCA.csv / grid_em_on_PCA.csv (and similarly for ICA, RP)
    * Full grid-search tables on each DR space (validation metrics + stability + selected flag).
- outputs/step4_nn_on_dr/nn_on_dr_summary.csv
    * Step 4: downstream NN on ORIGINAL baseline vs PCA/ICA/RP representations.
- outputs/step5_nn_with_cluster_features/nn_with_cluster_features_summary.csv
    * Step 5: downstream NN with cluster-derived features (KMeans hard label; EM soft probabilities).
- outputs/summary.txt
    * Short human-readable summary, including chosen K/M and why.

Model selection rule (kept simple + explainable for the report):
- KMeans: pick the run with highest validation SILHOUETTE (tie-break: highest Calinski-Harabasz, then lowest Davies-Bouldin).
- EM/GMM: pick the run with lowest validation BIC (tie-break: highest silhouette, then lowest Davies-Bouldin).
- Stability: mean pairwise ARI across repeated seeds on validation labels (higher = more stable).

Notes on data leakage control:
- For clustering & DR: preprocessing (scaler + one-hot) is FIT on train only, then applied to val/test.
- Clustering/DR models are FIT on train only, then predict/transform val/test.
- NN training uses the same train/val/test files you provided (already split).
