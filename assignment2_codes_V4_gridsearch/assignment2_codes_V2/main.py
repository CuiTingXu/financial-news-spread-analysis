from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics import pairwise_distances

# Use your A1 NN utilities directly
import NN  # requires NN.py in same folder

from clustering_kmeans import fit_kmeans, KMeansOutputs
from clustering_em import fit_em_gmm, EMOutputs
from dr_rp import fit_rp
from dr_pca import fit_pca
from dr_ica import fit_ica

RANDOM_STATE = 42
TARGET = getattr(NN, "TARGET", "heart_attack")


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def to_dense(X):
    """Convert sparse matrices to dense numpy arrays."""
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def scatter_2d(Z: np.ndarray, labels: np.ndarray, title: str, outpath: str) -> None:
    plt.figure()
    plt.scatter(Z[:, 0], Z[:, 1], c=labels, s=6)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def save_pca_variance(explained_var: np.ndarray, outpath: str) -> None:
    plt.figure()
    plt.plot(np.cumsum(explained_var), marker="o")
    plt.xlabel("Number of Components")
    plt.ylabel("Cumulative Explained Variance")
    plt.title("PCA Cumulative Explained Variance (train)")
    plt.tight_layout()
    plt.savefig(outpath, dpi=300)
    plt.close()


def excess_kurtosis(x: np.ndarray) -> float:
    """Mean excess kurtosis across components (a lightweight ICA 'non-Gaussianity' proxy)."""
    x = np.asarray(x)
    mu = x.mean(axis=0)
    sd = x.std(axis=0) + 1e-12
    z = (x - mu) / sd
    kurt = (z**4).mean(axis=0) - 3.0
    return float(np.mean(np.abs(kurt)))


def pca_reconstruction_mse(pca_model, X: np.ndarray) -> float:
    """Reconstruction error for PCA at chosen dimensionality."""
    Z = pca_model.transform(X)
    X_hat = pca_model.inverse_transform(Z)
    return float(np.mean((X - X_hat) ** 2))


def rp_distance_correlation(Z: np.ndarray, X_ref: np.ndarray, sample: int = 2000, random_state: int = 42) -> float:
    """How well pairwise distances are preserved (proxy for JL behaviour)."""
    rng = np.random.default_rng(random_state)
    n = min(int(sample), X_ref.shape[0])
    idx = rng.choice(X_ref.shape[0], size=n, replace=False)
    d_ref = pairwise_distances(X_ref[idx], metric="euclidean")
    d_z = pairwise_distances(Z[idx], metric="euclidean")
    # correlation over upper-triangle
    iu = np.triu_indices_from(d_ref, k=1)
    a = d_ref[iu].ravel()
    b = d_z[iu].ravel()
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def clustering_stability(
    labels_list: list[np.ndarray],
) -> float:
    """Mean pairwise ARI across repeated runs (order-invariant)."""
    if len(labels_list) < 2:
        return float("nan")
    scores = []
    for i in range(len(labels_list)):
        for j in range(i + 1, len(labels_list)):
            scores.append(adjusted_rand_score(labels_list[i], labels_list[j]))
    return float(np.mean(scores)) if scores else float("nan")


def pick_best_kmeans(grid_df: pd.DataFrame) -> pd.Series:
    """Select best KMeans run using validation silhouette (primary),
    then Calinski-Harabasz (secondary), then Davies-Bouldin (lower is better).
    Returns the best row as a Series.
    """
    df = grid_df.copy()
    # Prefer silhouette when available
    if df["silhouette"].notna().any():
        df1 = df[df["silhouette"].notna()].copy()
        df1 = df1.sort_values(
            by=["silhouette", "calinski_harabasz", "davies_bouldin"],
            ascending=[False, False, True],
        )
        return df1.iloc[0]
    # Fallback if silhouette is unavailable (e.g., single cluster)
    df = df.sort_values(by=["calinski_harabasz", "davies_bouldin"], ascending=[False, True])
    return df.iloc[0]


def pick_best_em(grid_df: pd.DataFrame) -> pd.Series:
    """Select best EM/GMM run using BIC (primary; lower is better),
    then silhouette (higher), then Davies-Bouldin (lower).
    """
    df = grid_df.copy()
    if df["bic"].notna().any():
        df1 = df[df["bic"].notna()].copy()
        df1 = df1.sort_values(
            by=["bic", "silhouette", "davies_bouldin"],
            ascending=[True, False, True],
        )
        return df1.iloc[0]
    # Fallback to silhouette if BIC not available
    return pick_best_kmeans(df)  # same logic structure


def grid_search_kmeans(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    k_list: list[int],
    stability_seeds: list[int],
    fit_sample_size: int = 15000,
    silhouette_sample_size: int = 8000,
    max_iter: int = 200,
) -> tuple[KMeansOutputs, pd.DataFrame]:
    """Run KMeans over K list; compute stability via mean pairwise ARI across seeds."""
    rows = []
    outputs_by_k = {}
    for k in k_list:
        labels_val_list = []
        base_out = None
        for s in stability_seeds:
            out = fit_kmeans(
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                n_clusters=int(k),
                random_state=int(s),
                max_iter=max_iter,
                fit_sample_size=fit_sample_size,
                silhouette_sample_size=silhouette_sample_size,
            )
            if base_out is None:
                base_out = out
            if out.labels_val is not None:
                labels_val_list.append(out.labels_val)
        # attach stability to metrics
        base_out.metrics_val["stability_mean_ari"] = clustering_stability(labels_val_list)
        row = {
            "method": "kmeans",
            "n_clusters": int(k),
            **base_out.metrics_val,
        }
        rows.append(row)
        outputs_by_k[int(k)] = base_out

    grid_df = pd.DataFrame(rows)
    best_row = pick_best_kmeans(grid_df)
    best_k = int(best_row["n_clusters"])
    grid_df["selected"] = grid_df["n_clusters"].astype(int) == best_k
    outputs_by_k[best_k].metrics_val["n_clusters"] = best_k
    return outputs_by_k[best_k], grid_df


def grid_search_em(
    X_train: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    m_list: list[int],
    stability_seeds: list[int],
    fit_sample_size: int = 15000,
    silhouette_sample_size: int = 8000,
    max_iter: int = 200,
) -> tuple[EMOutputs, pd.DataFrame]:
    """Run EM/GMM over component list; compute stability via mean pairwise ARI across seeds."""
    rows = []
    outputs_by_m = {}
    for m in m_list:
        labels_val_list = []
        base_out = None
        for s in stability_seeds:
            out = fit_em_gmm(
                X_train=X_train,
                X_val=X_val,
                X_test=X_test,
                n_components=int(m),
                random_state=int(s),
                max_iter=max_iter,
                fit_sample_size=fit_sample_size,
                silhouette_sample_size=silhouette_sample_size,
            )
            if base_out is None:
                base_out = out
            if out.labels_val is not None:
                labels_val_list.append(out.labels_val)
        base_out.metrics_val["stability_mean_ari"] = clustering_stability(labels_val_list)
        row = {
            "method": "em",
            "n_components": int(m),
            **base_out.metrics_val,
        }
        rows.append(row)
        outputs_by_m[int(m)] = base_out

    grid_df = pd.DataFrame(rows)
    best_row = pick_best_em(grid_df)
    best_m = int(best_row["n_components"])
    grid_df["selected"] = grid_df["n_components"].astype(int) == best_m
    outputs_by_m[best_m].metrics_val["n_components"] = best_m
    return outputs_by_m[best_m], grid_df


def run_nn_on_features(
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val: pd.DataFrame, y_val: pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
    outdir: str,
    tag: str,
    activation: str = "relu",
) -> dict:
    """Run your A1 NN learner (Pipeline) on a given feature set; save ROC/CM figures."""
    ensure_dir(outdir)

    preprocessor = NN.build_preprocessor(X_train)
    model = NN.build_nn_model(preprocessor, activation=activation)
    model.fit(X_train, y_train)

    metrics = {"tag": tag, "activation": activation}

    for split_name, X_s, y_s in [
        ("train", X_train, y_train),
        ("validation", X_val, y_val),
        ("test", X_test, y_test),
    ]:
        acc, auc, cm, y_proba = NN.evaluate_split(split_name, X_s, y_s, model)
        metrics[f"acc_{split_name}"] = acc
        metrics[f"auc_{split_name}"] = auc

        NN.save_roc_plot(
            y_true=y_s,
            y_proba=y_proba,
            auc=auc,
            title=f"ROC | {tag} | {split_name.upper()} | act={activation} | AUC={auc:.3f}",
            filename=os.path.join(outdir, f"ROC_{tag}_{activation}_{split_name}.png"),
        )
        NN.plot_confusion_matrix(
            cm,
            title=f"CM | {tag} | {split_name.upper()} | act={activation}",
            filename=os.path.join(outdir, f"CM_{tag}_{activation}_{split_name}.png"),
        )

    return metrics


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    # ------------------ Input files (already pre-split) ------------------
    train_path = os.path.join(base_dir, "clean_train_70.csv")
    val_path   = os.path.join(base_dir, "clean_val_15.csv")
    test_path  = os.path.join(base_dir, "clean_test_15.csv")

    out_root = os.path.join(base_dir, "outputs")
    ensure_dir(out_root)

    # ------------------ Load data ------------------
    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)

    X_train_raw, y_train = train_df.drop(columns=[TARGET]), train_df[TARGET]
    X_val_raw,   y_val   = val_df.drop(columns=[TARGET]),   val_df[TARGET]
    X_test_raw,  y_test  = test_df.drop(columns=[TARGET]),  test_df[TARGET]

    # ------------------ Preprocess ON TRAIN ONLY (for clustering/DR) ------------------
    # Reuse your A1 preprocessor logic to handle numeric + categorical consistently.
    preprocessor = NN.build_preprocessor(X_train_raw)
    X_train_proc = preprocessor.fit_transform(X_train_raw)
    X_val_proc   = preprocessor.transform(X_val_raw)
    X_test_proc  = preprocessor.transform(X_test_raw)

    X_train_mat = to_dense(X_train_proc)
    X_val_mat   = to_dense(X_val_proc)
    X_test_mat  = to_dense(X_test_proc)

    # ------------------ Core hyperparameters ------------------
    # NOTE: we keep these small for speed/reproducibility.
    K_LIST = [2, 3, 4, 5, 6]    # grid for KMeans K (small for speed)
    M_LIST = [2, 3, 4, 5, 6]    # grid for EM/GMM components
    DR_DIM = 2            # 2D is required for visual demonstrations in Step 2 & 3
    STABILITY_SEEDS = [42, 43, 44]  # repeated runs to estimate clustering stability (mean ARI)

    all_rows = []               # clustering metrics (Step 1 & 3)
    rep_rows = []               # representation metrics (Step 2)

    # ==========================================================
    # Step 1: Clustering on ORIGINAL dataset (2 demonstrations)
    # ==========================================================
    step1_dir = os.path.join(out_root, "step1_clustering")
    ensure_dir(step1_dir)

    km1, km1_grid = grid_search_kmeans(X_train_mat, X_val_mat, X_test_mat, k_list=K_LIST, stability_seeds=STABILITY_SEEDS)
    em1, em1_grid = grid_search_em(X_train_mat, X_val_mat, X_test_mat, m_list=M_LIST, stability_seeds=STABILITY_SEEDS)

    # Grid-search already computed stability across seeds (mean pairwise ARI).
    # Save full grid-search tables for reporting/justification.
    km1_grid.assign(space='original', step=1).to_csv(os.path.join(step1_dir, 'grid_kmeans_original.csv'), index=False)
    em1_grid.assign(space='original', step=1).to_csv(os.path.join(step1_dir, 'grid_em_original.csv'), index=False)

    # For visualization only: show original-space clustering in PCA-2D
    pca_viz = fit_pca(X_train_mat, X_val_mat, X_test_mat, n_components=2, random_state=RANDOM_STATE)
    scatter_2d(pca_viz.Z_train, km1.labels_train, "Step1 KMeans on Original (visualized via PCA2)", os.path.join(step1_dir, "kmeans_original_pca2.png"))
    scatter_2d(pca_viz.Z_train, em1.labels_train, "Step1 EM(GMM) on Original (visualized via PCA2)", os.path.join(step1_dir, "em_original_pca2.png"))

    all_rows.append({"step": 1, "space": "original", "method": "kmeans", **km1.metrics_val})
    all_rows.append({"step": 1, "space": "original", "method": "em", **em1.metrics_val})

    # ==========================================================
    # Step 2: DR on ORIGINAL dataset (3 demonstrations)
    # ==========================================================
    step2_dir = os.path.join(out_root, "step2_dr")
    ensure_dir(step2_dir)

    rp  = fit_rp(X_train_mat, X_val_mat, X_test_mat, n_components=DR_DIM, random_state=RANDOM_STATE)
    pca = fit_pca(X_train_mat, X_val_mat, X_test_mat, n_components=DR_DIM, random_state=RANDOM_STATE)
    ica = fit_ica(X_train_mat, X_val_mat, X_test_mat, n_components=DR_DIM, random_state=RANDOM_STATE)

    # Representation metrics on validation (lightweight, supports the "representation learning" narrative)
    rep_rows.append({
        "method": "PCA",
        "n_components": DR_DIM,
        "pca_cum_explained_var": float(np.sum(pca.explained_variance_ratio)),
        "pca_recon_mse_val": pca_reconstruction_mse(pca.model, X_val_mat),
    })
    rep_rows.append({
        "method": "ICA",
        "n_components": DR_DIM,
        "ica_mean_abs_excess_kurtosis_val": excess_kurtosis(ica.Z_val),
    })
    rep_rows.append({
        "method": "RP",
        "n_components": DR_DIM,
        "rp_pairwise_dist_corr_val": rp_distance_correlation(rp.Z_val, X_val_mat, sample=1500, random_state=RANDOM_STATE),
    })

    # Demonstrations (Step 2 should NOT involve clustering):
    # Show the DR projections ONLY (no cluster labels used here).
    def scatter_plain(Z, title, outpath):
        plt.figure()
        plt.scatter(Z[:, 0], Z[:, 1], s=6)
        plt.title(title)
        plt.tight_layout()
        plt.savefig(outpath, dpi=300)
        plt.close()

    scatter_plain(rp.Z_train,  "Step2 RP (train projection)",  os.path.join(step2_dir, "rp_train.png"))
    scatter_plain(pca.Z_train, "Step2 PCA (train projection)", os.path.join(step2_dir, "pca_train.png"))
    scatter_plain(ica.Z_train, "Step2 ICA (train projection)", os.path.join(step2_dir, "ica_train.png"))

    save_pca_variance(pca.explained_variance_ratio, os.path.join(step2_dir, "pca_explained_variance.png"))

    # ==========================================================
    # Step 3: Re-apply clustering on EACH DR dataset (6 combos)
    # ==========================================================
    step3_dir = os.path.join(out_root, "step3_cluster_on_dr")
    ensure_dir(step3_dir)

    dr_list = [
        ("RP",  rp.Z_train,  rp.Z_val,  rp.Z_test),
        ("PCA", pca.Z_train, pca.Z_val, pca.Z_test),
        ("ICA", ica.Z_train, ica.Z_val, ica.Z_test),
    ]

    for dr_name, Ztr, Zva, Zte in dr_list:
        km, km_grid = grid_search_kmeans(Ztr, Zva, Zte, k_list=K_LIST, stability_seeds=STABILITY_SEEDS)
        em, em_grid = grid_search_em(Ztr, Zva, Zte, m_list=M_LIST, stability_seeds=STABILITY_SEEDS)

        # Save full grid-search tables for reporting/justification (per DR space)
        km_grid.assign(space=dr_name, step=3).to_csv(os.path.join(step3_dir, f'grid_kmeans_on_{dr_name}.csv'), index=False)
        em_grid.assign(space=dr_name, step=3).to_csv(os.path.join(step3_dir, f'grid_em_on_{dr_name}.csv'), index=False)


        scatter_2d(Ztr, km.labels_train, f"Step3 KMeans on {dr_name} (train)", os.path.join(step3_dir, f"kmeans_on_{dr_name}.png"))
        scatter_2d(Ztr, em.labels_train, f"Step3 EM on {dr_name} (train)", os.path.join(step3_dir, f"em_on_{dr_name}.png"))

        all_rows.append({"step": 3, "space": dr_name, "method": "kmeans", **km.metrics_val})
        all_rows.append({"step": 3, "space": dr_name, "method": "em", **em.metrics_val})

    # Save unsupervised metrics
    df_unsup = pd.DataFrame(all_rows)
    df_unsup.to_csv(os.path.join(out_root, "all_unsupervised_metrics.csv"), index=False)

    # Save representation metrics
    df_rep = pd.DataFrame(rep_rows)
    df_rep.to_csv(os.path.join(out_root, "representation_metrics.csv"), index=False)

    # Pick "best combination" on validation using silhouette (default)
    step3_sil = df_unsup[(df_unsup["step"] == 3) & (df_unsup.get("silhouette").notna())].copy()
    best_step3 = step3_sil.sort_values("silhouette", ascending=False).head(1) if len(step3_sil) else pd.DataFrame()

    # ==========================================================
    # Step 4: Re-run NN learner (A1) on each DR dataset (3 runs)
    # ==========================================================
    step4_dir = os.path.join(out_root, "step4_nn_on_dr")
    ensure_dir(step4_dir)

    nn_rows = []

    # Baseline NN on ORIGINAL features (for clean comparison in H4)
    baseline_metrics = run_nn_on_features(
        X_train=X_train_raw, y_train=y_train,
        X_val=X_val_raw, y_val=y_val,
        X_test=X_test_raw, y_test=y_test,
        outdir=os.path.join(step4_dir, "ORIGINAL"),
        tag="NN_on_ORIGINAL",
        activation="relu",
    )
    baseline_metrics.update({"step": 4, "space": "ORIGINAL", "method": "nn"})
    nn_rows.append(baseline_metrics)
    for dr_name, Ztr, Zva, Zte in dr_list:
        cols = [f"{dr_name.lower()}_{i+1}" for i in range(Ztr.shape[1])]
        Xtr_df = pd.DataFrame(Ztr, columns=cols)
        Xva_df = pd.DataFrame(Zva, columns=cols)
        Xte_df = pd.DataFrame(Zte, columns=cols)

        metrics = run_nn_on_features(
            X_train=Xtr_df, y_train=y_train,
            X_val=Xva_df, y_val=y_val,
            X_test=Xte_df, y_test=y_test,
            outdir=os.path.join(step4_dir, dr_name),
            tag=f"NN_on_{dr_name}",
            activation="relu",
        )
        metrics.update({"step": 4, "space": dr_name, "method": "nn"})
        nn_rows.append(metrics)

    df_step4 = pd.DataFrame(nn_rows)
    df_step4.to_csv(os.path.join(step4_dir, "nn_on_dr_summary.csv"), index=False)

    # ==========================================================
    # Step 5: Use Step1 clusters as NEW FEATURES; rerun NN (2 runs)
    # ==========================================================
    step5_dir = os.path.join(out_root, "step5_nn_with_cluster_features")
    ensure_dir(step5_dir)

    # 5A) KMeans cluster feature (as categorical -> one-hot in NN preprocessor)
    X_train_km = X_train_raw.copy()
    X_val_km   = X_val_raw.copy()
    X_test_km  = X_test_raw.copy()

    X_train_km["kmeans_cluster"] = km1.labels_train.astype(str)
    X_val_km["kmeans_cluster"]   = km1.labels_val.astype(str)
    X_test_km["kmeans_cluster"]  = km1.labels_test.astype(str)

    km_feat_metrics = run_nn_on_features(
        X_train=X_train_km, y_train=y_train,
        X_val=X_val_km, y_val=y_val,
        X_test=X_test_km, y_test=y_test,
        outdir=os.path.join(step5_dir, "kmeans_feature"),
        tag="NN_plus_KMeansCluster",
        activation="relu",
    )

    # 5B) EM/GMM cluster features (use soft probabilities as numeric features)
    X_train_em = X_train_raw.copy()
    X_val_em   = X_val_raw.copy()
    X_test_em  = X_test_raw.copy()

    for j in range(em1.proba_train.shape[1]):
        X_train_em[f"em_proba_{j}"] = em1.proba_train[:, j]
        X_val_em[f"em_proba_{j}"]   = em1.proba_val[:, j]
        X_test_em[f"em_proba_{j}"]  = em1.proba_test[:, j]

    em_feat_metrics = run_nn_on_features(
        X_train=X_train_em, y_train=y_train,
        X_val=X_val_em, y_val=y_val,
        X_test=X_test_em, y_test=y_test,
        outdir=os.path.join(step5_dir, "em_feature"),
        tag="NN_plus_EMProba",
        activation="relu",
    )

    df_step5 = pd.DataFrame([
        {"step": 5, "space": "original+km_cluster", "method": "nn", **km_feat_metrics},
        {"step": 5, "space": "original+em_proba", "method": "nn", **em_feat_metrics},
    ])
    df_step5.to_csv(os.path.join(step5_dir, "nn_with_cluster_features_summary.csv"), index=False)

    # ==========================================================
    # Final summary text
    # ==========================================================
    with open(os.path.join(out_root, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("=== Assignment 2 Summary (auto-generated) ===\n\n")
        f.write("Step 3 best combination (by validation silhouette):\n")
        if len(best_step3):
            f.write(best_step3.to_string(index=False) + "\n\n")
        else:
            f.write("(silhouette not available)\n\n")
        f.write("Step 4 results saved: outputs/step4_nn_on_dr/nn_on_dr_summary.csv\n")
        f.write("Step 2 representation metrics saved: outputs/representation_metrics.csv\n")
        f.write("Step 5 results saved: outputs/step5_nn_with_cluster_features/nn_with_cluster_features_summary.csv\n\n")
        f.write("Step 4 includes baseline NN on ORIGINAL features for comparison.\n\n")
        f.write("Step 5 comparison setup:\n")
        f.write("- KMeans feature: categorical 'kmeans_cluster' -> one-hot via NN.build_preprocessor\n")
        f.write("- EM feature: soft assignments 'em_proba_0..M-1' appended as numeric features\n")

    print("DONE. Check outputs/ for figures + CSV summaries.")


if __name__ == "__main__":
    main()