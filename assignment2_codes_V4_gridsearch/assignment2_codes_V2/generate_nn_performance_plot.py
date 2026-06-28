import pandas as pd
import matplotlib.pyplot as plt
import os

# Load the neural network results
def generate_nn_performance_plot():
    # Define file paths
    step4_summary = "outputs/step4_nn_on_dr/nn_on_dr_summary.csv"
    step5_summary = "outputs/step5_nn_with_cluster_features/nn_with_cluster_features_summary.csv"
    output_path = "outputs/step4_nn_on_dr/NN_performance_comparison.png"
    
    # Load the data
    step4_df = pd.read_csv(step4_summary)
    step5_df = pd.read_csv(step5_summary)
    
    # Extract relevant columns
    # Step 4: Original, PCA, ICA, RP
    step4_results = step4_df[['tag', 'auc_test']].copy()
    
    # Step 5: KMeans cluster feature, EM proba features
    step5_results = step5_df[['tag', 'auc_test']].copy()
    
    # Combine all results
    all_results = pd.concat([step4_results, step5_results], ignore_index=True)
    
    # Clean up tag names for better plotting
    all_results['model'] = all_results['tag'].apply(lambda x: {
        'NN_on_ORIGINAL': 'Original Features',
        'NN_on_PCA': 'PCA (2D)',
        'NN_on_ICA': 'ICA (2D)',
        'NN_on_RP': 'RP (2D)',
        'NN_plus_KMeansCluster': 'Original + KMeans',
        'NN_plus_EMProba': 'Original + EM Proba'
    }[x])
    
    # Sort the results by AUC
    all_results = all_results.sort_values('auc_test', ascending=True)
    
    # Create the plot
    plt.figure(figsize=(10, 6))
    bars = plt.barh(all_results['model'], all_results['auc_test'], color=['skyblue', 'lightgreen', 'lightcoral', 'violet', 'gold', 'lightpink'])
    
    # Add labels and title
    plt.xlabel('Test AUC')
    plt.ylabel('Model Configuration')
    plt.title('Neural Network Performance Comparison Across Feature Spaces')
    plt.xlim(0.5, 1.0)
    
    # Add value labels on bars
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}', va='center')
    
    # Save the plot
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    print(f"Saved neural network performance plot to {output_path}")

if __name__ == "__main__":
    generate_nn_performance_plot()