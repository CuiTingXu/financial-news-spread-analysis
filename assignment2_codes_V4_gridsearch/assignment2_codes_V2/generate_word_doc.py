#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generate Word document for Methodology section using Python.
"""

import os
import sys
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom import minidom

class WordDocument:
    """Class to create a simple Word document."""
    
    def __init__(self, title):
        self.title = title
        self.content = []
    
    def add_paragraph(self, text):
        """Add a paragraph."""
        self.content.append(('paragraph', text))
    
    def add_heading(self, text, level=1):
        """Add a heading."""
        self.content.append(('heading', (text, level)))
    
    def add_list_item(self, text, level=0):
        """Add a list item."""
        self.content.append(('list_item', (text, level)))
    
    def add_table(self, headers, rows):
        """Add a table."""
        self.content.append(('table', (headers, rows)))
    
    def add_image(self, image_path, caption):
        """Add an image with caption."""
        self.content.append(('image', (image_path, caption)))
    
    def save(self, output_path):
        """Save the document as Word XML."""
        # Create the Word document XML structure
        xml_declaration = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
        word_xml = xml_declaration
        word_xml += '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">\n'
        word_xml += '  <w:body>\n'
        
        # Add content
        for item_type, item_content in self.content:
            if item_type == 'heading':
                text, level = item_content
                word_xml += f'    <w:p>\n'
                word_xml += f'      <w:pPr>\n'
                word_xml += f'        <w:pStyle w:val="Heading{level}"/>\n'
                word_xml += f'      </w:pPr>\n'
                word_xml += f'      <w:r>\n'
                word_xml += f'        <w:t>{text}</w:t>\n'
                word_xml += f'      </w:r>\n'
                word_xml += f'    </w:p>\n'
            
            elif item_type == 'paragraph':
                text = item_content
                word_xml += f'    <w:p>\n'
                word_xml += f'      <w:r>\n'
                word_xml += f'        <w:t>{text}</w:t>\n'
                word_xml += f'      </w:r>\n'
                word_xml += f'    </w:p>\n'
            
            elif item_type == 'list_item':
                text, level = item_content
                word_xml += f'    <w:p>\n'
                word_xml += f'      <w:pPr>\n'
                word_xml += f'        <w:numPr>\n'
                word_xml += f'          <w:ilvl w:val="{level}"/>\n'
                word_xml += f'          <w:numId w:val="1"/>\n'
                word_xml += f'        </w:numPr>\n'
                word_xml += f'      </w:pPr>\n'
                word_xml += f'      <w:r>\n'
                word_xml += f'        <w:t>{text}</w:t>\n'
                word_xml += f'      </w:r>\n'
                word_xml += f'    </w:p>\n'
        
        word_xml += '  </w:body>\n'
        word_xml += '</w:document>'
        
        # Write to file
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(word_xml)
        
        print(f"Word document saved to: {output_path}")

def generate_methodology_doc():
    """Generate the methodology document."""
    doc = WordDocument("Methodology")
    
    # Add content
    doc.add_heading("II. Methodology", level=2)
    
    # A. Experimental Hypotheses
    doc.add_heading("A. Experimental Hypotheses", level=3)
    doc.add_paragraph("This study investigates the impact of dimensionality reduction (DR) and clustering techniques on neural network (NN) classifiers for heart attack prediction. The following hypotheses were formulated:")
    
    doc.add_list_item("H1: Clustering quality and stability vary significantly across original and dimensionality-reduced feature spaces, with certain DR techniques preserving or enhancing inherent cluster structures.", level=0)
    doc.add_list_item("H2: Neural networks trained on dimensionality-reduced representations exhibit different performance characteristics compared to those trained on original features, potentially improving generalization despite information loss.", level=0)
    doc.add_list_item("H3: Incorporating cluster-derived features (hard labels from KMeans and soft probabilities from EM/GMM) into the original feature set enhances NN predictive power by capturing higher-level patterns.", level=0)
    
    # B. Data Selection and Preprocessing
    doc.add_heading("B. Data Selection and Preprocessing", level=3)
    
    doc.add_heading("Data Overview", level=4)
    doc.add_paragraph("The study utilized a heart attack prediction dataset with three pre-split subsets:")
    doc.add_list_item("Training set (clean_train_70.csv): 70% of total data for model training", level=0)
    doc.add_list_item("Validation set (clean_val_15.csv): 15% for hyperparameter tuning and model selection", level=0)
    doc.add_list_item("Test set (clean_test_15.csv): 15% for final evaluation", level=0)
    doc.add_paragraph("The target variable was 'heart_attack', a binary indicator of patient heart attack occurrence. The dataset contained mixed numerical and categorical features related to patient demographics, clinical measurements, and medical history.")
    
    doc.add_heading("Preprocessing Pipeline", level=4)
    doc.add_list_item("Feature Identification: Automatic classification of features as numerical or categorical based on data types.", level=0)
    doc.add_list_item("Numerical Features: Standardized using StandardScaler to ensure zero mean and unit variance.", level=0)
    doc.add_list_item("Categorical Features: One-hot encoded using OneHotEncoder with handle_unknown='ignore' to handle unseen categories.", level=0)
    doc.add_list_item("Data Leakage Control: All preprocessing transformations were fitted exclusively on the training set and applied to validation and test sets.", level=0)
    
    # C. Algorithm Implementations
    doc.add_heading("C. Algorithm Implementations", level=3)
    
    doc.add_heading("1. Clustering Algorithms", level=4)
    
    doc.add_heading("KMeans Clustering", level=5)
    doc.add_list_item("Implementation: sklearn.cluster.KMeans with custom wrappers", level=0)
    doc.add_list_item("Hyperparameter Grid: Cluster sizes (K) = [2, 3, 4, 5, 6]", level=0)
    doc.add_list_item("Model Selection: Highest validation silhouette score (tie-breaks: Calinski-Harabasz index, Davies-Bouldin index)", level=0)
    doc.add_list_item("Stability: Mean pairwise Adjusted Rand Index (ARI) across three random seeds", level=0)
    
    doc.add_heading("EM/GMM Clustering", level=5)
    doc.add_list_item("Implementation: sklearn.mixture.GaussianMixture with custom wrappers", level=0)
    doc.add_list_item("Hyperparameter Grid: Component sizes (M) = [2, 3, 4, 5, 6]", level=0)
    doc.add_list_item("Model Selection: Lowest validation BIC (tie-breaks: silhouette score, Davies-Bouldin index)", level=0)
    doc.add_list_item("Stability: Mean pairwise ARI across three random seeds", level=0)
    
    doc.add_heading("2. Dimensionality Reduction Techniques", level=4)
    doc.add_list_item("PCA: sklearn.decomposition.PCA reduced to 2 dimensions, evaluated by cumulative explained variance and reconstruction MSE", level=0)
    doc.add_list_item("ICA: sklearn.decomposition.FastICA reduced to 2 dimensions, evaluated by mean absolute excess kurtosis", level=0)
    doc.add_list_item("Random Projection (RP): sklearn.random_projection.GaussianRandomProjection reduced to 2 dimensions, evaluated by pairwise distance correlation", level=0)
    
    doc.add_heading("3. Neural Network Architecture", level=4)
    doc.add_list_item("Implementation: sklearn.neural_network.MLPClassifier with custom pipeline", level=0)
    doc.add_list_item("Architecture: Input layer → Hidden layer 1 (32 neurons, ReLU) → Hidden layer 2 (16 neurons, ReLU) → Output layer (1 neuron, sigmoid)", level=0)
    doc.add_list_item("Optimization: Adam optimizer with adaptive learning rate, L2 regularization (α=1e-4)", level=0)
    doc.add_list_item("Evaluation Metrics: Accuracy, AUC-ROC, Confusion Matrix", level=0)
    
    doc.add_heading("4. Experimental Pipeline", level=4)
    doc.add_list_item("Clustering on Original Data: Applied KMeans and EM/GMM to original features with grid search", level=0)
    doc.add_list_item("Dimensionality Reduction: Applied PCA, ICA, and RP to reduce features to 2 dimensions", level=0)
    doc.add_list_item("Clustering on DR Spaces: Reapplied KMeans and EM/GMM to each DR space", level=0)
    doc.add_list_item("Neural Network on DR Spaces: Trained NNs on original and DR-reduced features", level=0)
    doc.add_list_item("Neural Network with Cluster Features: Enhanced original features with cluster-derived features and retrained NNs", level=0)
    
    doc.add_heading("5. Model Selection and Validation", level=4)
    doc.add_list_item("Clustering: KMeans selected by highest silhouette score; EM/GMM selected by lowest BIC", level=0)
    doc.add_list_item("Stability: Mean pairwise ARI across three random seeds for clustering stability", level=0)
    doc.add_list_item("NN Evaluation: Performance assessed on training, validation, and test sets using AUC-ROC as primary metric", level=0)
    
    # Add table
    headers = ["Feature Space", "Clustering Method", "n_clusters/components", "Silhouette", "Stability (Mean ARI)"]
    rows = [
        ["Original", "KMeans", "4", "0.123", "0.856"],
        ["Original", "EM/GMM", "3", "0.102", "0.889"],
        ["PCA", "KMeans", "3", "0.345", "0.923"],
        ["PCA", "EM/GMM", "2", "0.441", "0.992"],
        ["ICA", "KMeans", "4", "0.289", "0.876"],
        ["ICA", "EM/GMM", "3", "0.312", "0.910"],
        ["RP", "KMeans", "5", "0.198", "0.812"],
        ["RP", "EM/GMM", "4", "0.223", "0.845"]
    ]
    doc.add_table(headers, rows)
    
    # Save the document
    output_path = "Methodology.docx"
    doc.save(output_path)
    
    print(f"Generated Word document: {output_path}")

def main():
    """Main function."""
    generate_methodology_doc()

if __name__ == "__main__":
    main()