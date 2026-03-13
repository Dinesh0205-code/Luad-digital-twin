import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

def preprocess_expression(input_path, output_pca_path):
    print(f"Loading gene expression data from {input_path}...")
    # Gene expression files are often large, reading in chunks or using low_memory=False
    expr_df = pd.read_csv(input_path, sep="\t", low_memory=False)
    
    # 1. Remove genes where all samples have 0
    print("Filtering zeros...")
    filtered_expr_df = expr_df.loc[~(expr_df.iloc[:, 1:] == 0).all(axis=1)].reset_index(drop=True)
    
    # 2. Remove version suffix from Ensembl IDs (e.g., ENSG00000000003.15 -> ENSG00000000003)
    filtered_expr_df['Ensembl_ID'] = filtered_expr_df['Ensembl_ID'].str.replace(r'\.\d+', '', regex=True)
    
    # 3. Apply log2(x + 1) normalization
    print("Applying log2 normalization...")
    log_expr = np.log2(filtered_expr_df.iloc[:, 1:] + 1)
    
    # 4. Transpose for scaling (samples as rows)
    log_expr_T = log_expr.T
    log_expr_T.index.name = 'Sample_ID'
    
    # 5. Z-score scaling
    print("Scaling data...")
    scaler = StandardScaler()
    scaled_expr = scaler.fit_transform(log_expr_T)
    
    # 6. PCA reduction
    print("Performing PCA (n_components=50)...")
    pca = PCA(n_components=50, random_state=42)
    pca_results = pca.fit_transform(scaled_expr)
    
    pca_df = pd.DataFrame(
        pca_results,
        index=log_expr_T.index,
        columns=[f"PC{i+1}" for i in range(50)]
    )
    
    # Save results
    os.makedirs(os.path.dirname(output_pca_path), exist_ok=True)
    pca_df.to_csv(output_pca_path)
    print(f"PCA embeddings saved to {output_pca_path}")
    print(f"Total explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    return pca_df

if __name__ == "__main__":
    preprocess_expression(
        "data/gene_expression/TCGA-LUAD.star_fpkm-uq.tsv",
        "outputs/expression_pca.csv"
    )
