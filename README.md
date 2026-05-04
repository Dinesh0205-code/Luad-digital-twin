# Digital Twin for Lung Cancer Treatment using TCGA-LUAD Data

This project implements a production-ready ML pipeline to preprocess TCGA-LUAD clinical and RNA-seq data, building unified patient feature vectors for digital twin modeling.

## Project Structure

```
LUAD_project/
├── data/                    # Raw datasets (Not tracked in Git)
│   ├── clinical/            # Clinical TSV files
│   ├── biospecimen/         # Sample/Biospecimen TSV files
│   └── gene_expression/     # RNA-seq Expression files
├── notebooks/               # Step-by-step experimentation
│   ├── 01_clinical_preprocessing.ipynb
│   ├── 02_gene_expression_preprocessing.ipynb
│   └── 03_feature_engineering.ipynb
├── src/                     # Core Python modules
│   ├── preprocess_clinical.py
│   ├── preprocess_expression.py
│   └── build_patient_vector.py
├── models/                  # Saved ML models
├── outputs/                 # Processed results & final vectors
└── README.md                # Project documentation
```

## Pipeline Steps

### 1. Clinical Data Preprocessing
- **Source**: `clinical.tsv` and `sample.tsv`
- **Cleaning**: Converts TCGA missing value placeholders (`'--`) to `NaN`.
- **Merging**: Combines clinical data with specimen details.
- **Encoding**: Categorical variables are one-hot encoded.
- **Normalization**: Numerical features are standardized using Z-score scaling.

### 2. Gene Expression Preprocessing
- **Source**: `TCGA-LUAD.star_fpkm-uq.tsv`
- **Filtering**: Genes with zero expression across all samples are removed.
- **Normalization**: `log2(x + 1)` transformation.
- **Dimensionality Reduction**: PCA is applied to reduce ~60k genes to 50 principal components, capturing maximum variance.

### 3. Patient Vector Construction
- **Merging**: Merges clinical features and PCA components using Patient IDs.
- **Deduplication**: Ensures one vector per patient (prioritizing primary tumor samples).
- **Output**: Generates `outputs/patient_vectors.csv` for downstream ML tasks like survival prediction and treatment outcome simulation.

## How to Run

1. Ensure the raw data files are in the `data/` folder.
2. Run the preprocessing scripts:
   ```bash
   python src/preprocess_clinical.py
   python src/preprocess_expression.py
   python src/build_patient_vector.py
   ```
3. Alternatively, explore the `notebooks/` directory for interactive execution.

## Requirements
- pandas
- numpy
- scikit-learn
- matplotlib
  ## Features
- Digital twin modeling using clinical + RNA-Seq data
 -Survival prediction (XGBoost, Logistic, Random Forest)
 -PCA-based genomic feature reduction (20k → 50 features)
 -Model evaluation (ROC, confusion matrix, cross-validation)
 -Interactive Streamlit dashboard for patient simulation
## Target Audience
 -Clinicians & hospitals (decision support)
 -Researchers & academia (bioinformatics analysis)
 -Pharma & biotech (patient stratification, trials)
 -AI/ML developers (healthcare ML applications)
 ## Monetization Model
 -SaaS subscription (tier-based access)
 -API-based pricing (pay per prediction)
 -Enterprise licensing (hospital deployment)
 -Research & pharma partnerships
