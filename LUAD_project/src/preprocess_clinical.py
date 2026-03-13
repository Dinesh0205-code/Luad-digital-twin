import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os

def preprocess_clinical(input_path, biospecimen_path, output_path):
    print(f"Loading clinical data from {input_path}...")
    clinical_df = pd.read_csv(input_path, sep='\t', low_memory=False)

    print(f"Loading biospecimen data from {biospecimen_path}...")
    biospecimen_df = pd.read_csv(biospecimen_path, sep='\t', low_memory=False)

    # 1. Replace placeholder '--' with NaN
    clinical_df.replace("'--", np.nan, inplace=True)
    biospecimen_df.replace("'--", np.nan, inplace=True)

    # 2. Merge clinical + biospecimen
    merged_df = pd.merge(
        clinical_df,
        biospecimen_df[['cases.submitter_id', 'samples.sample_type',
                         'samples.tissue_type', 'samples.tumor_descriptor']],
        on='cases.submitter_id',
        how='inner'
    )

    # 3. Extract the TARGET label BEFORE selecting feature columns
    #    We keep it as a raw string (Dead / Alive / Unknown) — never encode it.
    vital_col = 'demographic.vital_status'
    if vital_col in merged_df.columns:
        merged_df['survival_status'] = merged_df[vital_col].fillna('Unknown')
    else:
        merged_df['survival_status'] = 'Unknown'
        print("Warning: 'demographic.vital_status' not found in data.")

    # 4. Select feature columns  — vital_status deliberately excluded
    selected_cols = [
        'cases.submitter_id',
        'survival_status',               # <-- kept as raw label (not encoded)
        'demographic.gender',
        'demographic.race',
        'demographic.ethnicity',
        'demographic.age_at_index',
        'diagnoses.primary_diagnosis',
        'diagnoses.age_at_diagnosis',
        'diagnoses.year_of_diagnosis',
        'samples.sample_type',
        'samples.tissue_type',
    ]

    existing_cols = [col for col in selected_cols if col in merged_df.columns]
    df = merged_df[existing_cols].copy()

    print(f"Selected {len(existing_cols)} columns: {existing_cols}")

    # 5. Convert numeric columns
    numeric_cols = [
        'demographic.age_at_index',
        'diagnoses.age_at_diagnosis',
        'diagnoses.year_of_diagnosis',
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            df[col] = df[col].fillna(df[col].median() if not df[col].isna().all() else 0)

    # 6. Impute categorical features (NOT survival_status — keep raw)
    categorical_feature_cols = df.select_dtypes(include=['object']).columns.tolist()
    # Exclude ID and target label from imputation+encoding
    exclude_from_encoding = ['cases.submitter_id', 'survival_status']
    categorical_feature_cols = [c for c in categorical_feature_cols if c not in exclude_from_encoding]

    for col in categorical_feature_cols:
        df[col] = df[col].fillna('Unknown')

    # 7. One-hot encode only feature columns (NOT survival_status)
    df = pd.get_dummies(df, columns=categorical_feature_cols, drop_first=True)

    # 8. Normalize numeric features
    scaler = StandardScaler()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        df[num_cols] = scaler.fit_transform(df[num_cols])

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Processed clinical data saved to {output_path}")
    print(f"Survival label distribution:\n{df['survival_status'].value_counts().to_string()}")
    return df

if __name__ == "__main__":
    preprocess_clinical(
        "data/clinical/clinical.tsv",
        "data/biospecimen/sample.tsv",
        "outputs/cleaned_clinical.csv"
    )
