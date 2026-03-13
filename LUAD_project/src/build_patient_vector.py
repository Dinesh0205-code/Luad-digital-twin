import pandas as pd
import os

def build_patient_vector(clinical_path, expression_pca_path, output_path):
    print("Building final patient vectors...")

    clinical = pd.read_csv(clinical_path)
    expression = pd.read_csv(expression_pca_path)

    # expression Sample IDs look like TCGA-XX-XXXX-01A
    # Patient IDs look like TCGA-XX-XXXX  (first 3 hyphen-segments)
    expression['Patient_ID'] = expression['Sample_ID'].apply(lambda x: "-".join(x.split("-")[:3]))

    # Keep one row per patient (prefer primary tumour = 01A suffix if multiple)
    expression_sorted = expression.copy()
    expression_sorted['is_primary'] = expression['Sample_ID'].str.contains('-01')
    expression_sorted = expression_sorted.sort_values('is_primary', ascending=False)
    expression_dedup = expression_sorted.drop_duplicates(subset=['Patient_ID'])

    final_df = pd.merge(
        clinical,
        expression_dedup,
        left_on='cases.submitter_id',
        right_on='Patient_ID',
        how='inner'
    )

    # Drop bookkeeping columns
    final_df.drop(columns=['Sample_ID', 'Patient_ID', 'is_primary'], inplace=True, errors='ignore')

    # Fill remaining NAs with 0
    numeric_cols = final_df.select_dtypes(include='number').columns
    final_df[numeric_cols] = final_df[numeric_cols].fillna(0)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print(f"Final patient vectors saved to {output_path}")
    print(f"Total patients: {len(final_df)}")
    print(f"Survival distribution:\n{final_df['survival_status'].value_counts().to_string()}")
    return final_df

if __name__ == "__main__":
    build_patient_vector(
        "outputs/cleaned_clinical.csv",
        "outputs/expression_pca.csv",
        "outputs/patient_vectors.csv"
    )
