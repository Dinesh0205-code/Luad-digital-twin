import os
import sys

# Add src to path so we can import modules if running from root
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.preprocess_clinical import preprocess_clinical
from src.preprocess_expression import preprocess_expression
from src.build_patient_vector import build_patient_vector

def main():
    print("🚀 Starting Digital Twin for Lung Cancer Treatment Pipeline")
    print("-" * 60)
    
    # Define paths
    clinical_input = "data/clinical/clinical.tsv"
    biospecimen_input = "data/biospecimen/sample.tsv"
    expression_input = "data/gene_expression/TCGA-LUAD.star_fpkm-uq.tsv"
    
    clinical_output = "outputs/cleaned_clinical.csv"
    expression_pca_output = "outputs/expression_pca.csv"
    final_output = "outputs/patient_vectors.csv"
    
    # Ensure folders exist
    os.makedirs("outputs", exist_ok=True)
    
    try:
        # Step 1: Preprocess Clinical Data
        print("\n[Step 1/3] Preprocessing Clinical Data...")
        preprocess_clinical(clinical_input, biospecimen_input, clinical_output)
        
        # Step 2: Preprocess Gene Expression Data
        print("\n[Step 2/3] Preprocessing Gene Expression Data (PCA)...")
        preprocess_expression(expression_input, expression_pca_output)
        
        # Step 3: Build Patient Vectors
        print("\n[Step 3/3] Building Unified Patient Vectors...")
        build_patient_vector(clinical_output, expression_pca_output, final_output)
        
        print("\n" + "-" * 60)
        print("✅ Pipeline completed successfully!")
        print(f"📍 Final dataset available at: {final_output}")
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: Missing data file. {e}")
    except Exception as e:
        import traceback
        print(f"\n❌ An unexpected error occurred:\n{traceback.format_exc()}")

if __name__ == "__main__":
    main()
