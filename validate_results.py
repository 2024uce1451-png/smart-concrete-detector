"""
Phase 10 Experimental Validation Script
Compares AI-estimated crack widths against manual crack gauge / vernier caliper readings.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def evaluate_measurements(csv_path: str = "validation_data.csv"):
    """
    Expected CSV columns: sample_id, manual_width_mm, ai_width_mm
    """
    df = pd.read_csv(csv_path)
    y_true = df["manual_width_mm"].values
    y_pred = df["ai_width_mm"].values
    err = y_pred - y_true

    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    bias = float(np.mean(err))
    sd = float(np.std(err, ddof=1))

    print(f"Samples: {len(df)}")
    print(f"MAE:  {mae:.4f} mm")
    print(f"RMSE: {rmse:.4f} mm")
    print(f"Mean Bias: {bias:.4f} mm | LoA: [{bias - 1.96*sd:.4f}, {bias + 1.96*sd:.4f}] mm")

    # Bland-Altman Plot
    mean_vals = (y_true + y_pred) / 2.0
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(mean_vals, err, color="#1f4e79", alpha=0.8)
    ax.axhline(bias, color="red", linestyle="--", label=f"Bias = {bias:.3f} mm")
    ax.axhline(bias + 1.96 * sd, color="gray", linestyle=":", label="+1.96 SD")
    ax.axhline(bias - 1.96 * sd, color="gray", linestyle=":", label="-1.96 SD")
    ax.set_xlabel("Mean of Manual & AI Width (mm)")
    ax.set_ylabel("Difference (AI - Manual) (mm)")
    ax.set_title("Bland-Altman Agreement Plot")
    ax.legend()
    ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig("bland_altman_validation.png", dpi=200)
    print("Saved bland_altman_validation.png")

if __name__ == "__main__":
    # Create a sample template CSV if not present
    import os
    if not os.path.exists("validation_data.csv"):
        pd.DataFrame({
            "sample_id": ["S1", "S2", "S3"],
            "manual_width_mm": [0.20, 0.35, 0.50],
            "ai_width_mm": [0.22, 0.33, 0.53],
        }).to_csv("validation_data.csv", index=False)
        print("Created template validation_data.csv — replace with your actual lab readings.")
    evaluate_measurements("validation_data.csv")
