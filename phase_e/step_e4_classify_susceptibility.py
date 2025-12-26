import rasterio
import numpy as np

# ---------------- CONFIG ----------------
PROB_RASTER = "susceptibility_probability_utm43.tif"
OUT_RASTER  = "susceptibility_classified_utm43.tif"

N_CLASSES = 5
# ----------------------------------------

print("Reading probability raster...")

with rasterio.open(PROB_RASTER) as src:
    prob = src.read(1)
    meta = src.meta.copy()

# ---- Mask valid pixels ----
mask = np.isfinite(prob)
valid_probs = prob[mask]

# ---- Compute quantile thresholds ----
quantiles = np.quantile(
    valid_probs,
    q=np.linspace(0, 1, N_CLASSES + 1)
)

print("Quantile thresholds:")
for i in range(len(quantiles) - 1):
    print(f"Class {i+1}: {quantiles[i]:.4f} – {quantiles[i+1]:.4f}")

# ---- Classify ----
classified = np.zeros_like(prob, dtype="uint8")

for i in range(N_CLASSES):
    lower = quantiles[i]
    upper = quantiles[i + 1]

    if i == 0:
        classified[(prob >= lower) & (prob <= upper)] = i + 1
    else:
        classified[(prob > lower) & (prob <= upper)] = i + 1

classified[~mask] = 0  # background / NoData

# ---- Write output ----
meta.update({
    "dtype": "uint8",
    "count": 1,
    "nodata": 0
})

with rasterio.open(OUT_RASTER, "w", **meta) as dst:
    dst.write(classified, 1)

print("E4 COMPLETE")
print("Output written:", OUT_RASTER)
