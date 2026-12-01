# Error heatmaps

Transport cost contribution = Gamma_ij ||R x_i-y_j||²/3 (native weighted objective). True matching error contribution = H_ij ||y_i-y_j||²/(3*250), H row-normalized Gamma; synchronous truth used only post-hoc. Each heatmap uses common ordering and 5x5 block sums. Signed difference Soft-Hard. Red positive in difference means more error contribution, not necessarily worse per pair independently. Quantized data, fixed archived R, reconstructed P/Q from v3; exploratory only. No changes to Sankey or v2 heatmaps.
