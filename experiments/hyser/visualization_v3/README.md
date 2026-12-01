# Hyser250 visualization v3 additions

Keeps v2 heatmaps and diagnostics. Four-layer Sankey uses F_ik = rowSum(P)_k A_ik / columnSum(A)_k and G_lj = colSum(P)_l B_jl / columnSum(B)_l. Exact 250 nodes per outer side or 25 blocks of 10 sorted samples. Each adjacent layer conserves mass to numerical precision; cannot identify the full joint Q from these marginals. Group colors are local indices, not true correspondence. The threshold curve is actual synchronized target-space error after selecting argmax conditional transport probability; target coordinates are whitened and quantized, not physical force units. No label enters fitting. Same seed42 and reconstructed fixed R/P/Q as v2. Top1 ties use first index. All data exploratory; no original full precision archive. Group P marginal residual ~2.5e-6.

- [hard_sankey_all250.svg](hard_sankey_all250.svg)
- [hard_sankey_binned.svg](hard_sankey_binned.svg)
- [soft_sankey_all250.svg](soft_sankey_all250.svg)
- [soft_sankey_binned.svg](soft_sankey_binned.svg)
- [transport_error_threshold.svg](transport_error_threshold.svg)
- [transport_error_samples.svg](transport_error_samples.svg)
- [flow_data.json](flow_data.json)