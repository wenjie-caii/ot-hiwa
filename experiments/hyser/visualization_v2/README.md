# Hyser250 visualization v2

Real quantized coordinates; archived seed42 independent Hard/Soft K-means R; independent JS K-means reference; tau=.5; post-hoc fixed-R alternating P/Q reconstruction, not archived training plans. No synchronized correspondence used for fitting. Both group marginals uniform; Q temperature .1/P; group temperature .2. Conditional H=Gamma/row mass. Heatmaps aggregate 5 source rows and 5 target columns (sum target probability, average source rows), same order and scale, square-root color intensity. Difference is signed. Cost C=||Rx-y||²/3. CDF equal source weights, distinct from native weighted objective. Expected paired error = sum_j H_ij ||y_j-y_i||²/3, using synchronized target only after fitting. Top1 distance separate. Entropy uses common source reference soft memberships; five equal-count bins. Membership figure selects 12 highest entropy windows for mechanism illustration only. No claim of causal effect or generalization; quantization, single trial, different R, reconstructed groups/plans, possible numerical limitations. Original geometry remains in ../visualization_pilot/00_geometry.svg. Original Sankey and barycenter not used.

- [01_conditional_transport.svg](01_conditional_transport.svg)
- [12_cost_cdf.svg](12_cost_cdf.svg)
- [15_boundary_error.svg](15_boundary_error.svg)
- [06_membership_mechanism.svg](06_membership_mechanism.svg)
- [sample_diagnostics.csv](sample_diagnostics.csv)
- [audit.json](audit.json)
- [heatmap_data.json](heatmap_data.json)
