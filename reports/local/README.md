# Descriptive comparison

Patient medians and one-dimensional Wasserstein distances.

| Metric | Synthetic | Human | Distance |
|---|---:|---:|---:|
| eeg.alpha_fraction | 0.1179 | 0.1378 | 0.05721 |
| eeg.beta_fraction | 0.1073 | 0.1116 | 0.03286 |
| eeg.delta_fraction | 0.5665 | 0.4666 | 0.1072 |
| eeg.gamma_fraction | 0.02621 | 0.02771 | 0.005628 |
| eeg.mean_abs_corr | 0.3137 | 0.3827 | 0.1252 |
| eeg.p99_abs_uv | 18.02 | 26.89 | 6.763 |
| eeg.rms_uv | 5.111 | 6.158 | 0.7055 |
| eeg.theta_fraction | 0.1801 | 0.1959 | 0.01973 |
| seeg.alpha_fraction | 0.1041 | 0.09656 | 0.02221 |
| seeg.beta_fraction | 0.09968 | 0.06975 | 0.03979 |
| seeg.delta_fraction | 0.5029 | 0.6474 | 0.102 |
| seeg.gamma_fraction | 0.02329 | 0.008011 | 0.01563 |
| seeg.mean_abs_corr | 0.3478 | 0.3027 | 0.04846 |
| seeg.p99_abs_uv | 84.35 | 163 | 96.96 |
| seeg.rms_uv | 25.48 | 31.33 | 14.96 |
| seeg.theta_fraction | 0.2652 | 0.2186 | 0.04909 |
| cross.peak_abs | 0.1016 | 0.09472 | 0.01666 |
| cross.peak_lag_ms | 0 | -5 | 27 |
| cross.zero_lag_abs | 0.1016 | 0.09431 | 0.01785 |
| excursions.half_height_ms | 45 | 45 | 8.5 |
| excursions.peak_to_pre_db | 18.21 | 11.25 | 7.465 |
| excursions.peak_uv | 385.7 | 208.5 | 114.5 |

Excursions are threshold detections. Human trials have no adjudicated spike labels.

![Signal comparisons](comparison.png)
