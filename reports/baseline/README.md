# Descriptive comparison

Patient medians and one-dimensional Wasserstein distances.

| Metric | Synthetic | Human | Distance |
|---|---:|---:|---:|
| eeg.alpha_fraction | 0.1349 | 0.1378 | 0.04972 |
| eeg.beta_fraction | 0.1239 | 0.1116 | 0.04092 |
| eeg.delta_fraction | 0.5002 | 0.4666 | 0.1056 |
| eeg.gamma_fraction | 0.02977 | 0.02771 | 0.007072 |
| eeg.mean_abs_corr | 0.2805 | 0.3827 | 0.1419 |
| eeg.p99_abs_uv | 61.26 | 26.89 | 36.96 |
| eeg.rms_uv | 18.32 | 6.158 | 13.15 |
| eeg.theta_fraction | 0.207 | 0.1959 | 0.02218 |
| seeg.alpha_fraction | 0.121 | 0.09656 | 0.02656 |
| seeg.beta_fraction | 0.114 | 0.06975 | 0.04926 |
| seeg.delta_fraction | 0.4922 | 0.6474 | 0.121 |
| seeg.gamma_fraction | 0.02003 | 0.008011 | 0.01411 |
| seeg.mean_abs_corr | 0.5391 | 0.3027 | 0.2103 |
| seeg.p99_abs_uv | 71.04 | 163 | 102.7 |
| seeg.rms_uv | 18.96 | 31.33 | 20.07 |
| seeg.theta_fraction | 0.2595 | 0.2186 | 0.04701 |
| cross.peak_abs | 0.2012 | 0.09472 | 0.1081 |
| cross.peak_lag_ms | 0 | -5 | 27 |
| cross.zero_lag_abs | 0.2012 | 0.09431 | 0.1093 |
| excursions.half_height_ms | 35 | 45 | 12.5 |
| excursions.peak_to_pre_db | 19.9 | 11.25 | 9.299 |
| excursions.peak_uv | 377.9 | 208.5 | 122.5 |

Excursions are threshold detections. Human trials have no adjudicated spike labels.

![Signal comparisons](comparison.png)
