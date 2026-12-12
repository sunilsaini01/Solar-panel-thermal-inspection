# EDA - training split only

Training images: 11,980 (5,982 anomalous, 5,998 normal). Shape 40x24 (H x W), raw grey 0-1.
Validation and test images were not loaded for this analysis.

## Figures

![class_counts.png](class_counts.png)
![examples_grid.png](examples_grid.png)
![mean_images.png](mean_images.png)
![brightness_vs_contrast.png](brightness_vs_contrast.png)
![hotspot_location.png](hotspot_location.png)
![feature_separation.png](feature_separation.png)
![feature_correlation.png](feature_correlation.png)

## Per-image grey-level summary by label (medians over images)

| label          |   median |   std |   min |   max |
|:---------------|---------:|------:|------:|------:|
| Cell           |    0.663 | 0.071 | 0.361 | 0.847 |
| Cell-Multi     |    0.684 | 0.081 | 0.392 | 0.929 |
| Cracking       |    0.686 | 0.106 | 0.337 | 0.996 |
| Diode          |    0.694 | 0.080 | 0.380 | 0.827 |
| Diode-Multi    |    0.741 | 0.092 | 0.384 | 0.867 |
| Hot-Spot       |    0.667 | 0.070 | 0.396 | 0.771 |
| Hot-Spot-Multi |    0.761 | 0.086 | 0.431 | 0.894 |
| No-Anomaly     |    0.639 | 0.061 | 0.357 | 0.718 |
| Offline-Module |    0.729 | 0.086 | 0.357 | 0.835 |
| Shadowing      |    0.627 | 0.056 | 0.392 | 0.741 |
| Soiling        |    0.686 | 0.083 | 0.441 | 0.992 |
| Vegetation     |    0.698 | 0.083 | 0.345 | 0.943 |

## Near-flat crops (pixel std < 0.02)

| label          |   n with std < 0.02 |   share |
|:---------------|--------------------:|--------:|
| Cell           |               0.000 |   0.000 |
| Cell-Multi     |               0.000 |   0.000 |
| Cracking       |               0.000 |   0.000 |
| Diode          |               0.000 |   0.000 |
| Diode-Multi    |               0.000 |   0.000 |
| Hot-Spot       |               1.000 |   0.007 |
| Hot-Spot-Multi |               0.000 |   0.000 |
| No-Anomaly     |             107.000 |   0.018 |
| Offline-Module |               0.000 |   0.000 |
| Shadowing      |              21.000 |   0.033 |
| Soiling        |               0.000 |   0.000 |
| Vegetation     |               1.000 |   0.001 |

## Hottest-pixel location balance (0.5 = symmetric)

| label          |   left_share |   top_share |
|:---------------|-------------:|------------:|
| Cell           |        0.396 |       0.308 |
| Cell-Multi     |        0.462 |       0.385 |
| Cracking       |        0.446 |       0.510 |
| Diode          |        0.497 |       0.620 |
| Diode-Multi    |        0.343 |       0.638 |
| Hot-Spot       |        0.365 |       0.466 |
| Hot-Spot-Multi |        0.453 |       0.493 |
| Offline-Module |        0.396 |       0.556 |
| Shadowing      |        0.432 |       0.577 |
| Soiling        |        0.451 |       0.680 |
| Vegetation     |        0.486 |       0.289 |
| No-Anomaly     |        0.443 |       0.502 |

## Single-feature separation, anomaly vs normal

| feature               |   auc |   separation | direction        | kind     |
|:----------------------|------:|-------------:|:-----------------|:---------|
| contrast_max          | 0.851 |        0.701 | higher = anomaly | relative |
| contrast_p99          | 0.828 |        0.657 | higher = anomaly | relative |
| local_p99             | 0.803 |        0.606 | higher = anomaly | relative |
| max                   | 0.798 |        0.597 | higher = anomaly | absolute |
| blob_whole_height     | 0.791 |        0.583 | higher = anomaly | relative |
| blob_whole_area       | 0.789 |        0.579 | higher = anomaly | relative |
| local_max             | 0.789 |        0.577 | higher = anomaly | relative |
| blob_fixed_area       | 0.784 |        0.569 | higher = anomaly | relative |
| blob_fixed_height     | 0.783 |        0.566 | higher = anomaly | relative |
| blob_fixed_width      | 0.778 |        0.557 | higher = anomaly | relative |
| blob_whole_width      | 0.777 |        0.553 | higher = anomaly | relative |
| hot_zscore_max        | 0.772 |        0.544 | higher = anomaly | relative |
| blob_fixed_elongation | 0.770 |        0.539 | higher = anomaly | relative |
| blob_fixed_fill       | 0.764 |        0.527 | higher = anomaly | relative |
| contrast_p95          | 0.763 |        0.527 | higher = anomaly | relative |
| blob_fixed_count      | 0.762 |        0.524 | higher = anomaly | relative |
| blob_whole_count      | 0.758 |        0.515 | higher = anomaly | relative |
| blob_whole_elongation | 0.757 |        0.515 | higher = anomaly | relative |
| local_count           | 0.756 |        0.511 | higher = anomaly | relative |
| blob_whole_fill       | 0.754 |        0.508 | higher = anomaly | relative |
| skew                  | 0.729 |        0.459 | higher = anomaly | relative |
| grad_max              | 0.724 |        0.449 | higher = anomaly | relative |
| col_band_max          | 0.720 |        0.440 | higher = anomaly | relative |
| edge_hot_max          | 0.716 |        0.433 | higher = anomaly | relative |
| std                   | 0.708 |        0.416 | higher = anomaly | relative |
| grad_mean             | 0.698 |        0.396 | higher = anomaly | relative |
| row_band_max          | 0.690 |        0.380 | higher = anomaly | relative |
| p95                   | 0.687 |        0.374 | higher = anomaly | absolute |
| blob_adapt_height     | 0.671 |        0.341 | higher = anomaly | relative |
| blob_adapt_area       | 0.671 |        0.341 | higher = anomaly | relative |
| blob_adapt_width      | 0.670 |        0.341 | higher = anomaly | relative |
| blob_adapt_count      | 0.669 |        0.339 | higher = anomaly | relative |
| blob_adapt_fill       | 0.669 |        0.339 | higher = anomaly | relative |
| blob_adapt_elongation | 0.669 |        0.339 | higher = anomaly | relative |
| col_range             | 0.632 |        0.263 | higher = anomaly | relative |
| row_range             | 0.625 |        0.250 | higher = anomaly | relative |
| iqr                   | 0.622 |        0.244 | higher = anomaly | relative |
| row_step_max          | 0.622 |        0.244 | higher = anomaly | relative |
| p50                   | 0.608 |        0.216 | higher = anomaly | absolute |
| lr_asymmetry          | 0.605 |        0.211 | higher = anomaly | relative |
| local_min             | 0.397 |        0.205 | lower = anomaly  | relative |
| col_step_max          | 0.585 |        0.170 | higher = anomaly | relative |
| col_band_width        | 0.421 |        0.159 | lower = anomaly  | relative |
| kurtosis              | 0.578 |        0.155 | higher = anomaly | relative |
| contrast_min          | 0.567 |        0.134 | higher = anomaly | relative |
| p05                   | 0.562 |        0.124 | higher = anomaly | absolute |
| tb_asymmetry          | 0.561 |        0.121 | higher = anomaly | relative |
| cold_area             | 0.556 |        0.112 | higher = anomaly | relative |
| bottom_minus_interior | 0.458 |        0.083 | lower = anomaly  | relative |
| side_minus_interior   | 0.470 |        0.061 | lower = anomaly  | relative |
| min                   | 0.514 |        0.028 | higher = anomaly | absolute |
| top_minus_interior    | 0.511 |        0.022 | higher = anomaly | relative |

## Per-label ROC-AUC vs No-Anomaly for the 8 most separating features

|                |   contrast_max |   contrast_p99 |   local_p99 |   max |   blob_whole_height |   blob_whole_area |   local_max |   blob_fixed_area |
|:---------------|---------------:|---------------:|------------:|------:|--------------------:|------------------:|------------:|------------------:|
| Cell           |          0.899 |          0.831 |       0.847 | 0.792 |               0.830 |             0.827 |       0.853 |             0.813 |
| Cell-Multi     |          0.949 |          0.935 |       0.921 | 0.881 |               0.900 |             0.900 |       0.892 |             0.900 |
| Cracking       |          0.984 |          0.984 |       0.961 | 0.954 |               0.966 |             0.968 |       0.927 |             0.968 |
| Diode          |          0.890 |          0.901 |       0.738 | 0.758 |               0.809 |             0.801 |       0.731 |             0.808 |
| Diode-Multi    |          0.810 |          0.797 |       0.874 | 0.831 |               0.620 |             0.615 |       0.856 |             0.623 |
| Hot-Spot       |          0.746 |          0.715 |       0.609 | 0.643 |               0.625 |             0.621 |       0.576 |             0.620 |
| Hot-Spot-Multi |          0.804 |          0.813 |       0.777 | 0.853 |               0.731 |             0.721 |       0.686 |             0.716 |
| Offline-Module |          0.621 |          0.608 |       0.697 | 0.735 |               0.529 |             0.528 |       0.680 |             0.532 |
| Shadowing      |          0.689 |          0.681 |       0.549 | 0.562 |               0.663 |             0.663 |       0.534 |             0.656 |
| Soiling        |          0.958 |          0.945 |       0.888 | 0.939 |               0.926 |             0.924 |       0.853 |             0.918 |
| Vegetation     |          0.839 |          0.800 |       0.860 | 0.866 |               0.795 |             0.796 |       0.856 |             0.778 |

## Highly redundant feature pairs (|Spearman| > 0.95)

|                                                |   abs_spearman |
|:-----------------------------------------------|---------------:|
| ('blob_adapt_area', 'blob_adapt_width')        |          0.998 |
| ('blob_adapt_area', 'blob_adapt_height')       |          0.997 |
| ('blob_adapt_height', 'blob_adapt_width')      |          0.992 |
| ('blob_adapt_height', 'blob_adapt_count')      |          0.992 |
| ('blob_adapt_area', 'blob_adapt_count')        |          0.991 |
| ('blob_adapt_width', 'blob_adapt_count')       |          0.991 |
| ('blob_fixed_area', 'blob_fixed_height')       |          0.991 |
| ('blob_adapt_elongation', 'blob_adapt_count')  |          0.990 |
| ('blob_adapt_width', 'blob_adapt_elongation')  |          0.990 |
| ('blob_adapt_fill', 'blob_adapt_count')        |          0.990 |
| ('blob_whole_area', 'blob_whole_height')       |          0.988 |
| ('blob_adapt_elongation', 'blob_adapt_fill')   |          0.988 |
| ('blob_adapt_area', 'blob_adapt_elongation')   |          0.988 |
| ('blob_fixed_area', 'blob_fixed_width')        |          0.986 |
| ('blob_adapt_height', 'blob_adapt_elongation') |          0.986 |
| ('blob_whole_area', 'blob_whole_width')        |          0.982 |
| ('blob_adapt_width', 'blob_adapt_fill')        |          0.981 |
| ('blob_adapt_area', 'blob_adapt_fill')         |          0.981 |
| ('blob_adapt_height', 'blob_adapt_fill')       |          0.981 |
| ('contrast_p99', 'contrast_max')               |          0.971 |
| ('blob_fixed_height', 'blob_whole_height')     |          0.968 |
| ('blob_fixed_area', 'blob_whole_area')         |          0.962 |
| ('blob_fixed_height', 'blob_fixed_width')      |          0.961 |
| ('blob_fixed_area', 'blob_whole_height')       |          0.961 |
| ('blob_fixed_height', 'blob_whole_area')       |          0.951 |
| ('blob_whole_height', 'blob_whole_width')      |          0.951 |
| ('blob_fixed_width', 'blob_whole_area')        |          0.951 |

## 5-fold grouped CV inside the training split (StratifiedGroupKFold on group_id): logistic regression by feature set

Out-of-fold scores; precision@top2% is the anomaly share among the highest-scored 2% of crops.

| feature set         |      n |    AP |   ROC-AUC |   precision@top2% |
|:--------------------|-------:|------:|----------:|------------------:|
| all                 | 52.000 | 0.922 |     0.906 |             0.987 |
| all except absolute | 47.000 | 0.915 |     0.898 |             0.987 |
| only absolute       |  5.000 | 0.881 |     0.864 |             0.983 |
| only spread         |  4.000 | 0.865 |     0.844 |             0.987 |
| only contrast       |  6.000 | 0.880 |     0.858 |             0.987 |
| only blob           | 18.000 | 0.844 |     0.805 |             0.983 |
| only local          |  4.000 | 0.823 |     0.805 |             0.992 |
| only profile        |  7.000 | 0.815 |     0.790 |             0.992 |
| only structure      |  4.000 | 0.737 |     0.740 |             0.925 |
| only edge           |  4.000 | 0.785 |     0.765 |             0.975 |
| all minus absolute  | 47.000 | 0.915 |     0.898 |             0.987 |
| all minus spread    | 48.000 | 0.921 |     0.905 |             0.992 |
| all minus contrast  | 46.000 | 0.921 |     0.905 |             0.987 |
| all minus blob      | 34.000 | 0.920 |     0.904 |             0.987 |
| all minus local     | 48.000 | 0.918 |     0.901 |             0.987 |
| all minus profile   | 45.000 | 0.914 |     0.897 |             0.987 |
| all minus structure | 48.000 | 0.921 |     0.905 |             0.987 |
| all minus edge      | 48.000 | 0.919 |     0.902 |             0.987 |

## Out-of-fold ROC-AUC per anomaly label vs No-Anomaly

|                |   all |   all except absolute |
|:---------------|------:|----------------------:|
| Cell           | 0.943 |                 0.942 |
| Cell-Multi     | 0.970 |                 0.964 |
| Cracking       | 0.990 |                 0.987 |
| Diode          | 0.939 |                 0.933 |
| Diode-Multi    | 0.910 |                 0.898 |
| Hot-Spot       | 0.804 |                 0.793 |
| Hot-Spot-Multi | 0.932 |                 0.906 |
| Offline-Module | 0.715 |                 0.686 |
| Shadowing      | 0.757 |                 0.747 |
| Soiling        | 0.991 |                 0.986 |
| Vegetation     | 0.928 |                 0.921 |
