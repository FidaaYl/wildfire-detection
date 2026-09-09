# Prepared Wildfire & Smoke Dataset Statistics

## Dataset Overview
- **Total Images**: 21,827
- **Hard Negatives / Background Images**: 10,138
- **Total Fire Annotations**: 11,865
- **Total Smoke Annotations**: 14,692
- **Class Labels**: `0: fire`, `1: smoke`

## Split Distribution
| Split   |   Total Images |   Positive Imgs |   Negative Imgs |   Fire BBoxes |   Smoke BBoxes |   Total BBoxes |
|---------|----------------|-----------------|-----------------|---------------|----------------|----------------|
| TRAIN   |          17460 |            9350 |            8110 |          9515 |          11773 |          21288 |
| VAL     |           2180 |            1167 |            1013 |          1170 |           1503 |           2673 |
| TEST    |           2187 |            1172 |            1015 |          1180 |           1416 |           2596 |

## Class Balance Ratio
- **Fire to Smoke Bounding Box Ratio**: 0.81 : 1
- **Negative-to-Positive Image Ratio**: 0.87 : 1

*Generated automatically by 07_dataset_report.py*
