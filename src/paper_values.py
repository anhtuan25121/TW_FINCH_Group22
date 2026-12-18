"""Published reference values (percent) transcribed from the CVPR 2021 PDF.

Page numbers refer to the 10-page CVF PDF. Reference values only, never targets.
"""
PAPER = {
    # Table 7, PDF p.7: Hollywood Extended (IoU, MoF)
    "Hollywood_extended": {
        ("equal_split", "avg"): {"iou": 24.6, "mof": 39.6},
        ("kmeans", "avg"): {"iou": 33.2, "mof": 55.3},
        ("finch", "avg"): {"iou": 37.1, "mof": 56.8},
        ("twfinch", "avg"): {"iou": 35.0, "mof": 55.0},
        ("twfinch", "gt"): {"iou": 38.5, "mof": 57.8},
    },
    # Table 4, PDF p.7: Inria YouTube Instructional (F1, MoF), 75% background removed
    "YTI": {
        ("equal_split", "avg"): {"f1": 27.8, "mof": 30.2},
        ("kmeans", "avg"): {"f1": 29.4, "mof": 38.5},
        ("finch", "avg"): {"f1": 35.4, "mof": 44.8},
        ("twfinch", "avg"): {"f1": 48.2, "mof": 56.7},
        ("twfinch", "gt"): {"f1": 51.9, "mof": 58.6},
    },
    # PDF p.7, "Impact of Background on YTI": all background frames kept
    "YTI_allbg": {("twfinch", "avg"): {"mof": 43.4}},
}
