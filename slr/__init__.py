"""slr - pose-based sign language recognition: ASL / LSE pretraining for Colombian Sign Language (LSC).

Modules (import only what you need: extraction runs in a Python 3.11 env without torch):
    layout      the 543-point MediaPipe layout, the 81 points we keep, mirror permutation, skeleton edges
    keypoints   MediaPipe Holistic -> (frames, 543, 3) arrays                     (numpy; mediapipe/cv2 when used)
    preprocess  trim, normalise, pack clips into one .npz per dataset              (numpy, pandas)
    features    handedness fix, finger features, resampling, augmentation          (numpy)
    data        Dataset, signer-disjoint folds, k-shot sampling                     (torch)
    models      BiLSTM, PoseTransformer, checkpoints                                (torch)
    training    train / predict / metrics / prototypes                              (torch, sklearn)
    stats       paired bootstrap comparisons                                        (numpy, pandas)
    viz         stick-figure drawing                                                (matplotlib)
    config      every setting used for the reported results
"""
