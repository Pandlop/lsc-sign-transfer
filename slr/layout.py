"""he keypoint layout. MediaPipe gives 543 points per frame, stored in this order (the Kaggle ISLR layout):
0-467 face | 468-488 left hand | 489-521 pose | 522-542 right hand.
Keep 81 of them: both hands (42), 9 upper-body pose points, the outer lips (20) and the eyebrows (10).
"""
import numpy as np

N_FACE, N_HAND, N_POSE = 468, 21, 33
N_RAW = N_FACE + N_HAND + N_POSE + N_HAND  # 543
FACE0, LH0, POSE0, RH0 = 0, 468, 489, 522

         # nose, eyes, shoulders,  elbows,  wrists
POSE_IDS = [0,   2, 5,  11, 12,    13, 14,  15, 16]

LIPS_IDS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409,  # outer lip contour (face-mesh ids)
            291, 375, 321, 405, 314, 17, 84, 181, 91, 146]

           #left brow,              right brow
BROW_IDS = [70, 63, 105, 66, 107,   336, 296, 334, 293, 300]  # upper edge of each eyebrow

SELECT = (list(range(LH0, LH0 + 21)) + list(range(RH0, RH0 + 21))
          + [POSE0 + i for i in POSE_IDS] + [FACE0 + i for i in LIPS_IDS] + [FACE0 + i for i in BROW_IDS])
PARTS = {"left_hand": (0, 21), "right_hand": (21, 42), "pose": (42, 51), "lips": (51, 71), "brows": (71, 81)}
N_POINTS = len(SELECT)  # 81
LH, RH = PARTS["left_hand"], PARTS["right_hand"]

# positions inside the 81-point array
P_NOSE = PARTS["pose"][0] + POSE_IDS.index(0)
P_LSH = PARTS["pose"][0] + POSE_IDS.index(11)
P_RSH = PARTS["pose"][0] + POSE_IDS.index(12)
P_LWRIST, P_RWRIST = LH[0], RH[0]

# left <-> right permutation of the 81 points (for mirroring a clip)
_POSE_PAIR = {0: 0, 2: 5, 5: 2, 11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}
_LIP_PAIR = {61: 291, 185: 409, 40: 270, 39: 269, 37: 267, 0: 0, 17: 17, 146: 375, 91: 321, 181: 405, 84: 314}
_LIP_PAIR.update({v: k for k, v in list(_LIP_PAIR.items())})

MIRROR = np.array(list(range(21, 42)) + list(range(0, 21))
                  + [42 + POSE_IDS.index(_POSE_PAIR[i]) for i in POSE_IDS]
                  + [51 + LIPS_IDS.index(_LIP_PAIR[i]) for i in LIPS_IDS]
                  + [71 + (9 - j) for j in range(10)])          # brows: [L0..L4, R4..R0] -> reversed

# lines for a stick figure in the 81-point layout
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
              (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
_P = PARTS["pose"][0]
POSE_EDGES = [(_P + POSE_IDS.index(a), _P + POSE_IDS.index(b)) for a, b in
              [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (0, 2), (0, 5)]]
