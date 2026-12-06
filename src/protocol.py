"""Fixed experiment protocol settings shared across all command-line runs."""

# Images
STUDENT_SIZE = 96  # Upsampled from EuroSAT's native 64x64 resolution.
TEACHER_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Conditions B and C use the same augmentation settings, as required by the protocol.
# VICReg defaults with two adjustments.
#   - Use input_size=96 and min_scale=0.15 because 8% crops of these small images
#     would retain too little content (Section 4.3).
#   - Use vertical flips and 90° rotations because satellite images lack a canonical orientation.
VICREG_KWARGS = dict(
    input_size=STUDENT_SIZE,
    min_scale=0.15,
    sigmas=(0.1, 2.0),  # ViewTransform defaults to 0.2 and VICRegTransform defaults to 0.1.
    vf_prob=0.5,
    hf_prob=0.5,
    rr_prob=0.5,
)

# Teacher (pinned revision and normalization from decision P1)
TEACHER_REPO = "facebook/ijepa_vith14_1k"
TEACHER_REVISION = "f157467ea509bc356ff9f61fd3c0d840eec5e04e"
TEACHER_NORM = "imagenet"
TEACHER_DIM = 1280

# Students and projectors
SIZES = {"small": (32, 64, 128, 256), "large": (64, 128, 256, 512)}
SEEDS = {"small": (0, 1, 2), "large": (0, 1)}
PROJ_DIM = 2048
VICREG_LOSS = dict(lambda_param=25, mu_param=25, nu_param=1)

# Data
UNLABELED_FRACS = (0.5, 1.0)
FRACS = (0.01, 0.10, 0.50, 1.00)
N_DRAWS = 3
UNLABELED50_SIZE = 9180
RBF_CAP = 10_000
FIXED_SUBSET_SEED = 291652

# Probes and diagnostics
PROBES = ("knn", "linear", "rbf")
KNN_MAX_K = 20
LINEAR_C_GRID = (0.01, 0.1, 1, 10)
RBF_C_GRID = (1, 10)
RBF_GAMMA_GRID = ("scale", 0.01)
CV_FOLDS = 5
KMEANS_K = 10
KMEANS_N_INIT = 10
SVM_REFERENCE = dict(kind="vicreg", size="small", seed=0, unlabeled_frac=1.0)

# TrainArgs defaults
EPOCHS = 50
BATCH_SIZE = 256
LR = 1e-3
WEIGHT_DECAY = 1e-5
WARMUP_EPOCHS = 5
DIAG_EVERY = 10
NUM_WORKERS = 4
