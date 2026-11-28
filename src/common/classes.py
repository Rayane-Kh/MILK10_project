# Fixed class order = columns of training_gt.csv and of the challenge submission.
# Check against the header of the official ground-truth CSV on day 1.
CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF",
           "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
NUM_CLASSES = len(CLASSES)
SEED = 42
