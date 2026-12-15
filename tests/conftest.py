import os

# torch.compile makes the tiny smoke trainings much slower than the trainings
# themselves; the smoke tests only check that every Domain trains end to end.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
