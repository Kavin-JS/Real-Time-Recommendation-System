import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
# The CLIs set one thread; the tests must too, because with more the suite can hang.
torch.set_num_threads(1)
