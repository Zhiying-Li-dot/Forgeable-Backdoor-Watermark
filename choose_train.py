from genericpath import exists
import os, shutil
import torch
from tqdm import tqdm
import argparse
parser = argparse.ArgumentParser(description='Filter Poisoned Samples')
parser.add_argument('--root', default=os.path.abspath(os.curdir), type=str, help=f'root directory (default {os.path.abspath(os.curdir)})')
args = parser.parse_args()

ids = torch.load(os.path.join(args.root, "ids.pt")).sort()[0].tolist()
# print(ids)
save_dir = os.path.join(args.root, "poisoned_train")
source_dir = os.path.join(args.root, "train")
if os.path.exists(save_dir):
    shutil.rmtree(save_dir)
os.makedirs(save_dir)
for i in tqdm(ids):
    shutil.copy(os.path.join(source_dir, f"{i}.pt"), os.path.join(save_dir, f"{i}.pt"))
