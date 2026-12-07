"""Render two sparse model diagrams; full settings are in the accompanying captions."""
from pathlib import Path
import argparse
from paper_models import ROOT, temporal, motion

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,default=ROOT/'results/motion_architecture/details')
args=parser.parse_args()

if __name__=='__main__':
    temporal().export(args.output_dir)
    motion().export(args.output_dir)
