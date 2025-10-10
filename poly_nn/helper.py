from typing import (
    Iterator,
    Tuple,
    Union,
    List
)
from argparse import ArgumentParser
import pandas as pd
import numpy as np
import torch

def get_feature_multiplication(
    x:np.ndarray, 
    index_pairs:Union[Iterator[Tuple[int, int]], torch.Tensor]
    ) -> torch.Tensor:
    out = []
    for i, j in index_pairs:
        out.append(
            x[:, i:i+1] * x[:, j:j+1]
        )
    out = np.concatenate(out, axis=1)
    assert out.shape[1] == len(index_pairs)
    return out

def check_args(args:Union[ArgumentParser, dict]):
    if isinstance(args, dict):
        if "spectral" in args.keys():
            assert args['sig_spectral'] >= 0., args['sig_spectral']
            return
    if args.spectral:
       assert args.sig_spectral >= 0., args.sig_spectral
       return

def get_equal_yx_line(xmin, xmax):
    x = np.zeros((2, 2))
    x[0, :] = [xmin, xmin]
    x[1, :] = [xmax, xmax]
    return x
