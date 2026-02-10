#!/usr/bin/env python3
import torch
import torch.optim as optim

def solver(parameters,cfg,args):
    return optim.Adam(parameters, lr=args.lr, betas=(0.9, 0.999))
