"""Bidirectional mean of maximum patch cosines. Inputs are unit descriptors."""
import torch

def symmetric_chamfer(query, gallery):
    nq, patches, dim = query.shape
    ng = len(gallery)
    dots = (query.reshape(-1, dim) @ gallery.reshape(-1, dim).T).view(nq, patches, ng, patches)
    forward = dots.amax(3).mean(1, dtype=torch.float32)
    reverse = dots.amax(1).mean(2, dtype=torch.float32)
    return (forward + reverse) * .5
