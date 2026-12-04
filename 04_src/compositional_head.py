"""Factorization-only CMH for the ten original HBFMID labels."""
import torch
from torch import nn


class LeafLogits(nn.Module):
    @staticmethod
    def product_logit(a, b):
        # logit(sigmoid(a) * sigmoid(b)), stable even when either sigmoid rounds to one.
        return -torch.logsumexp(torch.stack((-a, -b, -a-b)), dim=0)

    def forward(self, logits):
        family = logits[:, :8].float()
        variant = logits[:, 8:].float()
        oblique, transverse = family[:, 4:5], family[:, 7:8]
        return torch.cat((family[:, :4],
                          self.product_logit(oblique, variant[:, :1]),
                          self.product_logit(oblique, -variant[:, :1]),
                          family[:, 5:7],
                          self.product_logit(transverse, variant[:, 1:]),
                          self.product_logit(transverse, -variant[:, 1:])), dim=1)


@torch.no_grad()
def install_compositional_head(model):
    head = model.model[-1]
    if head.nc != 10 or head.end2end:
        raise ValueError("CMH expects the ten-class YOLO11 detection head")
    for branch in head.cv3:
        classifier = branch[-1]
        # Preserve the singleton channels. Use the two original filters in each
        # paired family as its family and variant filters, respectively.
        order = [0, 1, 2, 3, 4, 6, 7, 8, 5, 9]
        classifier.weight.copy_(classifier.weight[order])
        bias = classifier.bias
        flat_prior = bias.sigmoid()
        bias.copy_(bias[order])
        bias[4] = torch.logit(flat_prior[4] + flat_prior[5])
        bias[7] = torch.logit(flat_prior[8] + flat_prior[9])
        bias[8:] = 0
        decoder = LeafLogits()
        reconstructed = decoder(bias.reshape(1, 10, 1, 1)).sigmoid().flatten()
        torch.testing.assert_close(reconstructed, flat_prior, atol=1e-8, rtol=1e-5)
        branch.append(decoder)
