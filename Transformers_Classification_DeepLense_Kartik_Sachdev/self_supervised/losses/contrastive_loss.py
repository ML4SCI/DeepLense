import torch
import torch.nn as nn
import numpy as np
import warnings
from torch.nn.functional import cosine_similarity

# Define the contrastive loss function
class ContrastiveLossCrossEntropy(nn.Module):
    def __init__(self, temperature, device):
        super(ContrastiveLossCrossEntropy, self).__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        self.temperature = temperature
        self.device = device

    def forward(self, embeddings, labels):
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings tensor [batch_size, feature_dim], got shape {tuple(embeddings.shape)}."
            )
        batch_size = embeddings.size(0)
        device = embeddings.device
        similarity_matrix = torch.matmul(embeddings, embeddings.t()) / self.temperature
        mask = torch.eye(batch_size, dtype=torch.bool, device=device)

        positives = similarity_matrix[~mask].view(batch_size, -1)
        negatives = similarity_matrix[mask].view(batch_size, -1)

        logits = torch.cat([positives, negatives], dim=1)
        labels = torch.arange(batch_size, device=device)

        loss = nn.CrossEntropyLoss()(logits, labels)
        return loss


# Define the contrastive loss function
class ContrastiveLossEuclidean(nn.Module):
    def __init__(self, margin):
        super().__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = nn.functional.pairwise_distance(output1, output2)
        loss_contrastive = torch.mean(
            (1 - label) * torch.pow(euclidean_distance, 2)
            + (label)
            * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2)
        )
        return loss_contrastive


# Define the contrastive loss function
class ContrastiveLossEmbedding(nn.Module):
    def __init__(self, temperature, device):
        super(ContrastiveLossEmbedding, self).__init__()
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        self.temperature = temperature
        self.device = device

    def forward(self, embeddings):
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected 2D embeddings tensor [batch_size, feature_dim], got shape {tuple(embeddings.shape)}."
            )
        batch_size = embeddings.size(0)
        if batch_size < 2:
            raise ValueError(f"ContrastiveLossEmbedding requires batch size >= 2, got {batch_size}.")
        similarity_matrix = torch.matmul(embeddings, embeddings.t()) / self.temperature
        mask = torch.eye(batch_size, dtype=torch.bool, device=embeddings.device)

        similarities = similarity_matrix[~mask].view(batch_size, -1)
        loss = -(
            torch.logsumexp(similarities, dim=1)
            - torch.logsumexp(similarity_matrix, dim=1)
        ).mean()
        return loss


class SimCLR_Loss(nn.Module):
    def __init__(self, batch_size, temperature):
        super(SimCLR_Loss, self).__init__()
        if batch_size < 1:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        if temperature <= 0:
            raise ValueError(f"temperature must be positive, got {temperature}.")
        self.batch_size = batch_size
        self.temperature = temperature

        self.register_buffer(
            "mask", self.mask_correlated_samples(batch_size), persistent=False
        )
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=torch.bool)
        mask = mask.fill_diagonal_(0)

        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        if z_i.ndim != 2 or z_j.ndim != 2:
            raise ValueError(
                f"Expected 2D feature tensors [batch_size, feature_dim], got shapes {tuple(z_i.shape)} and {tuple(z_j.shape)}."
            )
        if z_i.shape != z_j.shape:
            raise ValueError(
                f"Expected z_i and z_j to have matching shape, got {tuple(z_i.shape)} and {tuple(z_j.shape)}."
            )
        cur_batch_size = z_i.size(0)
        if cur_batch_size < 2:
            raise ValueError(
                f"SimCLR_Loss requires a batch size of at least 2, got {cur_batch_size}."
            )
        N = 2 * cur_batch_size

        z = torch.cat((z_i, z_j), dim=0)

        sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature

        sim_i_j = torch.diag(sim, cur_batch_size)
        sim_j_i = torch.diag(sim, -cur_batch_size)

        mask = (
            self.mask.to(z.device)
            if cur_batch_size == self.batch_size
            else self.mask_correlated_samples(cur_batch_size).to(z.device)
        )

        # We have 2N samples, but with Distributed training every GPU gets N examples too, resulting in: 2xNxN
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = sim[mask].reshape(N, -1)

        # SIMCLR
        labels = torch.zeros(N, dtype=torch.long, device=positive_samples.device)

        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        return loss


def contrastive_loss(proj_feat1, proj_feat2, temperature=0.5, neg_pairs="all"):
    """
    contrastive_loss(proj_feat1, proj_feat2)

    Returns contrastive loss, given sets of projected features, with positive
    pairs matched along the batch dimension.

    Required args:
    - proj_feat1 (2D torch Tensor): first set of projected features
        (batch_size x feat_size)
    - proj_feat2 (2D torch Tensor): second set of projected features
        (batch_size x feat_size)

    Optional args:
    - temperature (float): relaxation temperature. (default: 0.5)
    - neg_pairs (str or num): If "all", all available negative pairs are used
        for the loss calculation. Otherwise, only a certain number or
        proportion of the negative pairs available in the batch, as specified
        by the parameter, are randomly sampled and included in the
        calculation, e.g. 5 for 5 examples or 0.05 for 5% of negative pairs.
        (default: "all")

    Returns:
    - loss (float): mean contrastive loss
    """

    device = proj_feat1.device

    if temperature <= 0:
        raise ValueError(f"temperature must be positive, got {temperature}.")

    if proj_feat1.ndim != 2 or proj_feat2.ndim != 2:
        raise ValueError(
            f"Expected 2D projected feature tensors [batch_size, feat_size], got shapes {tuple(proj_feat1.shape)} and {tuple(proj_feat2.shape)}."
        )
    if len(proj_feat1) != len(proj_feat2):
        raise ValueError(
            f"Batch dimension of proj_feat1 ({len(proj_feat1)}) "
            f"and proj_feat2 ({len(proj_feat2)}) should be same"
        )
    if proj_feat1.shape != proj_feat2.shape:
        raise ValueError(
            f"Expected matching shapes for proj_feat1 {tuple(proj_feat1.shape)} "
            f"and proj_feat2 {tuple(proj_feat2.shape)}."
        )

    batch_size = len(proj_feat1)  # N
    z1 = nn.functional.normalize(proj_feat1, dim=1)
    z2 = nn.functional.normalize(proj_feat2, dim=1)

    proj_features = torch.cat([z1, z2], dim=0)  # 2N x projected feature dimension
    similarity_mat = nn.functional.cosine_similarity(
        proj_features.unsqueeze(1), proj_features.unsqueeze(0), dim=2
    )  # dim: 2N x 2N

    # initialize arrays to identify sets of positive and negative examples
    pos_sample_indicators = torch.roll(torch.eye(2 * batch_size), batch_size, 1)
    neg_sample_indicators = torch.ones(2 * batch_size) - torch.eye(2 * batch_size)

    if neg_pairs != "all":
        if isinstance(neg_pairs, bool) or not isinstance(neg_pairs, (int, float)):
            raise ValueError(f"neg_pairs must be 'all' or a non-negative number, got {neg_pairs!r}.")
        if batch_size < 2:
            raise ValueError(
                f"Subsampling negative pairs requires batch_size >= 2, got {batch_size}."
            )
        # here, positive pairs are NOT included in the negative pairs
        min_val = 1
        max_val = int(torch.sum(neg_sample_indicators[0]).item() - 1)
        if neg_pairs < 0:
            raise ValueError(
                f"Cannot use a negative amount of negative pairs " f"({neg_pairs})."
            )
        elif neg_pairs < 1:
            num_retain = int(neg_pairs * len(neg_sample_indicators))
        else:
            num_retain = int(neg_pairs)

        if num_retain < min_val:
            warnings.warn(
                "Increasing the number of negative pairs to use per "
                f"image in the contrastive loss from {num_retain} to the "
                f"minimum value of {min_val}."
            )
            num_retain = min_val
        elif num_retain > max_val:  # retain all
            num_retain = max_val

        # randomly identify the values to retain for each column
        exclusion_indicators = (
            torch.absolute(1 - neg_sample_indicators) + pos_sample_indicators
        )
        random_values = (
            torch.rand_like(neg_sample_indicators) + exclusion_indicators * 100
        )
        retain_bool = (
            torch.argsort(torch.argsort(random_values, axis=1), axis=1) < num_retain
        )

        neg_sample_indicators *= retain_bool
        if not (torch.sum(neg_sample_indicators, dim=1) == num_retain).all():
            raise NotImplementedError(
                "Implementation error. Not all images "
                f"have been assigned {num_retain} random negative pair(s)."
            )

    scaled_similarity = similarity_mat / temperature
    pos_mask = pos_sample_indicators.to(device=device) > 0
    neg_mask = neg_sample_indicators.to(device=device) > 0

    log_numerator = torch.logsumexp(
        scaled_similarity.masked_fill(~pos_mask, float("-inf")), dim=1
    )
    log_denominator = torch.logsumexp(
        scaled_similarity.masked_fill(~neg_mask, float("-inf")), dim=1
    )

    loss = torch.mean(log_denominator - log_numerator)

    return loss


def test_simclr_loss():
    loss_fn = SimCLR_Loss(batch_size=8, temperature=0.5)
    z_i = torch.randn(4, 16)
    z_j = torch.randn(4, 16)
    loss = loss_fn(z_i, z_j)
    assert torch.isfinite(loss), f"Expected finite SimCLR loss, got {loss}"


class NegativeCosineSimilarity(torch.nn.Module):
    """Implementation of the Negative Cosine Simililarity used in the SimSiam[0] paper.

    """

    def __init__(self, dim: int = 1, eps: float = 1e-8) -> None:
        """Same parameters as in torch.nn.CosineSimilarity

        Args:
            dim (int, optional):
                Dimension where cosine similarity is computed. Default: 1
            eps (float, optional):
                Small value to avoid division by zero. Default: 1e-8
        """
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        return -cosine_similarity(x0, x1, self.dim, self.eps).mean()
    

if __name__ == "__main__":
    cos = cosine_similarity
    test_simclr_loss()
