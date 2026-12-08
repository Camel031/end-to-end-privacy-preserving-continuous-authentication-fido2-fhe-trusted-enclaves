import torch

MINING_STRATEGIES = ("batch_all", "batch_semi_hard", "batch_hard", "supcon")


def _pairwise_distance_matrix(embeddings: torch.Tensor) -> torch.Tensor:
    return torch.cdist(embeddings, embeddings, p=2)


def _label_masks(labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size = labels.size(0)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
    pos_mask = label_eq & not_self
    neg_mask = ~label_eq
    return pos_mask, neg_mask


def batch_all_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Batch-all Triplet Loss (Stragapede et al. 2023 strategy).

    For every valid (anchor, positive, negative) triplet in the batch,
    compute loss = max(d(a,p) - d(a,n) + margin, 0).
    Average over all valid (loss > 0) triplets.

    Args:
        embeddings: L2-normalized, shape [batch_size, embedding_dim]
        labels: integer user labels, shape [batch_size]
        margin: minimum desired separation

    Returns:
        (loss, num_valid_triplets)
    """
    dist = _pairwise_distance_matrix(embeddings)
    pos_mask, neg_mask = _label_masks(labels)
    device = embeddings.device

    # Triplet loss tensor [B, B, B]: triplet[i, j, k] = clamp(d(i,j) - d(i,k) + m)
    # over valid pairs where j is positive of i and k is negative of i.
    d_ap = dist.unsqueeze(2)
    d_an = dist.unsqueeze(1)
    valid = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)

    triplet = torch.clamp(d_ap - d_an + margin, min=0.0)
    triplet = torch.where(valid, triplet, torch.zeros((), device=device, dtype=dist.dtype))

    positive = triplet > 0
    num_valid = int(positive.sum().item())
    if num_valid == 0:
        return torch.tensor(0.0, device=device), 0
    return triplet.sum() / num_valid, num_valid


def batch_semi_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Batch-semi-hard Triplet Loss (FaceNet, Schroff et al. 2015).

    For each (anchor, positive) pair, pick the negative such that
    d(a, p) < d(a, n) < d(a, p) + margin (semi-hard region: still
    violating margin but not the absolute hardest). If no semi-hard
    negative exists for a pair, fall back to the hardest negative
    that still violates margin (d(a, n) < d(a, p) + margin); if none
    violates, skip the pair.

    Vectorized via a [B, B, B] mask over (anchor, positive, negative).
    Memory grows cubically in batch size — fine for B <= 256, watch out
    for larger batches.

    Returns:
        (loss, num_valid_pairs)
    """
    dist = _pairwise_distance_matrix(embeddings)
    pos_mask, neg_mask = _label_masks(labels)
    batch_size = embeddings.size(0)
    device = embeddings.device

    d_ap = dist.unsqueeze(2)
    d_an = dist.unsqueeze(1)
    valid = pos_mask.unsqueeze(2) & neg_mask.unsqueeze(1)
    inf = torch.full((), float("inf"), device=device, dtype=dist.dtype)

    semi_hard = valid & (d_an > d_ap) & (d_an < d_ap + margin)
    has_semi = semi_hard.any(dim=2)
    d_an_semi = torch.where(semi_hard, d_an.expand(batch_size, batch_size, batch_size), inf).amin(dim=2)

    fallback = valid & (d_an < d_ap + margin) & ~has_semi.unsqueeze(2)
    has_fallback = fallback.any(dim=2)
    d_an_fb = torch.where(fallback, d_an.expand(batch_size, batch_size, batch_size), inf).amin(dim=2)

    d_an_chosen = torch.where(has_semi, d_an_semi, d_an_fb)
    valid_pair = pos_mask & (has_semi | has_fallback)

    losses = torch.clamp(dist - d_an_chosen + margin, min=0.0)
    losses = torch.where(valid_pair, losses, torch.zeros((), device=device, dtype=dist.dtype))

    num_valid = int((losses > 0).sum().item())
    if num_valid == 0:
        return torch.tensor(0.0, device=device), 0
    return losses.sum() / num_valid, num_valid


def batch_hard_triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 1.0,
) -> tuple[torch.Tensor, int]:
    """Batch-hard Triplet Loss (Hermans et al. 2017, "In Defense of...").

    For each anchor, take the hardest positive (max d_ap) and the
    hardest negative (min d_an). Average loss over anchors that have
    both at least one positive and one negative.
    """
    dist = _pairwise_distance_matrix(embeddings)
    pos_mask, neg_mask = _label_masks(labels)
    device = embeddings.device

    neg_inf = torch.full((), float("-inf"), device=device, dtype=dist.dtype)
    inf = torch.full((), float("inf"), device=device, dtype=dist.dtype)

    hardest_pos = torch.where(pos_mask, dist, neg_inf).amax(dim=1)
    hardest_neg = torch.where(neg_mask, dist, inf).amin(dim=1)
    valid_anchor = pos_mask.any(dim=1) & neg_mask.any(dim=1)

    if not valid_anchor.any():
        return torch.tensor(0.0, device=device), 0

    per_anchor = torch.clamp(hardest_pos - hardest_neg + margin, min=0.0)
    per_anchor = per_anchor[valid_anchor]
    num_valid = int((per_anchor > 0).sum().item())
    return per_anchor.mean(), num_valid


def supervised_contrastive_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 0.07,
) -> tuple[torch.Tensor, int]:
    """Supervised Contrastive Loss (Khosla et al. NeurIPS 2020).

    For L2-normalized embeddings, computes per-anchor:
        L_i = -1/|P(i)| * sum_{p in P(i)} log( exp(z_i . z_p / T) /
                                              sum_{a in A(i)} exp(z_i . z_a / T) )

    where P(i) = same-label samples (excluding self) and A(i) = all
    samples (excluding self). Anchors with no positives in the batch
    are dropped from the average.

    More anti-collapse than triplet loss because the softmax denominator
    contains a uniformity term: collapsing all embeddings together would
    make the denominator's contributions equal to the numerator and so
    the loss stays at log(B-1), much higher than the achievable loss
    when class structure is exploited.

    Args:
        embeddings: L2-normalized, shape [batch_size, embedding_dim]
        labels: integer user labels, shape [batch_size]
        temperature: softmax temperature; smaller means sharper

    Returns:
        (loss, num_anchors_with_positives)
    """
    batch_size = embeddings.size(0)
    device = embeddings.device

    # Cosine similarity (assumes unit-norm embeddings) scaled by 1/T
    sim = (embeddings @ embeddings.T) / temperature  # [B, B]

    not_self = ~torch.eye(batch_size, dtype=torch.bool, device=device)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    pos_mask = label_eq & not_self  # [B, B]

    # Subtract per-row max (excluding self) for numerical stability
    sim_for_max = sim.masked_fill(~not_self, float("-inf"))
    sim_max = sim_for_max.max(dim=1, keepdim=True).values.detach()
    sim = sim - sim_max  # [B, B]

    # exp(sim), zero out the self-position so it does not appear in the
    # denominator (we exclude i itself from A(i)).
    exp_sim = torch.exp(sim) * not_self.to(sim.dtype)  # [B, B]

    # log denominator per anchor: log sum_{a != i} exp(sim_ia)
    log_denom = torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-12)  # [B, 1]

    # log probability: log( exp(sim_ip) / denom ) = sim_ip - log_denom
    log_prob = sim - log_denom  # [B, B]

    # Per-anchor loss = -mean over its positives
    pos_count = pos_mask.sum(dim=1)  # [B]
    has_pos = pos_count > 0

    if not has_pos.any():
        return torch.tensor(0.0, device=device), 0

    pos_log_prob_sum = (log_prob * pos_mask.to(log_prob.dtype)).sum(dim=1)
    per_anchor = -pos_log_prob_sum / pos_count.clamp(min=1).to(log_prob.dtype)
    per_anchor = per_anchor[has_pos]

    return per_anchor.mean(), int(has_pos.sum().item())


def triplet_loss(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    margin: float = 1.0,
    mining: str = "batch_all",
    temperature: float = 0.07,
) -> tuple[torch.Tensor, int]:
    """Dispatch to the requested mining strategy.

    `margin` is used by the three triplet variants. `temperature` is
    used by the supcon variant. Each variant ignores the other.
    """
    if mining == "batch_all":
        return batch_all_triplet_loss(embeddings, labels, margin)
    if mining == "batch_semi_hard":
        return batch_semi_hard_triplet_loss(embeddings, labels, margin)
    if mining == "batch_hard":
        return batch_hard_triplet_loss(embeddings, labels, margin)
    if mining == "supcon":
        return supervised_contrastive_loss(embeddings, labels, temperature)
    raise ValueError(
        f"Unknown mining strategy '{mining}'. Choose from {MINING_STRATEGIES}."
    )
