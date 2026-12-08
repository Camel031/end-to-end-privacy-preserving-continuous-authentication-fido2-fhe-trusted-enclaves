import torch
import pytest


def test_batch_all_triplet_loss_zero_when_separated():
    from src.model.losses import batch_all_triplet_loss

    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])

    embeddings = torch.zeros(8, 16)
    for i, label in enumerate(labels):
        embeddings[i, label.item() * 4 : (label.item() + 1) * 4] = 1.0
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    loss, num_valid = batch_all_triplet_loss(embeddings, labels, margin=0.5)

    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_batch_all_triplet_loss_positive_when_close():
    from src.model.losses import batch_all_triplet_loss

    labels = torch.tensor([0, 0, 1, 1])
    embeddings = torch.randn(4, 16)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    loss, num_valid = batch_all_triplet_loss(embeddings, labels, margin=1.0)

    assert loss.item() > 0
    assert num_valid > 0


def test_batch_all_triplet_loss_num_valid():
    from src.model.losses import batch_all_triplet_loss

    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    embeddings = torch.randn(6, 8)
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    _, num_valid = batch_all_triplet_loss(embeddings, labels, margin=1.0)

    assert isinstance(num_valid, int)
    assert num_valid >= 0


def test_semi_hard_loss_zero_when_well_separated():
    from src.model.losses import batch_semi_hard_triplet_loss

    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    embeddings = torch.zeros(8, 16)
    for i, label in enumerate(labels):
        embeddings[i, label.item() * 4 : (label.item() + 1) * 4] = 1.0
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    loss, _ = batch_semi_hard_triplet_loss(embeddings, labels, margin=0.5)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_semi_hard_loss_positive_when_random():
    from src.model.losses import batch_semi_hard_triplet_loss

    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(6, 16), p=2, dim=1)
    loss, num_valid = batch_semi_hard_triplet_loss(embeddings, labels, margin=1.0)
    assert loss.item() > 0
    assert num_valid > 0


def test_batch_hard_loss_zero_when_well_separated():
    from src.model.losses import batch_hard_triplet_loss

    labels = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3])
    embeddings = torch.zeros(8, 16)
    for i, label in enumerate(labels):
        embeddings[i, label.item() * 4 : (label.item() + 1) * 4] = 1.0
    embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

    loss, _ = batch_hard_triplet_loss(embeddings, labels, margin=0.5)
    assert loss.item() == pytest.approx(0.0, abs=1e-5)


def test_batch_hard_loss_positive_when_random():
    from src.model.losses import batch_hard_triplet_loss

    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(6, 16), p=2, dim=1)
    loss, num_valid = batch_hard_triplet_loss(embeddings, labels, margin=1.0)
    assert loss.item() > 0
    assert num_valid > 0


def test_supcon_loss_returns_scalar_and_count():
    from src.model.losses import supervised_contrastive_loss

    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(6, 16), p=2, dim=1)

    loss, num_anchors = supervised_contrastive_loss(embeddings, labels, temperature=0.1)

    assert loss.dim() == 0
    assert torch.isfinite(loss)
    assert num_anchors == 6  # every anchor has at least one positive


def test_supcon_loss_low_when_class_clustered():
    """Same-class embeddings clustered tightly -> low SupCon loss."""
    from src.model.losses import supervised_contrastive_loss

    labels = torch.tensor([0, 0, 1, 1])
    e = torch.zeros(4, 8)
    e[0, 0] = 1.0
    e[1, 0] = 1.0  # same as e[0]
    e[2, 4] = 1.0
    e[3, 4] = 1.0  # same as e[2]
    embeddings = torch.nn.functional.normalize(e, p=2, dim=1)

    loss, _ = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
    assert loss.item() < 0.1


def test_supcon_loss_high_when_collapsed():
    """All embeddings at same point -> high SupCon loss = log(B-1).

    With every embedding identical, cosine similarities are all 1, so
    log_prob = sim - log_denom collapses to -log(B-1) for each pair,
    and the per-anchor mean is log(B-1). This is the anti-collapse
    floor: the optimizer has incentive to spread embeddings out.
    """
    from src.model.losses import supervised_contrastive_loss
    import math

    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    embeddings = torch.zeros(6, 8)
    embeddings[:, 0] = 1.0  # all same direction = collapsed

    loss, _ = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
    expected = math.log(5)  # log(B - 1) with B=6
    assert loss.item() == pytest.approx(expected, abs=0.05)


def test_supcon_loss_handles_anchors_without_positives():
    from src.model.losses import supervised_contrastive_loss

    labels = torch.tensor([0, 1, 1, 2, 2])  # label 0 has no positive
    embeddings = torch.nn.functional.normalize(torch.randn(5, 8), p=2, dim=1)
    loss, num_anchors = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
    assert torch.isfinite(loss)
    assert num_anchors == 4  # the four anchors with positives


def test_supcon_loss_zero_when_no_positives_anywhere():
    from src.model.losses import supervised_contrastive_loss

    labels = torch.tensor([0, 1, 2, 3])  # every anchor unique class
    embeddings = torch.nn.functional.normalize(torch.randn(4, 8), p=2, dim=1)
    loss, num_anchors = supervised_contrastive_loss(embeddings, labels, temperature=0.1)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert num_anchors == 0


def test_triplet_loss_dispatch_supcon():
    from src.model.losses import triplet_loss

    torch.manual_seed(0)
    labels = torch.tensor([0, 0, 1, 1])
    embeddings = torch.nn.functional.normalize(torch.randn(4, 8), p=2, dim=1)
    loss, n = triplet_loss(embeddings, labels, mining="supcon", temperature=0.1)
    assert torch.isfinite(loss)
    assert n == 4


def test_triplet_loss_dispatch_unknown_strategy():
    from src.model.losses import triplet_loss

    embeddings = torch.nn.functional.normalize(torch.randn(4, 8), p=2, dim=1)
    labels = torch.tensor([0, 0, 1, 1])
    with pytest.raises(ValueError):
        triplet_loss(embeddings, labels, mining="not_a_strategy")


def _semi_hard_loop_reference(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float
) -> tuple[torch.Tensor, int]:
    """Reference per-anchor loop for batch-semi-hard mining, kept here as the
    contract the vectorized implementation must match."""
    dist = torch.cdist(embeddings, embeddings, p=2)
    batch_size = labels.size(0)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
    pos_mask = label_eq & not_self
    neg_mask = ~label_eq

    total_loss = torch.tensor(0.0, device=embeddings.device)
    num_valid = 0
    for i in range(batch_size):
        pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
        neg_indices = neg_mask[i].nonzero(as_tuple=True)[0]
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            continue
        d_an_all = dist[i, neg_indices]
        for p in pos_indices:
            d_ap = dist[i, p]
            semi_hard = d_an_all[(d_an_all > d_ap) & (d_an_all < d_ap + margin)]
            if semi_hard.numel() > 0:
                d_an = semi_hard.min()
            else:
                hardest = d_an_all[d_an_all < d_ap + margin]
                if hardest.numel() == 0:
                    continue
                d_an = hardest.min()
            loss = torch.clamp(d_ap - d_an + margin, min=0.0)
            if loss.item() > 0:
                total_loss = total_loss + loss
                num_valid += 1
    if num_valid > 0:
        total_loss = total_loss / num_valid
    return total_loss, num_valid


def _all_loop_reference(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float
) -> tuple[torch.Tensor, int]:
    dist = torch.cdist(embeddings, embeddings, p=2)
    batch_size = labels.size(0)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
    pos_mask = label_eq & not_self
    neg_mask = ~label_eq

    total_loss = torch.tensor(0.0, device=embeddings.device)
    num_valid = 0
    for i in range(batch_size):
        pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
        neg_indices = neg_mask[i].nonzero(as_tuple=True)[0]
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            continue
        d_ap = dist[i, pos_indices]
        d_an = dist[i, neg_indices]
        triplet = torch.clamp(d_ap.unsqueeze(1) - d_an.unsqueeze(0) + margin, min=0.0)
        valid = triplet > 0
        num_valid += valid.sum().item()
        total_loss = total_loss + triplet[valid].sum()
    if num_valid > 0:
        total_loss = total_loss / num_valid
    return total_loss, int(num_valid)


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 123])
@pytest.mark.parametrize("batch_size,classes_per_batch", [(8, 4), (16, 4), (24, 6)])
def test_batch_all_matches_loop_reference(seed, batch_size, classes_per_batch):
    from src.model.losses import batch_all_triplet_loss

    torch.manual_seed(seed)
    labels = torch.randint(0, classes_per_batch, (batch_size,))
    if labels.unique().numel() < 2:
        labels[0] = (labels[0] + 1) % classes_per_batch
    embeddings = torch.nn.functional.normalize(torch.randn(batch_size, 32), p=2, dim=1)

    loss_vec, n_vec = batch_all_triplet_loss(embeddings, labels, margin=1.0)
    loss_ref, n_ref = _all_loop_reference(embeddings, labels, margin=1.0)

    assert n_vec == n_ref
    assert torch.allclose(loss_vec, loss_ref, atol=1e-5)


def _hard_loop_reference(
    embeddings: torch.Tensor, labels: torch.Tensor, margin: float
) -> tuple[torch.Tensor, int]:
    dist = torch.cdist(embeddings, embeddings, p=2)
    batch_size = labels.size(0)
    label_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    not_self = ~torch.eye(batch_size, dtype=torch.bool, device=labels.device)
    pos_mask = label_eq & not_self
    neg_mask = ~label_eq

    losses = []
    for i in range(batch_size):
        pos_indices = pos_mask[i].nonzero(as_tuple=True)[0]
        neg_indices = neg_mask[i].nonzero(as_tuple=True)[0]
        if len(pos_indices) == 0 or len(neg_indices) == 0:
            continue
        hardest_pos = dist[i, pos_indices].max()
        hardest_neg = dist[i, neg_indices].min()
        losses.append(torch.clamp(hardest_pos - hardest_neg + margin, min=0.0))
    if not losses:
        return torch.tensor(0.0, device=embeddings.device), 0
    stacked = torch.stack(losses)
    return stacked.mean(), int((stacked > 0).sum().item())


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 123])
@pytest.mark.parametrize("batch_size,classes_per_batch", [(8, 4), (16, 4), (24, 6)])
def test_semi_hard_matches_loop_reference(seed, batch_size, classes_per_batch):
    from src.model.losses import batch_semi_hard_triplet_loss

    torch.manual_seed(seed)
    labels = torch.randint(0, classes_per_batch, (batch_size,))
    if labels.unique().numel() < 2:
        labels[0] = (labels[0] + 1) % classes_per_batch
    embeddings = torch.nn.functional.normalize(torch.randn(batch_size, 32), p=2, dim=1)

    loss_vec, n_vec = batch_semi_hard_triplet_loss(embeddings, labels, margin=1.0)
    loss_ref, n_ref = _semi_hard_loop_reference(embeddings, labels, margin=1.0)

    assert n_vec == n_ref
    assert torch.allclose(loss_vec, loss_ref, atol=1e-5)


@pytest.mark.parametrize("seed", [0, 1, 7, 42, 123])
@pytest.mark.parametrize("batch_size,classes_per_batch", [(8, 4), (16, 4), (24, 6)])
def test_batch_hard_matches_loop_reference(seed, batch_size, classes_per_batch):
    from src.model.losses import batch_hard_triplet_loss

    torch.manual_seed(seed)
    labels = torch.randint(0, classes_per_batch, (batch_size,))
    if labels.unique().numel() < 2:
        labels[0] = (labels[0] + 1) % classes_per_batch
    embeddings = torch.nn.functional.normalize(torch.randn(batch_size, 32), p=2, dim=1)

    loss_vec, n_vec = batch_hard_triplet_loss(embeddings, labels, margin=1.0)
    loss_ref, n_ref = _hard_loop_reference(embeddings, labels, margin=1.0)

    assert n_vec == n_ref
    assert torch.allclose(loss_vec, loss_ref, atol=1e-5)


def test_semi_hard_handles_anchor_without_positive():
    from src.model.losses import batch_semi_hard_triplet_loss

    labels = torch.tensor([0, 1, 1, 2, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(5, 16), p=2, dim=1)
    loss, _ = batch_semi_hard_triplet_loss(embeddings, labels, margin=1.0)
    assert torch.isfinite(loss)


def test_batch_hard_handles_anchor_without_positive():
    from src.model.losses import batch_hard_triplet_loss

    labels = torch.tensor([0, 1, 1, 2, 2])
    embeddings = torch.nn.functional.normalize(torch.randn(5, 16), p=2, dim=1)
    loss, _ = batch_hard_triplet_loss(embeddings, labels, margin=1.0)
    assert torch.isfinite(loss)
