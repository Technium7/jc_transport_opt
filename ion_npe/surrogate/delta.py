"""Seed-conditioned candidate-versus-incumbent heating model.

The search simulator evaluates candidates and the incumbent on common random
seeds.  This model uses the deterministic Fourier draws behind those seeds and
learns the paired log total-heating ratio directly.  It intentionally exposes
the same ``expected_total`` and ``epistemic_total_std`` interface as the mean
surrogate so it can be used by the existing hybrid acquisition code.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from ion_npe.dynamics import path_frame_noise_features

from .layout import field_features, normalize_design
from .model import SurrogateConfig, build_encoder, default_device
from .torch_compat import tensor_to_numpy, to_tensor


NOISE_FEATURES = 18


class SeedDeltaNet(nn.Module):
    """Shared design encoder plus a per-noise-realization comparison head."""

    def __init__(self, config: SurrogateConfig):
        super().__init__()
        self.config = config
        self.encoder = build_encoder(config)
        width = self.encoder.out_dim
        self.noise = nn.Sequential(
            nn.Linear(NOISE_FEATURES, width),
            nn.SiLU(),
            nn.LayerNorm(width),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(4 * width),
            nn.Linear(4 * width, width),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(width, max(width // 2, 16)),
            nn.SiLU(),
            nn.Linear(max(width // 2, 16), 1),
        )

    def forward(self, candidate, incumbent, field, noise):
        candidate_hidden = self.encoder(candidate, field)
        if len(incumbent) > 1 and torch.equal(incumbent, incumbent[:1].expand_as(incumbent)) \
                and torch.equal(field, field[:1].expand_as(field)):
            incumbent_hidden = self.encoder(incumbent[:1], field[:1]).expand(len(candidate), -1)
        else:
            incumbent_hidden = self.encoder(incumbent, field)
        noise_hidden = self.noise(noise)
        candidate_hidden = candidate_hidden[:, None, :]
        incumbent_hidden = incumbent_hidden[:, None, :]
        noise_hidden = noise_hidden[None, :, :].expand(len(candidate), -1, -1)
        features = torch.cat((
            candidate_hidden.expand(-1, noise_hidden.shape[1], -1),
            (candidate_hidden - incumbent_hidden).expand(-1, noise_hidden.shape[1], -1),
            (candidate_hidden * incumbent_hidden).expand(-1, noise_hidden.shape[1], -1),
            noise_hidden,
        ), dim=-1)
        return self.head(features).squeeze(-1)


class SeedDeltaPredictor:
    """Predict mean heating by averaging paired seed-conditioned responses."""

    def __init__(
        self, model, lower, upper, e_ref, seeds, incumbent_design,
        incumbent_quanta, device="cpu",
    ):
        self.model = model
        self.lower = np.asarray(lower, dtype=np.float64)
        self.upper = np.asarray(upper, dtype=np.float64)
        self.e_ref = float(e_ref)
        self.seeds = np.asarray(seeds, dtype=int)
        self.incumbent_design = np.asarray(incumbent_design, dtype=np.float64).reshape(-1)
        self.incumbent_quanta = np.asarray(incumbent_quanta, dtype=np.float64)
        self.incumbent_seed_totals = np.sum(self.incumbent_quanta, axis=-1)
        if self.incumbent_quanta.shape != (len(self.seeds), 3):
            raise ValueError("incumbent quanta do not match the noise seed panel")
        if not np.isfinite(self.incumbent_seed_totals).all():
            raise ValueError("seed-conditioned model needs a complete incumbent panel")
        self.noise_features = np.vstack([path_frame_noise_features(seed) for seed in self.seeds])
        self.device = torch.device(device)
        self.model.to(self.device)
        self.model.eval()

    @property
    def config(self):
        return self.model.config

    def predict_log_ratio(self, design, sigma, batch_size=4096):
        design = np.asarray(design, dtype=np.float64)
        if design.ndim == 1:
            design = design.reshape(1, -1)
        sigma = np.asarray(sigma, dtype=np.float64)
        if sigma.ndim == 0:
            sigma = np.full(len(design), float(sigma))
        sigma = sigma.reshape(-1)
        if len(sigma) == 1 and len(design) > 1:
            sigma = np.full(len(design), float(sigma[0]))
        if len(sigma) != len(design):
            raise ValueError("field amplitude and design batch disagree")

        count = len(design)
        candidate = normalize_design(design, self.lower, self.upper)
        incumbent = np.broadcast_to(
            normalize_design(self.incumbent_design, self.lower, self.upper), candidate.shape,
        ).copy()
        field = field_features(sigma, self.e_ref)
        noise = self.noise_features.astype(np.float32)
        values = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(candidate), int(batch_size)):
                stop = min(start + int(batch_size), len(candidate))
                pred = self.model(
                    to_tensor(candidate[start:stop], dtype=torch.float32, device=self.device),
                    to_tensor(incumbent[start:stop], dtype=torch.float32, device=self.device),
                    to_tensor(field[start:stop], dtype=torch.float32, device=self.device),
                    to_tensor(noise, dtype=torch.float32, device=self.device),
                )
                values.append(tensor_to_numpy(pred.detach().cpu()))
        return np.concatenate(values, axis=0).reshape(count, len(self.seeds))

    def expected_total(self, design, sigma):
        delta = np.clip(self.predict_log_ratio(design, sigma), -12.0, 12.0)
        return np.mean(self.incumbent_seed_totals[None, :] * np.power(10.0, delta), axis=1)

    def epistemic_total_std(self, design, sigma):
        return None

    def save(self, path, extra=None):
        payload = {
            "kind": "seed_delta",
            "state_dict": self.model.state_dict(),
            "config": asdict(self.config),
            "lower": self.lower,
            "upper": self.upper,
            "e_ref": self.e_ref,
            "seeds": self.seeds,
            "incumbent_design": self.incumbent_design,
            "incumbent_quanta": self.incumbent_quanta,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)


class SeedDeltaEnsemblePredictor:
    """Deep ensemble for paired mean predictions and epistemic uncertainty."""

    def __init__(self, members):
        if len(members) < 2:
            raise ValueError("a seed-delta ensemble needs at least two members")
        self.members = list(members)
        first = self.members[0]
        self.lower = first.lower
        self.upper = first.upper
        self.e_ref = first.e_ref
        self.device = first.device

    @property
    def config(self):
        return self.members[0].config

    def expected_total(self, design, sigma):
        values = np.stack([member.expected_total(design, sigma) for member in self.members])
        return values.mean(axis=0)

    def epistemic_total_std(self, design, sigma):
        values = np.stack([member.expected_total(design, sigma) for member in self.members])
        return values.std(axis=0)

    def save(self, directory, extra=None):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for index, member in enumerate(self.members):
            member.save(directory / "member_{}.pt".format(index), extra=extra if index == 0 else None)
        torch.save(
            {"kind": "seed_delta_ensemble", "n_members": len(self.members)},
            directory / "ensemble.pt",
        )


def train_seed_delta_ensemble(
    split,
    seeds,
    incumbent_design,
    incumbent_quanta,
    config,
    n_members=5,
    epochs=40,
    batch_size=256,
    lr=3e-4,
    weight_decay=1e-4,
    patience=10,
    seed=0,
    device=None,
    init_weights=None,
    log_every=5,
):
    """Train bootstrapped paired models on every observed design-seed pair."""
    if int(n_members) < 2:
        raise ValueError("seed-conditioned acquisition needs at least two ensemble members")
    if device is None:
        device = default_device()
    device = torch.device(device)
    train_pack = _pack_delta(
        split, split.train, seeds, incumbent_design, incumbent_quanta, config.e_ref,
    )
    val_pack = _pack_delta(
        split, split.val, seeds, incumbent_design, incumbent_quanta, config.e_ref,
    )
    root = Path(init_weights) if init_weights else None
    members = []
    histories = []
    scores = []
    for member_index in range(int(n_members)):
        member_seed = int(seed) + 1009 * member_index
        np.random.seed(member_seed)
        torch.manual_seed(member_seed)
        model = SeedDeltaNet(config).to(device)
        checkpoint = None
        if root is not None:
            checkpoint = root / "member_{}.pt".format(member_index) if root.is_dir() else root
            if checkpoint.exists():
                payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
                if payload.get("kind") != "seed_delta":
                    raise ValueError("expected a seed-delta checkpoint")
                model.load_state_dict(payload["state_dict"])
        optimizer = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(epochs), 1))
        loader, train_noise = _delta_loader(train_pack, batch_size, member_seed)
        train_noise = train_noise.to(device)
        best_score = np.inf
        best_state = deepcopy(model.state_dict())
        stalled = 0
        history = {"train": [], "val": []}
        print("  seed-delta ensemble member {}/{}".format(member_index + 1, n_members), flush=True)
        for epoch in range(int(epochs)):
            model.train()
            losses = []
            for candidate, incumbent, field, target, mask in loader:
                optimizer.zero_grad(set_to_none=True)
                pred = model(
                    candidate.to(device), incumbent.to(device), field.to(device),
                    train_noise,
                )
                target = target.to(device)
                mask = mask.to(device)
                per_seed = F.smooth_l1_loss(pred, target, beta=0.2, reduction="none")
                loss = (per_seed * mask).sum() / mask.sum().clamp_min(1)
                if not torch.isfinite(loss):
                    raise RuntimeError("seed-delta loss became non-finite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
            scheduler.step()
            train_loss = float(np.mean(losses))
            score = _delta_score(model, val_pack, device)
            history["train"].append(train_loss)
            history["val"].append(score)
            if score < best_score - 1e-6:
                best_score = float(score)
                best_state = deepcopy(model.state_dict())
                stalled = 0
            else:
                stalled += 1
            if log_every and (epoch % int(log_every) == 0 or epoch == int(epochs) - 1):
                print("    epoch {:3d} train {:.4g} val {:.4g}".format(epoch, train_loss, score), flush=True)
            if patience and stalled >= int(patience) and epoch + 1 < int(epochs):
                print("    early stop at epoch {}".format(epoch), flush=True)
                break
        model.load_state_dict(best_state)
        members.append(SeedDeltaPredictor(
            model, split.table.lower, split.table.upper, config.e_ref, seeds,
            incumbent_design, incumbent_quanta, device,
        ))
        histories.append(history)
        scores.append(best_score)
    ensemble = SeedDeltaEnsemblePredictor(members)
    ensemble.history = histories
    ensemble.best_score = float(np.mean(scores))
    return ensemble


def _pack_delta(split, indices, seeds, incumbent_design, incumbent_quanta, e_ref):
    indices = np.asarray(indices, dtype=int)
    seeds = np.asarray(seeds, dtype=int)
    incumbent_quanta = np.asarray(incumbent_quanta, dtype=np.float64)
    if split.table.quanta.shape[1] != len(seeds):
        raise ValueError("stored seed columns do not match the supplied seed panel")
    incumbent_total = np.sum(incumbent_quanta, axis=-1)
    noise = np.vstack([path_frame_noise_features(item) for item in seeds]).astype(np.float32)
    candidate_rows = []
    incumbent_rows = []
    fields = []
    targets = []
    masks = []
    sample_weights = []
    incumbent_n = normalize_design(incumbent_design, split.table.lower, split.table.upper)
    span = np.maximum(split.table.upper - split.table.lower, 1e-8)
    for index in indices:
        total = np.sum(split.table.quanta[index], axis=-1)
        valid = split.table.valid[index] & np.isfinite(incumbent_total) & (incumbent_total > 0.0)
        slots = np.flatnonzero(valid & np.isfinite(total) & (total > 0.0))
        if not len(slots):
            continue
        candidate_n = normalize_design(split.table.design[index], split.table.lower, split.table.upper)
        distance = np.linalg.norm((split.table.design[index] - incumbent_design) / span)
        local_weight = 0.25 + np.exp(-0.5 * (distance / 0.20) ** 2)
        target = np.zeros(len(seeds), dtype=np.float32)
        target[slots] = np.log10(total[slots] / incumbent_total[slots]).astype(np.float32)
        mask = np.zeros(len(seeds), dtype=np.float32)
        mask[slots] = 1.0
        candidate_rows.append(candidate_n)
        incumbent_rows.append(incumbent_n)
        fields.append(field_features(split.table.sigma[index], e_ref))
        targets.append(target)
        masks.append(mask)
        sample_weights.append(local_weight)
    if not targets:
        raise ValueError("no valid paired seed targets")
    return (
        to_tensor(np.vstack(candidate_rows), dtype=torch.float32),
        to_tensor(np.vstack(incumbent_rows), dtype=torch.float32),
        to_tensor(np.vstack(fields), dtype=torch.float32),
        to_tensor(noise, dtype=torch.float32),
        to_tensor(np.vstack(targets), dtype=torch.float32),
        to_tensor(np.vstack(masks), dtype=torch.float32),
        np.asarray(sample_weights, dtype=np.float64),
    )


def _delta_loader(pack, batch_size, seed):
    candidate, incumbent, field, noise, target, mask, weights = pack
    generator = torch.Generator().manual_seed(int(seed))
    sampler = WeightedRandomSampler(
        to_tensor(weights, dtype=torch.float64), len(weights), replacement=True, generator=generator,
    )
    return DataLoader(
        TensorDataset(candidate, incumbent, field, target, mask),
        batch_size=min(int(batch_size), len(weights)), sampler=sampler,
    ), noise


def _delta_score(model, pack, device):
    candidate, incumbent, field, noise, target, mask, _weights = pack
    model.eval()
    values = []
    with torch.no_grad():
        loader = DataLoader(
            TensorDataset(candidate, incumbent, field, target, mask),
            batch_size=min(1024, len(candidate)),
        )
        noise = noise.to(device)
        for candidate_batch, incumbent_batch, field_batch, target_batch, mask_batch in loader:
            pred = model(
                candidate_batch.to(device), incumbent_batch.to(device), field_batch.to(device), noise,
            )
            target_batch = target_batch.to(device)
            mask_batch = mask_batch.to(device)
            per_seed = F.smooth_l1_loss(pred, target_batch, beta=0.2, reduction="none")
            values.append(float(((per_seed * mask_batch).sum() / mask_batch.sum().clamp_min(1)).cpu()))
    return float(np.mean(values))
