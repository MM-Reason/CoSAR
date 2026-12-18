"""Training objectives of Section 4.6 and of the retrained audio-visual baselines.

L_SFT   Eq. (sft): answer tokens given the prefix up to max(tau_q, tau_ev).
L_det   Eq. (det): onset BCE (mean over audio tokens plus mean over frames) and type cross-entropy on tokens inside
        annotated or inserted events. Means replace the sums of the paper so that w_d does not depend on clip length.
L_prior Eq. (priorloss), CouplingPrior.loss.
L_stop  BCE of the stop head toward 1[t >= T*].
Baselines: SyncRA-style within-video audio-visual contrastive loss, ACPO-style preference loss (DPO with the answers
of the sibling members of a group as rejected responses)."""
import torch
import torch.nn.functional as F

from ..models.prior import AUDIO, VISUAL


def sft_loss(model, hidden, targets, target_ids):
    logits = model.bb.logits(hidden[targets.to(hidden.device)]).float()
    return F.cross_entropy(logits, target_ids.to(logits.device)), logits


def det_loss(ev_logits, type_logits, modality, frame, onset, ctype, n_sound):
    dev = ev_logits.device
    modality, frame, onset, ctype = modality.to(dev), frame.to(dev), onset.to(dev), ctype.to(dev)
    la, lv = type_logits
    loss = ev_logits.new_zeros(())
    a = modality == AUDIO
    if a.any():
        loss = loss + F.binary_cross_entropy_with_logits(ev_logits[a], onset[a])
    v = modality == VISUAL
    if v.any():
        first = torch.zeros_like(v)
        uniq = torch.unique(frame[v])
        for f in uniq.tolist():
            first[torch.nonzero(frame == f)[0, 0]] = True
        loss = loss + F.binary_cross_entropy_with_logits(ev_logits[first], onset[first])
    ta = a & (ctype >= 0) & (ctype < n_sound)
    if ta.any():
        loss = loss + F.cross_entropy(la[ta].float(), ctype[ta])
    tv = v & (ctype >= n_sound)
    if tv.any():
        loss = loss + F.cross_entropy(lv[tv].float(), ctype[tv] - n_sound)
    return loss


def stop_loss(logit, target):
    return F.binary_cross_entropy_with_logits(logit, target)


def syncra_loss(hidden, modality, time, chunk_s=0.5, tau=0.1):
    """InfoNCE between the mean audio state and the mean visual state of each chunk of one clip; the other chunks of the
    same clip are the negatives (within-video contrast)."""
    dev = hidden.device
    modality, time = modality.to(dev), time.to(dev)
    cid = torch.floor(time / chunk_s).long()
    a, v = modality == AUDIO, modality == VISUAL
    common = sorted(set(cid[a].tolist()) & set(cid[v].tolist()))
    if len(common) < 2:
        return hidden.new_zeros(())
    za = torch.stack([hidden[a & (cid == c)].mean(0) for c in common]).float()
    zv = torch.stack([hidden[v & (cid == c)].mean(0) for c in common]).float()
    za, zv = F.normalize(za, dim=-1), F.normalize(zv, dim=-1)
    logits = za @ zv.T / tau
    y = torch.arange(len(common), device=dev)
    return 0.5 * (F.cross_entropy(logits, y) + F.cross_entropy(logits.T, y))


def dpo_loss(logp_chosen, logp_rejected, ref_chosen, ref_rejected, beta=0.1):
    """logp_*: summed log-probabilities of the chosen and rejected answers under the policy and the reference."""
    z = beta * ((logp_chosen - ref_chosen) - (logp_rejected - ref_rejected))
    return -F.logsigmoid(z).mean()
