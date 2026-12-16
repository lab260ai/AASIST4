import torch
import numpy as np
from tqdm import tqdm
from utils.metrics import compute_eer, calculate_CLLR, compute_mindcf


def _parse_batch(batch):
    """Extract audio, label, and path index from batch."""
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            return batch[0], batch[1], None
        elif len(batch) == 3:
            return batch[0], batch[1], batch[2]
        raise ValueError(f"Unexpected batch size: {len(batch)}")

    if isinstance(batch, dict):
        audio = batch.get("audio") or batch.get("waveform") or batch.get("x")
        label = batch.get("label") or batch.get("y")
        path_idx = batch.get("audio_path_idx") or batch.get("path_idx")
        if audio is None or label is None:
            raise ValueError("Dict batch must contain audio and label.")
        return audio, label, path_idx

    raise ValueError(f"Unexpected batch type: {type(batch)}")


def _gather_indices(indices, accelerator):
    """Gather integer indices across processes."""
    if indices is None:
        return None

    # Convert to tensor
    if isinstance(indices, torch.Tensor):
        idx_tensor = indices.clone().detach().long()
    elif isinstance(indices, (int, np.integer)):
        idx_tensor = torch.tensor([int(indices)], dtype=torch.long)
    elif isinstance(indices, np.ndarray):
        idx_tensor = torch.from_numpy(indices).long()
    else:
        idx_tensor = torch.tensor([int(i) for i in indices], dtype=torch.long)

    gathered = accelerator.gather_for_metrics(idx_tensor.to(accelerator.device))
    return gathered.cpu().numpy().tolist()


@torch.inference_mode()
def produce_evaluation_file(
    data_loader,
    model,
    accelerator,
    window_slicing: bool = False,
    return_details: bool = False,
    path_mapping: dict = None,
    strict: bool = False,
):
    """
    Perform evaluation on a given model and data loader.

    Args:
        data_loader: DataLoader containing evaluation data
        model: Model to evaluate
        accelerator: Accelerator for distributed training
        window_slicing: Whether to use window slicing technique
        return_details: Whether to return audio paths and spoof scores
        path_mapping: Dictionary mapping index -> path for converting indices to paths

    Returns:
        If return_details is False:
            tuple: (score_bonafide_list, label_list)
        If return_details is True:
            tuple: (score_bonafide_list, label_list, audio_path_list, score_spoof_list)
    """
    model.eval()
    labels, scores_bonafide = [], []
    path_indices, scores_spoof = [], []

    for batch in tqdm(data_loader):
        try:
            with torch.no_grad():

                audio, label, path_idx = _parse_batch(batch)

                if hasattr(model.module.ssl_encoder, 'extract_feats'):
                    audio = model.module.ssl_encoder.extract_feats(audio)
                # Forward pass
                if window_slicing:
                    batch_out = model(audio.squeeze(0))
                    score_bonafide = batch_out[:, 1].mean().unsqueeze(0)
                    score_spoof = batch_out[:, 0].mean().unsqueeze(0)
                    gathered = accelerator.gather_for_metrics(
                        (score_bonafide, score_spoof, label.clone().detach())
                    )
                    score_bonafide, score_spoof, label = gathered
                else:
                    batch_out = model(audio)
                    batch_out, label = accelerator.gather_for_metrics(
                        (batch_out.clone().detach(), label.clone().detach())
                    )
                    score_bonafide = batch_out[:, 1]
                    score_spoof = batch_out[:, 0]

                # Extract numpy arrays
                batch_scores_bonafide = score_bonafide.cpu().numpy().ravel()
                labels.extend(label.cpu().numpy().tolist())
                scores_bonafide.extend(batch_scores_bonafide.tolist())

                if return_details:
                    batch_scores_spoof = score_spoof.cpu().numpy().ravel()
                    scores_spoof.extend(batch_scores_spoof.tolist())

                    # Gather path indices
                    gathered_indices = _gather_indices(path_idx, accelerator)
                    batch_size = len(batch_scores_bonafide)
                    if gathered_indices:
                        if len(gathered_indices) != batch_size:
                            print(f"Warning: indices ({len(gathered_indices)}) != scores ({batch_size})")
                        path_indices.extend(gathered_indices)
                    else:
                        path_indices.extend([None] * batch_size)

        except Exception as e:
            if strict:
                raise
            print(e)
            continue

    if not return_details:
        return scores_bonafide, labels

    # Convert indices to paths
    if path_mapping:
        paths = [path_mapping.get(idx) if idx is not None else None for idx in path_indices]
    else:
        paths = path_indices

    return scores_bonafide, labels, paths, scores_spoof


def calculate_minDCF_EER_CLLR(score_list, label_list):
    """
    Calculate evaluation metrics from scores and labels.

    Args:
        score_list: List of model scores
        label_list: List of true labels

    Returns:
        tuple: minDCF, EER, and CLLR metrics
    """
    Pspoof = 0.05
    dcf_cost_model = {
        'Pspoof': Pspoof,
        'Cmiss': 1,
        'Cfa': 10,
    }

    score_list, label_list = np.array(score_list).astype(np.float64), np.array(label_list)

    # Extract bona fide (real human) and spoof scores from the CM scores
    bona_cm = score_list[label_list == 1]
    spoof_cm = score_list[label_list == 0]

    # EERs of the standalone systems and fix ASV operating point to EER threshold
    eer_cm, frr, far, thresholds = compute_eer(bona_cm, spoof_cm)
    cllr_cm = calculate_CLLR(bona_cm, spoof_cm)
    minDCF_cm, _ = compute_mindcf(frr, far, thresholds, Pspoof, dcf_cost_model['Cmiss'], dcf_cost_model['Cfa'])

    return minDCF_cm, eer_cm * 100, cllr_cm
