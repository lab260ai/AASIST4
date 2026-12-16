import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import save_file as safetensors_save_file


def _resolve_weights_file(output_dir: Path, suffix: str) -> Path:
    """Find merged weights file produced by accelerate in output_dir."""
    candidates = [
        p for p in output_dir.iterdir()
        if p.is_file() and p.suffix == suffix
    ]
    if not candidates:
        raise FileNotFoundError(
            f"No merged '{suffix}' file was created in: {output_dir}"
        )
    if len(candidates) > 1:
        names = ", ".join(p.name for p in candidates)
        raise RuntimeError(
            f"Expected exactly one merged '{suffix}' file, found: {names}"
        )
    return candidates[0]


def _load_state_dict_from_bin_shards(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    shards = sorted(checkpoint_dir.glob("pytorch_model_fsdp*.bin"))
    if not shards:
        raise FileNotFoundError(
            f"Didn't find pytorch_model_fsdp*.bin in: {checkpoint_dir}"
        )

    merged: dict[str, torch.Tensor] = {}
    for shard in shards:
        obj = torch.load(shard, map_location="cpu")
        if obj is None:
            continue

        if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
            obj = obj["state_dict"]

        if not isinstance(obj, dict):
            raise TypeError(f"{shard.name} contains {type(obj)}; expected dict/OrderedDict.")

        for k, v in obj.items():
            if v is None:
                continue
            if not torch.is_tensor(v):
                raise TypeError(f"{shard.name}[{k!r}] is {type(v)}; expected Tensor.")
            if k in merged:
                raise RuntimeError(f"Duplicate key {k!r} across shards (e.g. {shard.name}).")
            k = k.replace("_orig_mod.", "")
            merged[k] = v

    if not merged:
        raise RuntimeError(f"All shards were empty in: {checkpoint_dir}")
    return merged


def _load_state_dict(checkpoint_dir: Path) -> dict[str, torch.Tensor]:
    # New torch.distributed.checkpoint format (Accelerate's merge_fsdp_weights works).
    if (checkpoint_dir / ".metadata").exists():
        try:
            from accelerate.utils import merge_fsdp_weights
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError(
                "Found '.metadata' checkpoint format, but package 'accelerate' is not installed. "
                "Install it (`pip install accelerate`) or run script in your training environment."
            ) from e

        with TemporaryDirectory(prefix="fsdp_merge_") as tmp_dir:
            tmp_path = Path(tmp_dir)
            pt_tmp_out = tmp_path / "pt"
            pt_tmp_out.mkdir(parents=True, exist_ok=True)

            merge_fsdp_weights(
                checkpoint_dir=checkpoint_dir.as_posix(),
                output_path=pt_tmp_out.as_posix(),
                safe_serialization=False,
            )

            # Accelerate typically writes a single weights file in output_path
            merged_bin = _resolve_weights_file(pt_tmp_out, ".bin")
            obj = torch.load(merged_bin, map_location="cpu")
            if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
                obj = obj["state_dict"]
            if not isinstance(obj, dict):
                raise TypeError(f"Merged weights contain {type(obj)}; expected dict.")
            return obj

    # Legacy Accelerate/FSDP shards: pytorch_model_fsdp*.bin
    return _load_state_dict_from_bin_shards(checkpoint_dir)


def convert_fsdp_checkpoint(fsdp_checkpoint_dir: str) -> tuple[Path, Path]:
    """
    Convert an Accelerate/FSDP checkpoint directory to:
    - model.pt (PyTorch state_dict)
    - model.safetensors
    and save both into the same input directory.
    """
    checkpoint_dir = Path(fsdp_checkpoint_dir).expanduser().resolve()
    if not checkpoint_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_dir}")
    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {checkpoint_dir}")

    pt_output = checkpoint_dir / "model.pt"
    st_output = checkpoint_dir / "model.safetensors"

    state_dict = _load_state_dict(checkpoint_dir)
    # Always save CPU tensors (safetensors requires tensors, not storage views)
    state_dict = {k: v.detach().cpu() for k, v in state_dict.items()}

    torch.save(state_dict, pt_output.as_posix())
    safetensors_save_file(state_dict, st_output.as_posix())

    return pt_output, st_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert Accelerate/FSDP checkpoint folder into model.pt and "
            "model.safetensors inside the same folder."
        )
    )
    parser.add_argument(
        "fsdp_dir",
        type=str,
        help="Path to FSDP checkpoint directory (from accelerator.save_state).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pt_file, safetensors_file = convert_fsdp_checkpoint(args.fsdp_dir)
    print(f"Saved PyTorch weights: {pt_file}")
    print(f"Saved safetensors weights: {safetensors_file}")


if __name__ == "__main__":
    main()
