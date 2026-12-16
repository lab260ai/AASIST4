from pathlib import Path
import os
import shutil
from hydra.core.hydra_config import HydraConfig
from loguru import logger
from tqdm import tqdm


def copy_configs_to_output(project_root):
    """
    Copies the 'configs' directory from the project root to the current Hydra output directory.

    Args:
        project_root (str): Path to the project root directory containing the 'configs' folder.
    """
    try:
        hydra_cfg = HydraConfig.get()
        output_dir = hydra_cfg.runtime.output_dir

        configs_src = os.path.join(project_root, "configs")
        configs_dst = os.path.join(output_dir, "configs")

        if os.path.exists(configs_src):
            shutil.copytree(configs_src, configs_dst, dirs_exist_ok=True)
            logger.info(f"Copied configs to {configs_dst}")
    except Exception as e:
        logger.warning(f"Failed to copy configs: {e}")


def get_all_file_paths(root_dir, file_ext=None):
    """
    Recursively finds all files within a given root directory, optionally filtering by extension.
    Handles directory paths with multiple intermediate directories.

    Args:
        root_dir (str): The root directory path to start the search from.
        file_ext (str, optional): The file extension to filter by (e.g., ".txt", ".wav").
                        If None, all file types are returned.

    Returns:
        list: A list of strings, where each string is a full file path.
             Returns an empty list if no files are found or an error occurs.
              Prints informative error messages.
    """
    all_file_paths = []
    root_path = Path(root_dir)
    if not isinstance(file_ext, list):
        file_ext = [file_ext]

    if not root_path.exists():
        return all_file_paths  # return empty list

    if not root_path.is_dir():
        return all_file_paths  # return empty list

    try:
        for file_path in tqdm(root_path.rglob("*")):
            if file_path.is_file():
                if file_ext is None or file_path.suffix.lower() in file_ext:
                    all_file_paths.append(str(file_path))
    except OSError as e:
        raise e

    return all_file_paths
