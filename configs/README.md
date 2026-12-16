# Configuration System

This project uses Hydra for configuration management. The configuration files are located in the `configs` directory.

## Structure

- `configs.yaml`: Main configuration file that includes all other configurations
- `paths.yaml`: Base paths configuration
- `data/data.yaml`: Dataset configuration
- `model/`: Model configurations
- `loss/`: Loss function configurations
- `train/`: Training configurations
- `val/`: Validation configurations
- `augmentations/`: Augmentation configurations

## Path Configuration

The `paths.yaml` file defines all paths that are used throughout the project. This allows you to define paths in a single place and reuse them in other configuration files.

### Path Structure

The path configuration is structured hierarchically:

```yaml
# Base paths
datasets_root: /path/to/datasets
metadata_root: /path/to/metadatas

# Dataset-specific paths
datasets:
  asvspoof:
    base: ${datasets_root}/asvspoof
    2019:
      la:
        train:
          root: ${datasets.asvspoof.base}/asvspoof2019/LA/ASVspoof2019_LA_train/flac
          meta: ${datasets.asvspoof.base}/asvspoof2019/LA/ASVspoof2019_LA_cm_protocols/ASVspoof2019.LA.cm.train.trn.txt
```

This hierarchical structure makes it easy to organize and reference paths throughout the configuration.

### Environment Variables

You can override the base paths using environment variables:

- `DATASETS_ROOT`: Root directory for all datasets
- `METADATA_ROOT`: Root directory for metadata files
- `CHECKPOINTS_ROOT`: Root directory for model checkpoints
- `LOGS_ROOT`: Root directory for logs

### Using Path Variables

In other configuration files, you can use the path variables like this:

```yaml
root_dir: ${paths.datasets.asvspoof.5.train.root}
meta_path: ${paths.datasets.asvspoof.5.train.meta}
annot: ${paths.metadata_root}/asvspoof5_train.csv
```

## Running with Custom Paths

You can run the training script with custom paths:

```bash
# Set environment variables
export DATASETS_ROOT=/path/to/your/datasets
export METADATA_ROOT=/path/to/your/metadatas

# Run the training script
python train.py
```

Or override them directly in the command line:

```bash
python train.py paths.datasets_root=/path/to/your/datasets
```
