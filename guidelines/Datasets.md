# Steps to add a new dataset to the pipeline

## Create a dataset class inheriting from `BaseTrainDataset`
- Implement the `create_metadata` method.
- Initialize `self.metadata` by calling `self.create_metadata()`.

## Register the dataset
- At the bottom of the dataset class module, register the dataset using:

```python
register_dataset("dataset_name", DatasetClassName)
```

## Add required paths
- Add the necessary paths for your dataset in `AASIST3.1/configs/paths/def_paths.yaml`.

## Add the dataset to the data config
- Update `AASIST3.1/configs/data/data.yaml`:
  - Provide parameters such as codecs, augmentations, etc.
  - Reference the path keys you registered in `def_paths.yaml`.
  - If you added a new dataset, set `create_annots` to `True` at the bottom of the dataset's config. This will generate metadata for all new datasets. After generation completes, set `create_annots` back to `False`.
