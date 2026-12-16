# Installation Guide

## Install Conda Environment

Install the conda environment from `environment.yml`:

```bash
conda env create -f environment.yml
```

Activate the environment:

```bash
conda activate aasist3
```

## Setup Fairseq

Run the following commands from the `df_models` directory:

```bash
cd models/AASIST3.1/df_models

# Create shared directory
mkdir -p shared_fairseq
cd shared_fairseq

# Clone fairseq at the correct commit
git clone https://github.com/facebookresearch/fairseq.git
cd fairseq
git checkout a54021305d6b3c4c5959ac9395135f63202db8f1

# Install as editable package
pip install --editable ./
```

# Models

## SLS for ASVspoof 2021 DF

- **Repo:** [github.com/QiShanZhang/SLSforASVspoof-2021-DF](https://github.com/QiShanZhang/SLSforASVspoof-2021-DF)
- **Weights:** [Google Drive](https://drive.google.com/drive/folders/13vw_AX1jHdYndRu1edlgpdNJpCX8OnrH)

## SSL Anti-spoofing

- **Repo:** [github.com/TakHemlata/SSL_Anti-spoofing](https://github.com/TakHemlata/SSL_Anti-spoofing)
- **Weights:** [Google Drive](https://drive.google.com/drive/folders/1c4ywztEVlYVijfwbGLl9OEa1SNtFKppB)

## TCM Add

- **Repo:** [github.com/ductuantruong/tcm_add](https://github.com/ductuantruong/tcm_add)
- **Weights:** [SharePoint](https://entuedu-my.sharepoint.com/personal/truongdu001_e_ntu_edu_sg/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ftruongdu001%5Fe%5Fntu%5Fedu%5Fsg%2FDocuments%2Fmodel%5Fcheckpoints%2Finterspeech24%5Ftcm&ga=1)

## Wav2Vec2 XLS-R 1B DeepFake (AI4TRUST)

- **Repo:** [huggingface.co/DavidCombei/wav2vec2-xls-r-1b-DeepFake-AI4TRUST](https://huggingface.co/DavidCombei/wav2vec2-xls-r-1b-DeepFake-AI4TRUST)

## Wav2Vec2 XLS-R 300M DeepFake V1

- **Repo:** [huggingface.co/DavidCombei/wav2vec2-xls-r-300m-deepfake-V1](https://huggingface.co/DavidCombei/wav2vec2-xls-r-300m-deepfake-V1)

## ResCapsulesGuard and Res2TCNGuard

- **Repo:** [github.com/mtuciru/SafeSpeak-2024](https://github.com/mtuciru/SafeSpeak-2024/tree/main/)

## Nes2Net

- **Repo:** [github.com/Liu-Tianchi/Nes2Net](https://github.com/Liu-Tianchi/Nes2Net)
- **Weights:** [Google Drive](https://drive.google.com/file/d/1pSWexWq21iglI1P-qmISZKGb9Qsx0uzG/view)

## AASIST3

- **Repo:** [huggingface.co/MTUCI/AASIST3](https://huggingface.co/MTUCI/AASIST3)

# Metrics Computation

TODO...