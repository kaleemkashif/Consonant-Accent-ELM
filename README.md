# Consonant Accent ELM

Which English stop consonants carry information about accent in a particular speech corpus? This Python project trains a separate extreme learning machine for each of /p/, /b/, /t/, /d/, /k/ and /g/. It evaluates each phone on held-out speakers and compares it with an RBF support vector machine on the same folds.

## Research basis

Kashif and colleagues studied English consonants produced by native English and Gulf Arabic speakers. Their strongest reported ELM result was 88% for /t/. That figure belongs to the original experiment. [Original paper, ACM (2019)](https://doi.org/10.1145/3362125.3362130)

This independent implementation uses the reported 16 kHz sampling rate, 25 ms Hamming windows, 10 ms hop, 26 MFCCs and default hidden width of 600. It appends peak-relative log frame energy and first and second temporal differences. Mean and standard deviation pooling give 162 values per token. Implementation choices include 40 mel filters, softsign as an explicit interpretation of the paper’s softlim activation, and ridge regression for the ELM output weights. The comparison covers ELM and SVM; the paper also evaluated a DBN.

## Prepare recordings

Use mono or stereo PCM WAV files. Supply phoneme boundaries from a forced aligner or manual annotations. Each row describes one consonant token. Times are in seconds from the start of the recording. For a WAV already cropped to one consonant, leave both time fields blank. Give every speaker a stable identifier and obtain accent labels from your corpus metadata.

```csv
wav,phone,start,end,speaker,accent
audio/reader01.wav,t,1.420,1.490,reader01,Gulf-Arabic-accented
audio/reader02.wav,t,0.816,0.904,reader02,English-native
audio/reader03_t.wav,t,,,reader03,English-native
```

## Run

Use Python 3.10+ from the repository directory. Relative WAV paths resolve against the manifest directory.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python experiment.py evaluate tokens.csv --phone t --folds 5
python experiment.py train tokens.csv t-elm.npz --phone t
python experiment.py predict t-elm.npz recording.wav --start 1.42 --end 1.49
```

Evaluation stratifies speakers by accent. Each accent needs at least as many speakers with the selected phone as there are folds. Scaling and model fitting use training speakers in each fold. The output includes pooled out-of-fold token accuracy and per-accent precision, recall and F1. Use the same phone as the trained model during prediction. For six independent experiments:

```bash
for phone in p b t d k g; do
    python experiment.py evaluate tokens.csv --phone "$phone"
done
```

The repository ships source code. The original recordings, alignment files and trained weights are required separately to reproduce the original experiment.
