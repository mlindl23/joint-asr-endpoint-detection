# Joint Speech Recognition and Endpoint Detection

This project trains a speech recognition model to identify utterance endings while transcribing English speech.
It explores the relationship between transcription accuracy and boundary timing when short pauses and background noise make segmentation difficult.
A pretrained ESPnet Conformer shares its acoustic encoder with an additional endpoint prediction head, producing transcript segments with estimated end times.

## Pipeline

1. **Prepare data:** Load LibriSpeech audio and transcripts, select a training subset, and retain the separate validation split.
2. **Build continuous examples:** Concatenate utterances with randomized pauses and background noise while preserving their transcripts and boundary times.
3. **Train jointly:** Optimize speech recognition and framewise endpoint prediction through a shared encoder.
4. **Decode and evaluate:** Split CTC predictions at endpoint threshold crossings, select a threshold on validation data, and evaluate it on a separate test manifest.

## Methodology

- **Data:** Concatenate LibriSpeech utterances with random pauses and background noise, retaining transcripts and boundary labels.
- **Model:** Share a pretrained Conformer encoder between speech recognition and a small endpoint prediction head.
- **Training:** Combine CTC and attention losses with weighted binary cross-entropy for endpoint detection.
- **Decoding:** Split at endpoint threshold crossings and transcribe each segment with CTC greedy decoding.
- **Evaluation:** Tune the threshold on validation data; report WER, nearest-boundary timing error, and segment-count shortfall.
- **Scope:** Process complete recordings offline; timing error does not measure live streaming response time.
