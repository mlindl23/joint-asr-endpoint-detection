import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import yaml
import argparse
import logging
import json
import numpy as np
import math
import sys
import types
from omegaconf import OmegaConf

from espnet_model_zoo.downloader import ModelDownloader
from espnet2.tasks.asr import ASRTask
from espnet2.text.build_tokenizer import build_tokenizer
from espnet2.text.token_id_converter import TokenIDConverter


def move_to_device(obj, device):
    """Recursively move tensors in nested containers to the requested device."""
    if torch.is_tensor(obj):
        return obj.to(device)
    elif isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(x, device) for x in obj)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    return obj


class ConcatenatedAudioDataset(Dataset):
    def __init__(self, manifest_path, tokenizer, sample_rate=16000):
        self.data = []
        with open(manifest_path, "r", encoding="utf-8") as f:
            for line in f:
                self.data.append(json.loads(line))
        self.tokenizer = tokenizer
        self.sample_rate = sample_rate

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        audio_path = item["audio_filepath"]

        speech, sr = sf.read(audio_path)
        if sr != self.sample_rate:
            import librosa

            speech = librosa.resample(speech, orig_sr=sr, target_sr=self.sample_rate)

        speech = torch.tensor(speech, dtype=torch.float32)

        # Add low-level noise to avoid numerical issues with exact silence.
        speech += torch.randn_like(speech) * 1e-5

        boundaries = item.get("boundaries", [])
        silence_durations = item.get("silence_durations", [])
        texts = item.get("texts", [])

        return speech, boundaries, silence_durations, texts

    @staticmethod
    def collate_fn(batch):
        speech_list = [b[0] for b in batch]
        boundaries_list = [b[1] for b in batch]
        silences_list = [b[2] for b in batch]
        texts_list = [b[3] for b in batch]

        speech_lengths = torch.tensor([len(s) for s in speech_list], dtype=torch.long)
        speech_pad = torch.nn.utils.rnn.pad_sequence(speech_list, batch_first=True)

        return speech_pad, speech_lengths, boundaries_list, silences_list, texts_list


class ContextAwareESPnetModel(pl.LightningModule):
    def __init__(self, cfg, trainer=None):
        super().__init__()
        self.cfg = cfg
        self.save_hyperparameters(cfg)

        logging.info(f"Downloading/Loading ESPnet model: {cfg.base_model_name}")
        d = ModelDownloader()
        model_data = d.download_and_unpack(cfg.base_model_name)

        with open(model_data["asr_train_config"], "r", encoding="utf-8") as f:
            asr_config = yaml.safe_load(f)

        # Replace training-time resource paths with paths from the downloaded model.
        if "asr_stats_file" in model_data and "normalize_conf" in asr_config:
            asr_config["normalize_conf"]["stats_file"] = model_data["asr_stats_file"]
            logging.info(f"Applied stats_file from: {model_data['asr_stats_file']}")

        if "bpemodel_file" in model_data:
            asr_config["bpemodel"] = model_data["bpemodel_file"]

        if "token_list" not in asr_config and "token_list_file" in model_data:
            with open(model_data["token_list_file"], "r", encoding="utf-8") as f:
                asr_config["token_list"] = [line.strip() for line in f]

        if "model_conf" in asr_config and "transducer_conf" in asr_config["model_conf"]:
            del asr_config["model_conf"]["transducer_conf"]

        # Provide a torchaudio-backed substitute for the optional RNNT loss dependency.
        if "warprnnt_pytorch" not in sys.modules:
            try:
                import torchaudio

                class SafeRNNTLoss(torchaudio.transforms.RNNTLoss):
                    def __init__(self, blank=0, reduction="mean", **kwargs):
                        super().__init__(blank=blank, reduction=reduction)

                dummy_warp = types.ModuleType("warprnnt_pytorch")
                dummy_warp.RNNTLoss = SafeRNNTLoss
                sys.modules["warprnnt_pytorch"] = dummy_warp
            except ImportError:
                pass

        args = argparse.Namespace(**asr_config)
        if hasattr(args, "distributed"):
            args.distributed = False

        token_type = asr_config.get("token_type", "bpe")
        bpemodel = asr_config.get("bpemodel", None)
        if token_type == "bpe" and bpemodel:
            self.tokenizer = build_tokenizer(token_type=token_type, bpemodel=bpemodel)
        else:
            self.tokenizer = build_tokenizer(token_type=token_type)

        self.model = ASRTask.build_model(args)


        self.converter = TokenIDConverter(
            token_list=args.token_list,
            unk_symbol=getattr(args, "unk_symbol", "<unk>"),
        )

        state_dict = torch.load(model_data["asr_model_file"], map_location="cpu")
        self.model.load_state_dict(state_dict, strict=False)

        # Move decoder state tensors to the decoder device after initialization.
        if hasattr(self.model.decoder, "init_state"):
            logging.info("Patching decoder.init_state to ensure GPU compatibility...")
            self.model.decoder._original_init_state = self.model.decoder.init_state

            def patched_init_state(batch_size):
                cpu_state = self.model.decoder._original_init_state(batch_size)
                try:
                    current_device = next(self.model.decoder.parameters()).device
                except StopIteration:
                    current_device = torch.device("cpu")
                return move_to_device(cpu_state, current_device)

            self.model.decoder.init_state = patched_init_state

        if hasattr(self.model, "blank_id"):
            self.blank_idx = self.model.blank_id
        elif hasattr(self.tokenizer, "blank_id"):
            self.blank_idx = self.tokenizer.blank_id
        else:
            self.blank_idx = 0

        encoder_dim = self.model.encoder.output_size()

        self.endpoint_head = nn.Sequential(
            nn.Linear(encoder_dim, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

        if not hasattr(self.cfg, "audio"):
            self.cfg.audio = OmegaConf.create({"sample_rate": 16000})
        self.sample_rate = self.cfg.audio.sample_rate
        self.ctc_weight = self.cfg.get("ctc_weight", 0.3)
        self.MIN_SEGMENT_SAMPLES = 4000  # Equivalent to 0.25 seconds at 16 kHz.

    def _get_dummy_loss(self):
        """Return a zero loss connected to model parameters for backpropagation."""
        p = next(self.parameters())
        return p.sum() * 0.0

    def forward_batch(self, audio_batch, text_batch, audio_lens=None, batch_idx=None):
        """Compute hybrid ASR loss and framewise endpoint logits from a padded audio batch."""
        if audio_batch.dim() == 1:
            audio_batch = audio_batch.unsqueeze(0)

        audio_batch = audio_batch.to(self.device)

        # Add noise to padded regions as well to avoid exact-silence features.
        audio_batch = audio_batch + torch.randn_like(audio_batch) * 1e-5

        if audio_lens is None:
            # Without lengths, treat every sample as unpadded.
            audio_lens = torch.tensor(
                [audio_batch.size(1)] * audio_batch.size(0), device=self.device
            )
        else:
            audio_lens = audio_lens.to(self.device)

        feats, feats_lens = self.model.frontend(audio_batch, audio_lens)
        if hasattr(self.model, "normalize") and self.model.normalize is not None:
            feats, feats_lens = self.model.normalize(feats, feats_lens)

        enc_out, enc_out_lens, _ = self.model.encoder(feats, feats_lens)

        text_tensor_list = []
        for text in text_batch:
            tokens = self.tokenizer.text2tokens(text)
            token_ids = self.converter.tokens2ids(tokens)
            text_tensor_list.append(torch.tensor(token_ids, dtype=torch.long))

        text_tensor = torch.nn.utils.rnn.pad_sequence(
            text_tensor_list, batch_first=True, padding_value=0
        ).to(self.device)
        text_lens = torch.tensor([len(t) for t in text_tensor_list], device=self.device)

        if hasattr(self.model, "ctc") and self.model.ctc is not None:
            loss_ctc = self.model.ctc(enc_out, enc_out_lens, text_tensor, text_lens)
            if loss_ctc.dim() > 0:
                loss_ctc = loss_ctc.mean()
            if not torch.isfinite(loss_ctc):
                loss_ctc = self._get_dummy_loss()
        else:
            loss_ctc = self._get_dummy_loss()

        result = self.model._calc_att_loss(
            enc_out, enc_out_lens, text_tensor, text_lens
        )

        loss_att = result[0]

        batch_size = enc_out.size(0)
        loss_att = loss_att / batch_size

        if batch_idx == 0 and self.training:
            print(f"[DEBUG] Raw loss_att (sum): {loss_att * batch_size}")
            print(f"[DEBUG] Batch size: {batch_size}")
            print(f"[DEBUG] Normalized loss_att (mean): {loss_att}")

        if not torch.isfinite(loss_att):
            loss_att = self._get_dummy_loss()

        loss_hybrid = self.ctc_weight * loss_ctc + (1 - self.ctc_weight) * loss_att

        endpoint_logits = self.endpoint_head(enc_out).squeeze(-1)  

        return loss_hybrid, loss_ctc, loss_att, endpoint_logits, enc_out_lens

    def decode_hybrid(self, audio, beam_size=1):
        """Decode a single audio sample with CTC greedy decoding."""
        self.eval()
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)

        audio = audio.to(self.device)
        audio_lens = torch.tensor([audio.size(1)], device=self.device)

        feats, feats_lens = self.model.frontend(audio, audio_lens)
        if hasattr(self.model, "normalize") and self.model.normalize is not None:
            feats, feats_lens = self.model.normalize(feats, feats_lens)

        # Skip inputs too short for encoder subsampling.
        if feats.size(1) < 10:
            logging.debug(f"Feats too short for decoding: {feats.size(1)} frames")
            return ""

        enc_out, enc_out_lens, _ = self.model.encoder(feats, feats_lens)

        ctc_probs = self.model.ctc.log_softmax(enc_out)
        topk_ids = ctc_probs.argmax(dim=-1)[0]

        if torch.all(topk_ids == self.blank_idx):
            max_probs = ctc_probs.max(dim=-1)[0]
            logging.warning(
                f"Model predicted ALL BLANKS. (Avg confidence: {max_probs.mean().item():.4f}). Checkpoint might be corrupted."
            )

        hyp_ids = [x.item() for x in topk_ids]

        decoded_ids = []
        prev_id = -1
        for t_id in hyp_ids:
            if t_id != self.blank_idx and t_id != prev_id:
                decoded_ids.append(t_id)
            prev_id = t_id

        hyp_tokens = self.converter.ids2tokens(decoded_ids)
        hyp_text = self.tokenizer.tokens2text(hyp_tokens)

        return hyp_text

    def _shared_step(self, batch, batch_idx):
        speech, speech_lengths, boundaries_list, silences_list, texts_list = batch

        # Train on concatenated audio so endpoint targets include inter-utterance transitions.

        batch_texts = []
        for texts in texts_list:
            batch_texts.append(" ".join(texts))

        loss_hybrid, loss_ctc, loss_att, endpoint_logits, enc_lens = self.forward_batch(
            speech, batch_texts, speech_lengths, batch_idx=batch_idx
        )

        if not torch.isfinite(loss_hybrid):
            logging.warning(
                f"Batch {batch_idx}: Hybrid loss is {loss_hybrid.item()}. Skipping batch."
            )
            return None

        endpoint_losses = []
        for i in range(endpoint_logits.size(0)):
            enc_T = enc_lens[i].item()
            audio_T = speech_lengths[i].item()

            if enc_T <= 0 or audio_T <= 0:
                continue

            frame_ratio = enc_T / audio_T

            endpoint_target = torch.zeros(enc_T, device=self.device)

            boundaries = boundaries_list[i]
            for _, end_sec in boundaries:
                end_sample = int(end_sec * self.sample_rate)
                frame_idx = int(end_sample * frame_ratio)

                # Ramp up targets over the frames leading into each reference endpoint.
                if frame_idx < enc_T:
                    if frame_idx >= 2:
                        endpoint_target[frame_idx - 2] = 0.3
                        endpoint_target[frame_idx - 1] = 0.6
                        endpoint_target[frame_idx] = 1.0
                    elif frame_idx >= 1:
                        endpoint_target[frame_idx - 1] = 0.6
                        endpoint_target[frame_idx] = 1.0
                    else:
                        endpoint_target[frame_idx] = 1.0

            # Upweight positive targets to counter sparse endpoint labels.
            loss_ep = F.binary_cross_entropy_with_logits(
                endpoint_logits[i, :enc_T],
                endpoint_target,
                pos_weight=torch.tensor(
                    20.0, device=self.device
                ),  
            )
            endpoint_losses.append(loss_ep)

        if len(endpoint_losses) > 0:
            endpoint_loss = torch.stack(endpoint_losses).mean()
        else:
            endpoint_loss = torch.tensor(0.0, device=self.device)

        if not torch.isfinite(endpoint_loss):
            logging.warning(
                f"Batch {batch_idx}: Endpoint loss is {endpoint_loss.item()}. Skipping batch."
            )
            return None

        total_loss = loss_hybrid + 0.4 * endpoint_loss

        if not torch.isfinite(total_loss):
            logging.warning(
                f"Batch {batch_idx}: Total loss is {total_loss.item()}. Skipping batch."
            )
            return None

        batch_size = len(speech)
        prefix = "loss" if self.training else "val"
        self.log(f"{prefix}/hybrid", loss_hybrid, prog_bar=True, batch_size=batch_size)
        self.log(f"{prefix}/ctc", loss_ctc, prog_bar=False, batch_size=batch_size)
        self.log(f"{prefix}/att", loss_att, prog_bar=False, batch_size=batch_size)
        self.log(
            f"{prefix}/endpoint", endpoint_loss, prog_bar=True, batch_size=batch_size
        )
        self.log(f"{prefix}/total", total_loss, prog_bar=True, batch_size=batch_size)

        if prefix == "val":
            self.log("val_loss", total_loss, prog_bar=False, batch_size=batch_size)

        return total_loss

    def decode_with_endpoint(self, audio, endpoint_threshold=0.5):
        """Encode the full audio offline and split CTC output at endpoint threshold crossings."""
        self.eval()
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)

        audio = audio.to(self.device)
        audio_lens = torch.tensor([audio.size(1)], device=self.device)

        feats, feats_lens = self.model.frontend(audio, audio_lens)
        if hasattr(self.model, "normalize") and self.model.normalize is not None:
            feats, feats_lens = self.model.normalize(feats, feats_lens)

        enc_out, enc_out_lens, _ = self.model.encoder(feats, feats_lens)

        endpoint_logits = self.endpoint_head(enc_out).squeeze(-1)  
        endpoint_probs = torch.sigmoid(endpoint_logits)[0]  

        endpoint_probs_np = endpoint_probs.detach().cpu().numpy()

        max_prob = endpoint_probs_np.max()
        logging.info(
            f"[Endpoint Debug] Max Prob: {max_prob:.4f} (Threshold: {endpoint_threshold})"
        )

        ctc_probs = self.model.ctc.log_softmax(enc_out)[0]  
        topk_ids = ctc_probs.argmax(dim=-1)  

        T = enc_out_lens[0].item()
        decoded_segments = []

        current_start = 0
        in_endpoint = False  # Prevent repeated triggers while the probability stays above the threshold.

        duration_sec = audio.size(1) / self.sample_rate
        frame_rate = T / duration_sec if duration_sec > 0 else 0

        for t in range(T):
            prob = float(endpoint_probs_np[t])

            if prob > endpoint_threshold and not in_endpoint:
                in_endpoint = True

                segment_ids = topk_ids[current_start : t + 1]

                hyp_ids = []
                prev_id = -1
                for tid in segment_ids:
                    tid = tid.item()
                    if tid != self.blank_idx and tid != prev_id:
                        hyp_ids.append(tid)
                    prev_id = tid

                text = self.tokenizer.tokens2text(self.converter.ids2tokens(hyp_ids))

                if text.strip():
                    end_time = (t + 1) / frame_rate if frame_rate > 0 else 0
                    decoded_segments.append(
                        {"text": text, "end_time": end_time, "endpoint_score": prob}
                    )

                current_start = t + 1

            elif prob < endpoint_threshold:
                in_endpoint = False

        # Decode any audio remaining after the last detected endpoint.
        if current_start < T:
            segment_ids = topk_ids[current_start:]
            hyp_ids = []
            prev_id = -1
            for tid in segment_ids:
                tid = tid.item()
                if tid != self.blank_idx and tid != prev_id:
                    hyp_ids.append(tid)
                prev_id = tid

            text = self.tokenizer.tokens2text(self.converter.ids2tokens(hyp_ids))
            if text.strip():
                end_time = T / frame_rate if frame_rate > 0 else 0
                decoded_segments.append(
                    {"text": text, "end_time": end_time, "endpoint_score": 0.0}
                )

        return decoded_segments

    def validation_step(self, batch, batch_idx):
        loss = self._shared_step(batch, batch_idx)

        if batch_idx == 0:
            log_prefix = (
                "Sanity Check"
                if self.trainer.sanity_checking
                else f"Val Epoch {self.current_epoch}"
            )
            speech, _, boundaries_list, _, texts_list = batch
            hyp_text = self.decode_hybrid(speech[0])
            ref_text = " ".join(texts_list[0])
            logging.info(f"\n[{log_prefix}] Ref: {ref_text}")
            logging.info(f"[{log_prefix}] Hyp: {hyp_text}")

            try:
                segments = self.decode_with_endpoint(speech[0], endpoint_threshold=0.5)

                delays = []
                diffs = []
                gt_boundaries = boundaries_list[0]

                for seg in segments:
                    pred_end = seg["end_time"]
                    closest_diff = float("inf")
                    for _, gt_end in gt_boundaries:
                        diff = pred_end - gt_end
                        if abs(diff) < abs(closest_diff):
                            closest_diff = diff

                    # Include only predictions within the monitoring tolerance of a reference boundary.
                    if abs(closest_diff) < 2.0:
                        diff_ms = closest_diff * 1000
                        diffs.append(diff_ms)
                        delays.append(max(0, diff_ms))

                if delays:
                    avg_delay = sum(delays) / len(delays)
                    logging.info(
                        f"[{log_prefix}] Latency (Avg Delay): {avg_delay:.1f}ms"
                    )
                    details = ", ".join([f"{d:.0f}ms" for d in diffs[:5]])
                    logging.info(f"[{log_prefix}] Latency Diff Samples: {details}...")

                seg_hyp = " ".join([s["text"] for s in segments])
                logging.info(f"[{log_prefix}] Seg-Hyp: {seg_hyp}\n")

            except Exception as e:
                logging.warning(f"[{log_prefix}] Failed to monitor latency: {e}\n")

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, batch_idx)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.cfg.optim.lr,
            betas=self.cfg.optim.get("betas", [0.9, 0.999]),
            weight_decay=self.cfg.optim.weight_decay,
        )
        total_steps = self.trainer.estimated_stepping_batches
        sched_cfg = self.cfg.optim.get("sched", {})
        warmup_ratio = sched_cfg.get("warmup_ratio", 0.08)
        min_lr = sched_cfg.get("min_lr", 0.0)
        warmup_steps = int(total_steps * warmup_ratio)

        def lr_lambda(current_step):
            if current_step < warmup_steps:
                return float(current_step) / float(max(1, warmup_steps))
            progress = float(current_step - warmup_steps) / float(
                max(1, total_steps - warmup_steps)
            )
            progress = min(1.0, progress)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            min_lr_ratio = min_lr / self.cfg.optim.lr
            return max(min_lr_ratio, cosine_decay)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def train_dataloader(self):
        sample_rate = self.cfg.get("audio", {}).get("sample_rate", 16000)
        ds = ConcatenatedAudioDataset(
            self.cfg.train_ds.manifest_filepath, self.tokenizer, sample_rate=sample_rate
        )
        return DataLoader(
            ds,
            batch_size=self.cfg.train_ds.batch_size,
            collate_fn=ConcatenatedAudioDataset.collate_fn,
            num_workers=self.cfg.train_ds.num_workers,
            shuffle=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        sample_rate = self.cfg.get("audio", {}).get("sample_rate", 16000)
        ds = ConcatenatedAudioDataset(
            self.cfg.validation_ds.manifest_filepath,
            self.tokenizer,
            sample_rate=sample_rate,
        )
        return DataLoader(
            ds,
            batch_size=self.cfg.validation_ds.batch_size,
            collate_fn=ConcatenatedAudioDataset.collate_fn,
            num_workers=self.cfg.validation_ds.num_workers,
            shuffle=False,
            pin_memory=True,
        )
