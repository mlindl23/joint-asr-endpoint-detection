import gradio as gr
import yt_dlp
import torch
import librosa
import os
import sys
import time
from pathlib import Path
import functools

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root / "src"))
from models import ContextAwareESPnetModel

TEST_CKPT_PATH = "checkpoints/fastconformer_gigaspeech/2026-02-03_03-19-57/epoch=10-val_loss=5.7141.ckpt"
  

@functools.lru_cache(maxsize=1)
def load_model(path):
    model = ContextAwareESPnetModel.load_from_checkpoint(path, map_location="cpu", weights_only=False, strict=False)
    model.eval(); model.freeze()
    return model

def decode_stream_generator(model, audio, threshold=0.35):
    device = torch.device("cpu")
    if audio.abs().max() > 0: audio = audio / audio.abs().max() 
    audio = audio.detach().clone().to(device).unsqueeze(0)
    sr = 16000
    
    step_sec = 1.0 
    step_samples = int(sr * step_sec)
    start_idx, current_idx = 0, int(sr * 1.0)
    accumulated_text = ""
    
    # Allow time for the browser to load audio before starting the playback clock.
    time.sleep(3.0) 
    start_time = time.time()

    while current_idx <= audio.size(1):
        audio_elapsed = current_idx / sr
        real_elapsed = time.time() - start_time
        
        # Pace analysis by elapsed audio time to simulate live playback.
        if real_elapsed < audio_elapsed:
            time.sleep(audio_elapsed - real_elapsed)

        segment = audio[:, start_idx:current_idx]
        with torch.no_grad():
            feats, flens = model.model.frontend(segment, torch.tensor([segment.size(1)], device=device))
            enc_out, elens, _ = model.model.encoder(feats, flens)
            score = torch.sigmoid(model.endpoint_head(enc_out).squeeze(-1))[0, elens[0]-1].item()
        
        print(f"🔈 Playback: {audio_elapsed:.1f}s | 💻 Analysis: {time.time()-start_time:.1f}s | Score: {score:.4f}")

        if score > threshold:
            with torch.no_grad():
                hyp = model.decode_hybrid(segment)
            if hyp.strip():
                accumulated_text += f" {hyp}"
                yield {"time": audio_elapsed, "text": accumulated_text.strip(), "is_endpoint": True, "score": score, "seg": hyp}
                start_idx = current_idx 
            else:
                yield {"time": audio_elapsed, "text": accumulated_text.strip(), "is_endpoint": True, "score": score, "seg": "(Text Not Found)"}
                start_idx = current_idx
        else:
            yield {"time": audio_elapsed, "text": accumulated_text.strip(), "is_endpoint": False, "score": score, "seg": ""}
        
        current_idx += step_samples

def generate_visual_evidence(score, threshold, is_detected=False):
    bar_color = "#FFD700" if is_detected else ("#FF4B4B" if score > threshold else "#008BFF")
    status_msg = "ENDPOINT DETECTED!" if is_detected else "MONITORING AUDIO..."
    bg_color = "#FFF9C4" if is_detected else "#f8f9fa"
    border = f"4px solid {bar_color}" if is_detected else "1px solid #ddd"
    
    return f"""
    <div style="background: {bg_color}; padding: 15px; border-radius: 15px; border: {border}; transition: all 0.1s;">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px;">
            <span style="font-weight: bold; color: {bar_color}; font-size: 18px;">{status_msg}</span>
            <span style="font-family: monospace; font-size: 16px;">Score: <b>{score:.4f}</b></span>
        </div>
        <div style="width:100%; background:#e0e0e0; border-radius:10px; height:30px; position:relative; overflow:hidden;">
            <div style="width:{min(score*100, 100)}%; background:{bar_color}; height:100%;"></div>
            <div style="position: absolute; left: {threshold*100}%; top: 0; width: 3px; height: 100%; background: black;"></div>
        </div>
    </div>
    """

def common_process(path, ckpt, thres):
    if not path: return "", [], generate_visual_evidence(0, thres)
    model = load_model(ckpt)
    audio, _ = librosa.load(path, sr=16000)
    history, full_text = [], ""
    
    yield "", [], generate_visual_evidence(0, thres)

    for r in decode_stream_generator(model, torch.tensor(audio), thres):
        if r['is_endpoint']:
            minutes = int(r['time'] // 60)
            seconds = int(r['time'] % 60)
            time_str = f"{minutes}:{seconds:02d}"
            history.append({"role": "assistant", "content": f"Time: {time_str} | [CHECK] {r['seg']}"})
            full_text = r['text']
            yield full_text, history, generate_visual_evidence(r['score'], thres, is_detected=True)
            time.sleep(0.2) 
        else:
            yield full_text, history, generate_visual_evidence(r['score'], thres, is_detected=False)

custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;700&display=swap');
.gradio-container { font-family: 'Noto Sans KR', sans-serif !important; }
.timeline-chat { font-size: 18px !important; } 
.full-text-box textarea { font-size: 18px !important; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css) as demo:
    gr.Markdown("# 🎙️ Real-time Endpointing Evidence Dashboard")
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Tab("파일 업로드"):
                file_in = gr.Audio(label="파일 선택", type="filepath")
                btn_file = gr.Button("분석 시작", variant="primary")
            with gr.Tab("유튜브 URL"):
                url_in = gr.Textbox(label="YouTube URL")
                btn_yt = gr.Button("분석 시작", variant="primary")
            
            ckpt_in = gr.Textbox(label="Model Checkpoint", value=TEST_CKPT_PATH)
            thres_sl = gr.Slider(0, 1, 0.35, label="Threshold")

        with gr.Column(scale=2):
            score_vis = gr.HTML(generate_visual_evidence(0, 0.35))
            timeline = gr.Chatbot(label="Evidence Log", height=500, elem_classes="timeline-chat")
            text_out = gr.Textbox(label="Full Transcript", lines=10, elem_classes="full-text-box")

    btn_file.click(common_process, [file_in, ckpt_in, thres_sl], [text_out, timeline, score_vis])
    btn_yt.click(common_process, [url_in, ckpt_in, thres_sl], [text_out, timeline, score_vis])

if __name__ == "__main__":
    demo.queue().launch(share=True, server_name="0.0.0.0")