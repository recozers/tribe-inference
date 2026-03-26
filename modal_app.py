"""
Modal app for running Meta's TRIBE v2 brain encoding model on video files.

Produces:
  - brain_predictions.npy  — (n_timesteps, 20484) predicted cortical activations
  - brain_activations.mp4  — brain surface rendering at 1fps matching the official demo style
"""

import modal
import os

# ---------------------------------------------------------------------------
# Modal image: clone tribev2, install with plotting extras, plus ffmpeg
# ---------------------------------------------------------------------------
tribev2_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0", "xvfb")
    .run_commands(
        "git clone https://github.com/facebookresearch/tribev2.git /tribev2",
    )
    .pip_install("numpy", "torch", "torchaudio", "torchvision")
    .run_commands(
        "cd /tribev2 && pip install -e '.[plotting]'",
    )
    .pip_install("matplotlib", "Pillow")
)

app = modal.App("tribe-inference")

# Persistent volume to cache model weights across runs
model_cache = modal.Volume.from_name("tribe-model-cache", create_if_missing=True)

CACHE_DIR = "/cache"


# ---------------------------------------------------------------------------
# GPU function: inference only — get predictions and get off the GPU
# ---------------------------------------------------------------------------
@app.function(
    image=tribev2_image,
    gpu="A100-80GB",
    volumes={CACHE_DIR: model_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def predict(video_bytes: bytes, video_filename: str) -> dict:
    """Run TRIBE v2 inference, return raw predictions + serialised segments."""
    import pickle
    import tempfile

    import numpy as np

    # -- HF auth + cache on volume --
    os.environ["HF_HOME"] = os.path.join(CACHE_DIR, "huggingface")
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        from huggingface_hub import login
        login(token=hf_token)

    # -- Write video to temp file --
    work_dir = tempfile.mkdtemp()
    video_path = os.path.join(work_dir, video_filename)
    with open(video_path, "wb") as f:
        f.write(video_bytes)

    # -- Load model --
    print("Loading TRIBE v2 model...")
    from tribev2 import TribeModel

    model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=CACHE_DIR)
    model_cache.commit()

    # -- Inference --
    print("Extracting events from video...")
    df = model.get_events_dataframe(video_path=video_path)

    print("Predicting brain activations...")
    preds, segments = model.predict(events=df, verbose=True)
    preds_np = np.array(preds)
    print(f"Predictions shape: {preds_np.shape}")

    return {
        "preds": preds_np.tobytes(),
        "preds_shape": list(preds_np.shape),
        "preds_dtype": str(preds_np.dtype),
        "segments": pickle.dumps(segments),
    }


# ---------------------------------------------------------------------------
# CPU function: render brain visualisation (no GPU needed)
# ---------------------------------------------------------------------------
@app.function(
    image=tribev2_image,
    timeout=3600,
)
def render(preds_bytes: bytes, preds_shape: list, preds_dtype: str,
           segments_bytes: bytes) -> bytes:
    """Render brain activations to MP4 using tribev2's PlotBrain, matching demo style."""
    import io
    import pickle
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image

    preds = np.frombuffer(preds_bytes, dtype=preds_dtype).reshape(preds_shape)
    segments = pickle.loads(segments_bytes)
    n_timesteps = preds.shape[0]
    print(f"Rendering {n_timesteps} timesteps...")

    # Start Xvfb for headless PyVista
    subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.environ["DISPLAY"] = ":99"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tribev2.plotting import PlotBrain

    plotter = PlotBrain()

    work_dir = tempfile.mkdtemp()
    frames_dir = os.path.join(work_dir, "frames")
    os.makedirs(frames_dir)

    # Render each timestep individually using demo-style settings
    for t in range(n_timesteps):
        print(f"  Frame {t + 1}/{n_timesteps}")

        fig, ax = plt.subplots(1, 1, figsize=(5, 4))
        plotter.plot_surf(
            data=preds[t],
            axes=ax,
            cmap="fire",
            norm_percentile=99,
            vmin=0.5,
            alpha_cmap=(0, 0.2),
            views="left",
        )
        fig.savefig(
            os.path.join(frames_dir, f"brain_{t:05d}.png"),
            dpi=150, bbox_inches="tight", facecolor="black",
        )
        plt.close(fig)

    # Stitch into MP4
    print("Stitching frames into MP4...")
    mp4_path = os.path.join(work_dir, "brain_activations.mp4")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-framerate", "1",
            "-i", os.path.join(frames_dir, "brain_%05d.png"),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-r", "1",
            mp4_path,
        ],
        check=True, capture_output=True,
    )

    with open(mp4_path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Local entrypoint: upload video → GPU predict → CPU render → download
# ---------------------------------------------------------------------------
@app.local_entrypoint()
def main(video_path: str):
    """modal run modal_app.py --video-path path/to/video.mp4"""
    import pathlib

    import numpy as np

    video_file = pathlib.Path(video_path)
    if not video_file.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    print(f"Uploading {video_file.name} ({video_file.stat().st_size / 1e6:.1f} MB)...")
    video_bytes = video_file.read_bytes()

    # Step 1: GPU inference
    print("Running inference on GPU...")
    result = predict.remote(video_bytes, video_file.name)

    # Save raw predictions locally
    out_dir = pathlib.Path("outputs")
    out_dir.mkdir(exist_ok=True)

    preds = np.frombuffer(
        result["preds"], dtype=result["preds_dtype"]
    ).reshape(result["preds_shape"])
    npy_out = out_dir / "brain_predictions.npy"
    np.save(npy_out, preds)
    print(f"Saved {npy_out}  (shape: {result['preds_shape']})")

    # Step 2: CPU rendering
    print("Rendering brain visualisation on CPU...")
    mp4_bytes = render.remote(
        result["preds"], result["preds_shape"], result["preds_dtype"],
        result["segments"],
    )

    mp4_out = out_dir / "brain_activations.mp4"
    mp4_out.write_bytes(mp4_bytes)
    print(f"Saved {mp4_out}")

    print("Done!")
