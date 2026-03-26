"""End-to-end render test: tribev2 PlotBrain + nilearn fallback + ffmpeg."""
import modal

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

app = modal.App("tribe-render-e2e")


@app.function(image=tribev2_image, timeout=300)
def test_full_render() -> bytes:
    import io
    import os
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image

    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ["DISPLAY"] = ":99"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    np.random.seed(42)
    fake_preds = np.random.randn(3, 20484).astype(np.float32)
    vmin = np.percentile(fake_preds, 2)
    vmax = np.percentile(fake_preds, 98)

    work_dir = tempfile.mkdtemp()
    composite_dir = os.path.join(work_dir, "composites")
    os.makedirs(composite_dir)

    # Test tribev2 PlotBrain path
    from tribev2.plotting import PlotBrain
    plotter = PlotBrain()

    for t in range(3):
        print(f"Rendering frame {t+1}/3")
        rendered = False

        # Try tribev2 PlotBrain
        try:
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.8))
            plotter.plot_surf(
                data=fake_preds[t],
                axes=axes,
                cmap="RdYlBu_r",
                vmin=vmin,
                vmax=vmax,
                views=["left", "right"],
            )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
            buf.seek(0)
            brain_img = Image.open(buf).convert("RGB")
            plt.close(fig)
            rendered = True
            print(f"  PlotBrain OK, size {brain_img.size}")
        except Exception as e:
            print(f"  PlotBrain failed: {e}")

        # Fallback to nilearn
        if not rendered:
            from nilearn import datasets, plotting
            fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
            half = 20484 // 2
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.8),
                                     subplot_kw={"projection": "3d"})
            for ax, hemi, data, mesh in [
                (axes[0], "left", fake_preds[t][:half], fsaverage["pial_left"]),
                (axes[1], "right", fake_preds[t][half:], fsaverage["pial_right"]),
            ]:
                plotting.plot_surf_stat_map(
                    mesh, stat_map=data, hemi=hemi, view="lateral",
                    cmap="RdYlBu_r", vmax=vmax, threshold=None, axes=ax, colorbar=False,
                )
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
            buf.seek(0)
            brain_img = Image.open(buf).convert("RGB")
            plt.close(fig)
            print(f"  nilearn fallback OK, size {brain_img.size}")

        # Composite
        orig = Image.new("RGB", (640, 480), color=(80, 120, 180))
        brain_img = brain_img.resize((640, 480))
        composite = Image.new("RGB", (1280, 480))
        composite.paste(orig, (0, 0))
        composite.paste(brain_img, (640, 0))
        composite.save(os.path.join(composite_dir, f"composite_{t:05d}.jpg"), quality=95)

    # Stitch
    mp4_path = os.path.join(work_dir, "test.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", "1",
        "-i", os.path.join(composite_dir, "composite_%05d.jpg"),
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "1", mp4_path,
    ], check=True, capture_output=True)

    with open(mp4_path, "rb") as f:
        return f.read()


@app.local_entrypoint()
def main():
    mp4_bytes = test_full_render.remote()
    out = "outputs/test_render.mp4"
    import pathlib
    pathlib.Path("outputs").mkdir(exist_ok=True)
    pathlib.Path(out).write_bytes(mp4_bytes)
    print(f"Saved {out} ({len(mp4_bytes)} bytes) — open it to verify!")
