"""Test the rendering pipeline with synthetic data — no model/GPU needed."""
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

app = modal.App("tribe-render-test")


@app.function(image=tribev2_image, timeout=300)
def test_render() -> str:
    import io
    import os
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image

    # Start Xvfb
    subprocess.Popen(
        ["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    os.environ["DISPLAY"] = ":99"

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results = []

    # Generate fake predictions: 5 timesteps, 20484 vertices
    np.random.seed(42)
    fake_preds = np.random.randn(5, 20484).astype(np.float32)
    vmin = np.percentile(fake_preds, 2)
    vmax = np.percentile(fake_preds, 98)
    results.append(f"PASS: fake preds shape {fake_preds.shape}, vmin={vmin:.3f}, vmax={vmax:.3f}")

    # Test nilearn rendering (the fallback path)
    try:
        from nilearn import datasets, plotting

        fsaverage = datasets.fetch_surf_fsaverage(mesh="fsaverage5")
        half = 20484 // 2  # 10242 per hemisphere
        data = fake_preds[0]
        lh_data = data[:half]
        rh_data = data[half:]

        fig, axes = plt.subplots(1, 2, figsize=(6.4, 4.8),
                                 subplot_kw={"projection": "3d"})

        for ax, hemi, hdata, mesh in [
            (axes[0], "left", lh_data, fsaverage["pial_left"]),
            (axes[1], "right", rh_data, fsaverage["pial_right"]),
        ]:
            plotting.plot_surf_stat_map(
                mesh,
                stat_map=hdata,
                hemi=hemi,
                view="lateral",
                cmap="RdYlBu_r",
                vmax=vmax,
                threshold=None,
                axes=ax,
                colorbar=False,
            )

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, bbox_inches="tight", facecolor="white")
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        plt.close(fig)
        results.append(f"PASS: nilearn render OK, image size {img.size}")
    except Exception as e:
        results.append(f"FAIL: nilearn render: {e}")
        import traceback
        results.append(traceback.format_exc())

    # Test compositing pipeline
    try:
        work_dir = tempfile.mkdtemp()

        # Create a dummy "original frame"
        orig = Image.new("RGB", (640, 480), color=(100, 150, 200))
        brain = img.resize((640, 480))

        composite_dir = os.path.join(work_dir, "composites")
        os.makedirs(composite_dir)

        for t in range(5):
            composite = Image.new("RGB", (1280, 480))
            composite.paste(orig, (0, 0))
            composite.paste(brain, (640, 0))
            composite.save(os.path.join(composite_dir, f"composite_{t:05d}.jpg"), quality=95)

        results.append("PASS: 5 composite frames created")

        # Stitch with ffmpeg
        mp4_path = os.path.join(work_dir, "test_output.mp4")
        r = subprocess.run(
            [
                "ffmpeg", "-y",
                "-framerate", "1",
                "-i", os.path.join(composite_dir, "composite_%05d.jpg"),
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-r", "1",
                mp4_path,
            ],
            capture_output=True,
            text=True,
        )
        if r.returncode == 0 and os.path.exists(mp4_path):
            sz = os.path.getsize(mp4_path)
            results.append(f"PASS: ffmpeg stitched MP4 OK ({sz} bytes)")
        else:
            results.append(f"FAIL: ffmpeg: {r.stderr[-500:]}")
    except Exception as e:
        results.append(f"FAIL: compositing: {e}")

    # Test tribev2 PlotBrain with fake data (no model needed — pass None and see)
    try:
        from tribev2.plotting import PlotBrain
        # PlotBrain(data=...) expects the model; try with None to see error
        plotter = PlotBrain(data=None)
        fig = plotter.plot_surf(
            data=fake_preds[0],
            cmap="RdYlBu_r",
            vmin=vmin,
            vmax=vmax,
            views=["lateral"],
        )
        results.append(f"PASS: PlotBrain(data=None) worked, returned {type(fig)}")
        plt.close("all")
    except Exception as e:
        results.append(f"INFO: PlotBrain(data=None) failed as expected: {type(e).__name__}: {e}")

    return "\n".join(results)


@app.local_entrypoint()
def main():
    result = test_render.remote()
    print(result)
    if "FAIL" in result:
        raise SystemExit(1)
    print("\nRendering pipeline validated!")
