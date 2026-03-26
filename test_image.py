"""Smoke test: verify tribev2 installs and imports correctly on the Modal image."""
import modal
import os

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

app = modal.App("tribe-smoke-test")


@app.function(image=tribev2_image, timeout=120)
def smoke_test() -> str:
    import subprocess
    results = []

    # 1. tribev2 core import
    try:
        from tribev2 import TribeModel
        results.append("PASS: tribev2.TribeModel imported")
    except Exception as e:
        results.append(f"FAIL: tribev2 import: {e}")

    # 2. plotting import
    try:
        from tribev2.plotting import PlotBrain
        results.append("PASS: tribev2.plotting.PlotBrain imported")
    except Exception as e:
        results.append(f"FAIL: PlotBrain import: {e}")

    # 3. nilearn fallback
    try:
        from nilearn import datasets, plotting
        results.append("PASS: nilearn imported")
    except Exception as e:
        results.append(f"FAIL: nilearn: {e}")

    # 4. ffmpeg
    r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
    if r.returncode == 0:
        results.append(f"PASS: ffmpeg available ({r.stdout.splitlines()[0]})")
    else:
        results.append("FAIL: ffmpeg not found")

    # 5. Xvfb
    r = subprocess.run(["which", "Xvfb"], capture_output=True, text=True)
    if r.returncode == 0:
        results.append("PASS: Xvfb available")
    else:
        results.append("FAIL: Xvfb not found")

    # 6. Check PlotBrain signature
    try:
        from tribev2.plotting import PlotBrain
        import inspect
        sig = inspect.signature(PlotBrain.__init__)
        results.append(f"PASS: PlotBrain.__init__ params: {list(sig.parameters.keys())}")
        if hasattr(PlotBrain, 'plot_surf'):
            sig2 = inspect.signature(PlotBrain.plot_surf)
            results.append(f"PASS: plot_surf params: {list(sig2.parameters.keys())}")
    except Exception as e:
        results.append(f"INFO: PlotBrain inspection: {e}")

    # 7. Check TribeModel.from_pretrained signature
    try:
        import inspect
        sig = inspect.signature(TribeModel.from_pretrained)
        results.append(f"PASS: from_pretrained params: {list(sig.parameters.keys())}")
    except Exception as e:
        results.append(f"INFO: from_pretrained inspection: {e}")

    # 8. Check TribeModel.predict signature
    try:
        import inspect
        sig = inspect.signature(TribeModel.predict)
        results.append(f"PASS: predict params: {list(sig.parameters.keys())}")
    except Exception as e:
        results.append(f"INFO: predict inspection: {e}")

    return "\n".join(results)


@app.local_entrypoint()
def main():
    result = smoke_test.remote()
    print(result)
    if "FAIL" in result:
        raise SystemExit(1)
    print("\nAll smoke tests passed!")
