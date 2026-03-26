"""Inspect PlotBrain / PlotBrainPyvista to understand init and plot_surf."""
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

app = modal.App("tribe-plotbrain-inspect")


@app.function(image=tribev2_image, timeout=120)
def inspect_plotbrain() -> str:
    import inspect
    import os
    import subprocess

    subprocess.Popen(["Xvfb", ":99", "-screen", "0", "1920x1080x24"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.environ["DISPLAY"] = ":99"

    results = []

    from tribev2.plotting import PlotBrain
    results.append(f"PlotBrain is actually: {PlotBrain}")
    results.append(f"PlotBrain MRO: {[c.__name__ for c in PlotBrain.__mro__]}")

    # Check if it's a pydantic model
    if hasattr(PlotBrain, 'model_fields'):
        results.append(f"Pydantic fields: {list(PlotBrain.model_fields.keys())}")

    # Try constructing with no args
    try:
        p = PlotBrain()
        results.append(f"PlotBrain() OK: {p}")
    except Exception as e:
        results.append(f"PlotBrain() failed: {e}")

    # Read the source of __init__ or plot_surf
    try:
        src = inspect.getsource(PlotBrain.plot_surf)
        results.append(f"plot_surf source (first 2000 chars):\n{src[:2000]}")
    except Exception as e:
        results.append(f"Could not get plot_surf source: {e}")

    # Read base class init
    try:
        from tribev2.plotting.base import BasePlotBrain
        if hasattr(BasePlotBrain, 'model_fields'):
            results.append(f"BasePlotBrain fields: {list(BasePlotBrain.model_fields.keys())}")
        src = inspect.getsource(BasePlotBrain.get_stat_map)
        results.append(f"get_stat_map source (first 1500 chars):\n{src[:1500]}")
    except Exception as e:
        results.append(f"BasePlotBrain inspection: {e}")

    # Try with no-arg constructor
    import numpy as np
    try:
        p = PlotBrain()
        import matplotlib
        matplotlib.use("Agg")
        fig = p.plot_surf(
            data=np.random.randn(20484).astype(np.float32),
            cmap="RdYlBu_r",
            views=["lateral"],
        )
        results.append(f"plot_surf returned: {type(fig)}")
    except Exception as e:
        results.append(f"PlotBrain().plot_surf failed: {e}")

    return "\n".join(results)


@app.local_entrypoint()
def main():
    print(inspect_plotbrain.remote())
