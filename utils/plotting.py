from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors


def plot_flood_map(tif_data, title: str = "Flood Area Visualization", save_path: str | Path | None = None):
    """Plot binary flood map with 255 as nodata masked out."""
    flood_array = tif_data.read(1)
    masked_array = np.ma.masked_where(flood_array == 255, flood_array)

    cmap = colors.ListedColormap(["#2c3e50", "#c0392b"])
    bounds = [0, 1, 2]
    norm = colors.BoundaryNorm(bounds, cmap.N)

    fig, ax = plt.subplots(figsize=(12, 10), dpi=150)
    fig.patch.set_facecolor("#f5f6fa")

    ax.imshow(np.where(masked_array.mask, 0, 0), cmap="Greys", alpha=0.2, vmin=0, vmax=1)
    ax.imshow(masked_array, cmap=cmap, norm=norm, alpha=0.9, interpolation="bilinear")
    ax.set_title(title, fontsize=18, pad=20, fontweight="bold", color="#2c3e50")
    ax.axis("off")

    plt.tight_layout()
    if save_path:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, bbox_inches="tight", pad_inches=0.3, dpi=150)
        plt.close()
    else:
        plt.show()
