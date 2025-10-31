# AI for Medical Diagnosis (MRI/X-ray Segmentation)
import numpy as np
import matplotlib.pyplot as plt
from skimage.io import imread
from sklearn.cluster import KMeans

# List of MRI/X-ray image filenames
images = ["C:/Users/UDIT/Downloads/Y103.jpeg","C:/Users/UDIT/Downloads/y1.jpeg"]

for fname in images:
    img = imread(fname, as_gray=True).astype(float)
    pixels = img.reshape(-1, 1)

    kmeans = KMeans(n_clusters=3, n_init=10, random_state=42)
    segmented = kmeans.fit_predict(pixels).reshape(img.shape)

    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    ax[0].imshow(img, cmap="gray")
    ax[0].set_title(f"Original Image – {fname}")
    ax[0].axis("off")

    ax[1].imshow(segmented, cmap="nipy_spectral")
    ax[1].set_title("K-Means Segmentation")
    ax[1].axis("off")

    plt.tight_layout()
    plt.show()