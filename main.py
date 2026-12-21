import numpy as np
import matplotlib.pyplot as plt

# --- load (convert from UTF-16 first: iconv -f UTF-16 -t UTF-8 in.txt > out.txt) ---
N_HEADER = 16   # set to the number of header lines in your file (open it in an editor)
W = np.loadtxt(
    "Data/opt_lens_wave_error_0deg.txt",
    skiprows=N_HEADER,
    converters=lambda s: float(s.replace(",", ".")),
)

# --- 1. raw grid exactly as exported ---
fig, ax = plt.subplots(1, 1, figsize=(15, 4.5))
im = ax.imshow(W, origin="lower", cmap="RdBu_r")
ax.set_title("Raw grid (as exported)")
plt.colorbar(im, ax=ax, label="waves")

# # --- 2. masked data (inside pupil only) ---
# n = W.shape[0]
# c = (n - 1) / 2
# R = c                      # adjust: pupil radius in grid points (see below)
# j, i = np.indices(W.shape)
# x, y = (i - c) / R, (j - c) / R
# mask = x**2 + y**2 <= 1
# Wm = np.where(mask, W, np.nan)
# im = ax[1].imshow(Wm, origin="lower", cmap="RdBu_r", extent=[-1, 1, -1, 1])
# ax[1].set_title("Masked (inside pupil)")
# plt.colorbar(im, ax=ax[1], label="waves")

# # --- 3. residual after fit (0 deg example) ---
# r2 = x**2 + y**2
# A = np.column_stack([np.ones(mask.sum()), r2[mask], r2[mask]**2])
# coef, *_ = np.linalg.lstsq(A, W[mask], rcond=None)
# fit = np.full_like(W, np.nan)
# fit[mask] = A @ coef
# res = W - fit
# im = ax[2].imshow(res, origin="lower", cmap="RdBu_r", extent=[-1, 1, -1, 1])
# ax[2].set_title(f"Residual, RMS = {np.nanstd(res):.2e} waves")
# plt.colorbar(im, ax=ax[2], label="waves")

plt.tight_layout()
plt.show()