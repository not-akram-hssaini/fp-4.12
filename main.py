import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ======================= settings =======================
FILE      = "Data/opt_lens_wave_error_0deg.txt"
N_HEADER  = 16
ENCODING  = "utf-8"          # "utf-16" if you did not convert the file
CENTER    = None             # None = detect automatically, or e.g. (127, 128)
R_OVERRIDE = None            # None = detect from data, or e.g. 127.5
SEIDEL_W040 = 28.4751        # OpticStudio table, for comparison

# ======================= 1. load =======================
with open(FILE, encoding=ENCODING) as f:
    lines = f.read().splitlines()

print("--- last header lines ---")
for ln in lines[max(0, N_HEADER - 2):N_HEADER]:
    print("  ", ln[:100])
print("--- first / last data line ---")
print("  ", lines[N_HEADER][:100])
print("  ", lines[-1][:100])

data = [ln for ln in lines[N_HEADER:] if ln.strip()]
rows = [[float(v.replace(",", ".")) for v in ln.split()] for ln in data]
lens = {len(r) for r in rows}
print(f"\nrows: {len(rows)}, row lengths found: {lens}")
assert len(lens) == 1, "rows have different lengths -> wrong N_HEADER or footer lines"
W = np.array(rows)
print("shape:", W.shape, "| NaN:", np.isnan(W).sum(),
      "| min/max:", W.min(), W.max())

# ======================= 2. center and radius =======================
valid = W != 0
ri, ci = np.where(valid)
if CENTER is None:
    c_row, c_col = (ri.min() + ri.max()) / 2, (ci.min() + ci.max()) / 2
else:
    c_row, c_col = CENTER
R_row = (ri.max() - ri.min()) / 2
R_col = (ci.max() - ci.min()) / 2
R = R_OVERRIDE if R_OVERRIDE else (R_row + R_col) / 2

print(f"\ncenter (row, col) = ({c_row}, {c_col})")
print(f"radius from extent: rows {R_row}, cols {R_col}  -> R used = {R}")
if c_row % 1 or c_col % 1:
    print("WARNING: center is not on a grid point, check the extent")
print("W at center:", W[int(round(c_row)), int(round(c_col))], "(expected 0)")

row, col = np.indices(W.shape)
Px = (col - c_col) / R
Py = (row - c_row) / R
rho2 = Px**2 + Py**2

# ======================= 3. mask =======================
mask = valid | (rho2 == 0)
print(f"\npoints used: {mask.sum()}  (circle area pi*R^2 = {np.pi*R**2:.0f})")
print(f"valid points outside rho>1:       {(valid & (rho2 > 1.0001)).sum()}")
print(f"zeros inside pupil (holes), rho<0.99: {((~valid) & (rho2 < 0.99)).sum()}")
print(f"max rho^2 of used points: {rho2[mask].max():.4f}  (should be ~1)")

r2, w = rho2[mask], W[mask]
x, y = Px[mask], Py[mask]
rho = np.sqrt(r2)

# ======================= 4. fits =======================
def model3(r2, W020, W040):                 # W000 = 0
    return W020 * r2 + W040 * r2**2

def model5(r2, W020, W040, W060):           # plus rho^6 term
    return W020 * r2 + W040 * r2**2 + W060 * r2**3

p3, cov3 = curve_fit(model3, r2, w)
p5, cov5 = curve_fit(model5, r2, w)
res3 = w - model3(r2, *p3)
res5 = w - model5(r2, *p5)

print("\n================ RESULTS (waves) ================")
print(f"rho^2, rho^4 fit:        W020 = {p3[0]:9.4f}  W040 = {p3[1]:8.4f}"
      f"  | res RMS = {res3.std():.2e}")
print(f"+ rho^6 term:            W020 = {p5[0]:9.4f}  W040 = {p5[1]:8.4f}"
      f"  W060 = {p5[2]:7.4f} | res RMS = {res5.std():.2e}")
print(f"OpticStudio Seidel W040: {SEIDEL_W040}")
print(f"data PV = {np.ptp(w):.3f},  fit PV = {np.ptp(model3(r2, *p3)):.3f}")

# sensitivity to R: W040 scales ~ (R_true/R_used)^4
for dR in (-0.5, 0.0, 0.5):
    Rt = R + dR
    r2t = ((Px[mask])**2 + (Py[mask])**2) * (R / Rt)**2
    pt, _ = curve_fit(model3, r2t, w)
    print(f"R = {Rt:6.1f}: W020 = {pt[0]:8.3f}, W040 = {pt[1]:7.3f}")

# ======================= 5. check plots =======================
def to_map(values):
    m = np.full(W.shape, np.nan); m[mask] = values; return m

theta = np.arctan2(x, y)                  # measured from the y axis
rad = rho > 0.3
bins = np.linspace(-np.pi, np.pi, 13)
idx = np.digitize(theta[rad], bins)
az = [res3[rad][idx == k].mean() for k in range(1, 13)]

fig, ax = plt.subplots(2, 3, figsize=(15, 8))

im = ax[0, 0].imshow(W, origin="lower", cmap="RdBu_r")
ax[0, 0].set_title("1) raw grid"); plt.colorbar(im, ax=ax[0, 0], label="waves")

im = ax[0, 1].imshow(to_map(w), origin="lower", cmap="RdBu_r")
ax[0, 1].add_patch(plt.Circle((c_col, c_row), R, fill=False, color="k", lw=1))
ax[0, 1].plot(c_col, c_row, "k+")
ax[0, 1].set_title("2) used data, circle = rho 1, + = center")
plt.colorbar(im, ax=ax[0, 1], label="waves")

im = ax[0, 2].imshow(to_map(res3), origin="lower", cmap="RdBu_r")
ax[0, 2].set_title(f"3) residual (rho2+rho4 fit), RMS {res3.std():.2e}")
plt.colorbar(im, ax=ax[0, 2], label="waves")

sub = np.random.default_rng(0).choice(len(rho), 4000, replace=False)
rr = np.linspace(0, 1, 200)
ax[1, 0].plot(rho[sub], w[sub], ".", ms=2, label="data")
ax[1, 0].plot(rr, model3(rr**2, *p3), "r-", label="fit rho2+rho4")
ax[1, 0].plot(rr, model5(rr**2, *p5), "g--", label="fit + rho6")
ax[1, 0].set(title="4) W vs rho", xlabel="rho", ylabel="waves"); ax[1, 0].legend()

ax[1, 1].plot(rho[sub], res3[sub], ".", ms=2, label="rho2+rho4")
ax[1, 1].plot(rho[sub], res5[sub], ".", ms=2, label="+ rho6")
ax[1, 1].set(title="5) residual vs rho (should be flat noise)",
             xlabel="rho", ylabel="waves"); ax[1, 1].legend()

ax[1, 2].plot(np.degrees(0.5 * (bins[1:] + bins[:-1])), az, "o-")
ax[1, 2].set(title="6) mean residual vs angle (rho>0.3)",
             xlabel="angle from y axis (deg)", ylabel="waves")
ax[1, 2].axhline(0, color="k", lw=0.5)

plt.tight_layout(); plt.show()