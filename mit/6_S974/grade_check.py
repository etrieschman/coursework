# %%
import numpy as np
import matplotlib.pyplot as plt

# %%

# known scores
psets = np.mean([98, 99, 99])  # 20%
workshop1 = 74 + 19  # 15%
participation = 100  # 10% (assumed full credit)
e = 99

fixed = 0.20 * psets + 0.15 * workshop1 + 0.10 * participation

exam, workshop2 = np.meshgrid(np.linspace(30, 100, 200), np.linspace(60, 100, 200))
grade = fixed + 0.25 * exam + 0.30 * workshop2

fig, ax = plt.subplots(figsize=(7, 5))
filled = ax.contourf(
    exam, workshop2, grade, levels=np.arange(60, 102.5, 2.5), cmap="viridis"
)
lines = ax.contour(
    exam, workshop2, grade, levels=np.arange(70, 102.5, 5), colors="white"
)
ax.clabel(lines, fmt="%d")
ax.axvline(e, color="red", linestyle="--", label=f"exam = {e}")
ax.set_xlabel("Exam grade (%)")
ax.set_ylabel("Workshop 2 grade (%)")
ax.set_title("Course grade")
ax.legend()
fig.colorbar(filled, label="Course grade (%)")
plt.tight_layout()
plt.show()

# %%
