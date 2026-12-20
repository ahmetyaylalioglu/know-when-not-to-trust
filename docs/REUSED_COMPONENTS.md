# Reused components

Everything this project uses but did not write, with its licence. "Checked" means read from the licence file or
package metadata installed in the project's `.venv` (20 Dec 2026); ⚠ marks what is still to be confirmed at the source.

**Nothing is reused from the first (modality gap) research project:** no code, data, models, figures or text.

| Component | Version | Used for | Licence | Status |
|---|---|---|---|---|
| ManiSkill 3 (`mani_skill`) | 3.0.1 | Simulation task PegInsertionSide-v1, Panda robot, controllers | Apache-2.0 | checked (`licenses/LICENSE` in the wheel) |
| Official PegInsertionSide-v1 motion-planning demonstrations | as downloaded on 15 Dec | Actions replayed for every episode | ManiSkill demonstration dataset licence | ⚠ to confirm on the dataset page |
| SAPIEN (`sapien`) | 3.0.3 | Physics and rendering backend of ManiSkill | MIT | checked (package metadata) |
| DINOv2-S/14 (`facebook/dinov2-small`) | HF snapshot `ed25f3a` | Frozen image encoder; embeddings cached once | Apache-2.0 | ⚠ confirm on the model card (not in the local snapshot) |
| Hugging Face Transformers | 5.20.2 | Loading DINOv2 | Apache-2.0 | checked |
| PyTorch | 2.14.1 (CUDA 12.6) | Training | BSD-3-Clause style (with Apache-2.0 parts) | checked |
| scikit-learn | 1.7.2 | Logistic regression, grouped CV, metrics | BSD-3-Clause | checked |
| NumPy, SciPy, pandas, h5py | 2.2.6, 1.15.3, 2.3.3, 3.16.0 | Arrays, statistics, tables, HDF5 storage | BSD | checked |
| Gymnasium | 0.29.1 | Environment API | MIT | checked |
| Pillow, imageio, OpenCV, Matplotlib | 12.3.0, 2.38.0, 5.1.0, 3.10.9 | Images, videos, plots | MIT-CMU, BSD-2, Apache-2.0, Matplotlib (PSF-style) | checked |
| imageio-ffmpeg | 0.8.2 | MP4 encoding of the demo clips (bundled FFmpeg binary, LGPL/GPL build, used as an external program) | BSD-2-Clause (wrapper) | checked |
| git-filter-repo | 2.47.0 | Repository maintenance only (public branch); not part of the code | MIT | checked |
| Franka Emika Panda kinematic parameters | — | Numpy forward kinematics (`src/data/kinematics.py`) | Published modified-DH parameters from Franka's robot documentation (facts, no code copied) | source cited in the file |
| Qwen2.5-VL-3B-Instruct | HF snapshot `6628554` | Zero-shot VLM judge baseline (`scripts/vlm_judge.py`), weights not redistributed | Qwen Research License (non-commercial: research or evaluation only) | checked (LICENSE in the snapshot); course use is research/evaluation |

No code snippets were copied from other projects; library APIs are used as documented.
