# Publishing to GitHub + ComfyUI Registry (and therefore ComfyUI-Manager)

ComfyUI-Manager installs from the **ComfyUI Registry** (registry.comfy.org).
So the path is: push to GitHub → publish to the Registry → it appears in Manager.
You do **not** need to send a PR to the ComfyUI-Manager repo anymore.

## 0. Files that must be in the repo root
```
__init__.py
krea_seed_variance_enhancer.py
pyproject.toml          # name, version, license, [tool.comfy] PublisherId + DisplayName
LICENSE
README.md
.github/workflows/publish.yml
```
The repo root IS the custom-node folder. When installed, the whole repo is cloned
into ComfyUI/custom_nodes/.

## 1. Create the GitHub repo
1. Create a new **public** repo, e.g. `KreaSeedVarianceEnhancer`.
2. Push these files to the `main` branch:
   ```
   git init
   git add .
   git commit -m "Seed Variance Enhancer - Krea 2 Turbo v1.1.0"
   git branch -M main
   git remote add origin https://github.com/Kawaharu3/KreaSeedVarianceEnhancer.git
   git push -u origin main
   ```
3. Edit `pyproject.toml` → set the real `Repository` URL.
   (If your default branch is `master`, also change `main` → `master` in publish.yml.)

## 2. Register as a publisher
1. Go to https://registry.comfy.org and sign up (Google or GitHub).
2. Create a **Publisher**. Copy your **Publisher ID**.
3. In `pyproject.toml`, set `PublisherId = "your-publisher-id"`.
   - Make sure `[project] name` is unique on the registry (lowercase, hyphens).

## 3. Create an API key and add it as a GitHub secret
1. On registry.comfy.org, create an **API Key** for your publisher.
2. In the GitHub repo: Settings → Secrets and variables → Actions → New repository secret.
   - Name it **exactly** `REGISTRY_ACCESS_TOKEN`.
   - Paste the API key as the value.
   (This is a registry token, not a GitHub token.)

## 4. Publish
Two options — pick one:

**A. Automatic (recommended).** The included `.github/workflows/publish.yml` runs
every time you push a change to `pyproject.toml`. Bump the `version` field and push:
```
# edit version = "1.1.1" in pyproject.toml
git commit -am "Release 1.1.1"
git push
```
Watch the Actions tab; on success the node appears at registry.comfy.org.

**B. Manual (one-off / testing).**
```
pip install comfy-cli
cd /path/to/KreaSeedVarianceEnhancer
comfy node publish        # paste the API key when prompted
```

## 5. Verify in ComfyUI-Manager
- Open ComfyUI → Manager → Custom Nodes Manager → search "Seed Variance Enhancer".
- Indexing into Manager's search can take a little time after the first publish.

## Notes / gotchas
- **License must validate.** Use `license = { file = "LICENSE" }` (file present) or
  `license = { text = "..." }`. This repo uses the LICENSE file.
- **Security scan.** `comfy node publish` runs ruff-based checks; this node is clean
  (no eval/exec, no network, no subprocess).
- **Versioning.** The registry tracks versions from `pyproject.toml`. Always bump
  `version` for each release so workflows can pin a known-good version.
- **Don't rely on the folder name for imports.** Manager may install under the
  normalized `name`. `__init__.py` already uses a relative import, so this is fine.
- **"Failed to validate token"** on publish almost always means the
  `REGISTRY_ACCESS_TOKEN` secret is missing/typo'd or the PublisherId doesn't match
  the key's publisher.

## (Optional) legacy ComfyUI-Manager DB listing
If you also want a listing in the community DB that predates the registry, you can
open a PR adding your repo to ComfyUI-Manager's node list. This is optional and not
required for Manager installation now that the registry is the source of truth.
