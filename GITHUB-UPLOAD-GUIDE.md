# Publish this folder to GitHub

## 1. Create the empty repository

1. Sign in to GitHub as `DJDas-5`.
2. Create a **public** repository named `AI-ML-Assignments`.
3. Leave **Add a README**, **Add .gitignore**, and **Choose a licence** unchecked. The project folder already contains its README and ignore files.

## 2. Push the prepared folder with Git

The face-recognition folder includes a 74.8 MB trained model file. GitHub's web upload interface is not suitable for files of this size, so use Git from a terminal. After extracting `AI-ML-Assignments-Upload.zip`, open a terminal inside the `AI-ML-Assignments` folder and run:

```bash
git init
git branch -M main
git add .
git commit -m "Add six AI and ML assignments"
git remote add origin https://github.com/DJDas-5/AI-ML-Assignments.git
git push -u origin main
```

Git may prompt you to authenticate with GitHub. Follow its browser sign-in prompt. The included `.h5` model is below GitHub's 100 MB single-file limit, but it is large; consider Git LFS if you later add larger model files.

## 3. Check the result

Open `https://github.com/DJDas-5/AI-ML-Assignments` and confirm that the root `README.md` lists all six assignments.

The supplied GitHub connection can inspect and update existing repositories, but does not expose a create-repository or local-file push action. Creating the empty repository and running the Git push above are therefore the required manual steps.
