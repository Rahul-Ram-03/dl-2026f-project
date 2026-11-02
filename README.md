## Repo structure

```
.
+-- checkpoints
|
+-- data
|
+-- models
|
+-- utils
|
+-- .gitignore
|
+-- hyperparams.json
|
+-- README.md
|
+-- requirements.txt
```
### DO NOT USE AI
Please run the command `sh setup.sh` (on linux/mac) or `.\setup.ps1` (on windows) as your first step.<br><br>
Please use relative paths (<code>./checkpoints/model1/checkpoint1...</code>) instead of fixed paths.<br><br>
Use `hyperparams-local.json` for local testing. Modify `hyperparams.json` if and only if the (changes to the) param values have been agreed upon.<br><br>
Similarly, modify `requirements-local.txt` for your local changes and modify the "shared" file only if the new/updated packages don't break the code.<br><br>