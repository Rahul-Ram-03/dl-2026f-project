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
By default, these directories have been ignored because of the potentially large file sizes: `checkpoints`, `data` and, `models`. Please create these dirs in your project.<br><br>
Please use relative paths (<code>./checkpoints/model1/checkpoint1...</code>) instead of fixed paths.<br><br>
Create a local copy of `hyperparams.json` called `hyperparams-local.json` and use that for local testing. Modify `hyperparams.json` if and only if the (changes to the) param values have been agreed upon.<br><br>
Similarly, please create a local copy of the `requirements.txt` file called `requirements-local.txt`. Modify that file for your local changes and modify the "shared" file only if the new/updated packages don't break the code.