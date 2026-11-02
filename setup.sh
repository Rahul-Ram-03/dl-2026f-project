mkdir src
mkdir utils
mkdir checkpoints
mkdir data
mkdir models
touch hyperparams-local.json
touch requirements-local.txt
python3 -m venv .venv
source ./.venv/bin/activate

# Source - https://stackoverflow.com/a/27691578
# Posted by Digisec, modified by community. See post 'Timeline' for change history
# Retrieved 2026-11-02, License - CC BY-SA 3.0

if [[ -z "$VIRTUAL_ENV" ]]; then
    echo "venv not activated"
else
    pip install -r requirements.txt
    echo "Installed packages:"
    pip freeze
fi
