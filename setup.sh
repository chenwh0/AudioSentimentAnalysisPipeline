
#!/bin/bash
cd t2

set -e

echo "Installing system dependencies..."

sudo apt update
sudo apt install -y python3 python3-pip python3-venv git curl unzip

echo "Creating Python environment..."

python3 -m venv .venv
source .venv/bin/activate

echo "Upgrading pip..."

python -m pip install --upgrade pip

echo "Installing project requirements..."

python -m pip install -r requirements.txt

echo "Installing Jupyter kernel..."

python -m ipykernel install --user \
    --name t2 \
    --display-name "Python (T2)"

echo "Setup complete!"
echo "Activate with: source .venv/bin/activate"
echo "Start Jupyter with: jupyter lab --no-browser --ip=0.0.0.0 --port=8888"

chmod +x run_python.sh

cp .env.example .env
echo "Fill out your own credentials in .env"

cd ~/t2

source .venv/bin/activate

jupyter lab --no-browser --ip=0.0.0.0 --port=8888

