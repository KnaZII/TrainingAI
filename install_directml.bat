@echo off
echo Installing DirectML support for AMD GPU...
echo.

echo Step 1: Installing torch-directml...
pip install torch-directml

echo.
echo Step 2: Installing other requirements...
pip install -r requirements_directml.txt

echo.
echo Step 3: Testing DirectML installation...
python -c "import torch_directml; print('DirectML available:', torch_directml.is_available()); print('Device:', torch_directml.device() if torch_directml.is_available() else 'None')"

echo.
echo Installation completed!
echo You can now use: python train_directml.py --dataset_path datasets/instruction_dataset.json
pause
