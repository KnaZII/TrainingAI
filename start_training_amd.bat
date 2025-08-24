@echo off
echo Starting model training with DirectML (AMD GPU)...
echo.

echo Installing DirectML if not already installed...
pip install torch-directml --quiet

echo.
echo Starting training...
python train_directml.py --dataset_path datasets/instruction_dataset.json --dataset_type instruction --method lora --num_epochs 2 --batch_size 2 --gradient_accumulation_steps 8 --max_length 256

echo.
echo Training completed!
pause
