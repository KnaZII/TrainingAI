@echo off
echo Starting model training...
echo.

python train_simple.py --dataset_path datasets/instruction_dataset.json --dataset_type instruction --method lora --num_epochs 1 --batch_size 1 --gradient_accumulation_steps 4 --max_length 256

echo.
echo Training completed!
pause
