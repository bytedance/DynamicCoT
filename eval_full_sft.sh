if [ ! -f "./tmp.txt" ]; then
    pip3 install -e ".[torch,metrics,deepspeed]"
    pip3 install transformers==4.49.0
    pip3 install vllm==0.7.3 --user
    touch ./tmp.txt
fi
export WANDB_PROJECT=dynamiccot
MODEL_PATH=$1
SOURCE_PATH=$2

python3 scripts/vllm_infer.py \
    --model_name_or_path ${MODEL_PATH} \
    --template qwen2_vl \
    --dataset_dir data \
    --dataset mmkp_test \
    --cutoff_len 2048 \
    --max_samples 100000 \
    --save_name ${MODEL_PATH}/predict/generated_predictions.jsonl \
    --max_new_tokens 2048 \
    ${@:3}

python3 scripts/parse_kp.py \
    ${MODEL_PATH}/predict/generated_predictions.jsonl

python3 scripts/kp_pred_evaluate_func.py \
    -pred ${MODEL_PATH}/predict/generated_predictions.txt \
    -src ${SOURCE_PATH}