echo "now target host is {$host}"
dataset="./ShareGPT_V3_unfiltered_cleaned_split.json"
MODEL="${MODEL:-google/gemma-3-12b-it}"
vllm bench serve \
	--backend vllm \
	--model "$MODEL" \
	--base-url http://$host:8000 \
	--endpoint /v1/completions \
	--dataset-name sharegpt \
	--dataset-path $dataset\
	--num-prompts 1000

