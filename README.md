# DP.TP Tester

這是一個在 Slurm cluster 上自動測試 vLLM `data_parallel_size`(DP)與
`tensor_parallel_size`(TP)各種組合效能表現的 CLI 工具。你只要告訴它要
測哪個 model、有多少 GPU、想測哪些 GPU 分組大小,它就會自動把每個合法
的 DP/TP 組合一個一個送進 Slurm 跑、起 vLLM server、跑 benchmark、收
結果、最後彙整成摘要檔讓你比較哪種 layout 最好。

## 這支程式幫你做什麼

1. **列出候選組合**:依據你選的 GPU group size,自動產生所有滿足
   `DP × TP = group size` 的候選(例如 4 GPUs 會產生 DP=1/TP=4、
   DP=2/TP=2、DP=4/TP=1 三組)。
2. **產生 Slurm job 腳本**:每個候選都會依據內建模板(改寫自 `ref.sh`)
   產生一份 sbatch 腳本,內含起 vllm server、等 health、跑
   `vllm bench serve`、收結果的完整流程。
3. **依序送 job、不並行送**:一次只送一個候選,等它跑到結束、把結果檔
   收回來,才送下一個。某個候選失敗就記下失敗原因、繼續跑下一個,不會
   中止整個 run。
4. **輪詢 Slurm 狀態**:送出後用 `sacct` 定期查 job 狀態,跑完才往下走。
5. **收集與彙整**:解析 vLLM 產生的結果 JSON(req/s、tok/s、TTFT、TPOT、
   ITL 等),寫成機器可讀(JSON)及人可讀(Markdown 表)的摘要。每跑
   完一個候選就更新一次摘要,中途殺掉也還有部分結果。

## 你要準備什麼

### 1. 機器與帳號環境
- 一台能跑 `sbatch`、`sacct`、`scancel`、`squeue`、`sinfo` 的 Slurm
  login/submit node。
- 計算節點上要有已裝好的 vLLM(預設路徑 `$HOME/vllm/.venv`),且版本
  支援 `vllm bench serve --save-result`。本工具已在 vLLM 0.23 驗證。
- Node.js >= 20(本工具用在 login node 上送 job)。

### 2. 自備的檔案
- **ShareGPT 資料集檔案**(若用預設的 `sharegpt` dataset):一份
  `ShareGPT_V3_unfiltered_cleaned_split.json` 檔。把它放在工具安裝目錄
  下的 `data/` 子目錄即可;沒放也可以,跑 `run` 時程式會問你要不要直接
  從 HuggingFace 下載到那個位置。也可以用 `--dataset-path` 直接指定任
  意路徑。
- **(選用)自己的 JSON config 檔**:如果你不想每次打一長串 CLI 參數,
  可以寫一個 JSON 檔把所有設定寫死,跑 `run` 時用 `--config <path>`
  載入。CLI 旗標會覆蓋檔案值,所以要混用也可以。JSON 的格式就是
  model、totalGpus、groupSizes、Slurm 資源、vLLM server 參數、benchmark
  設定、輸出目錄這幾個區塊(可以參考跑 `--dry-run` 產生的
  `config.json` 當範本)。

不用事先準備 sbatch 範本,程式會自己產生。

## 安裝

```bash
git clone <repo> dp-tp-tester
cd dp-tp-tester
npm install
npm run build
```

跑起來看 help:

```bash
node dist/cli.js --help
```

## 怎麼用

### 第一步:先看會跑哪些候選(不送 job)

```bash
node dist/cli.js list \
  --model google/gemma-3-12b-it \
  --total-gpus 8 --group-sizes 2,4,8
```

這只會在螢幕列出所有候選組合,不送任何 job。可以先確認設定合不合理。

### 第二步:先 dry-run 看 sbatch 長相

```bash
node dist/cli.js run \
  --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --output-dir /tmp/out --dry-run
```

`--dry-run` 只會在 `<output-dir>/runs/<timestamp>/jobs/` 寫出 sbatch
腳本,不送 Slurm。可以打開來檢查內容是否正確再正式送。

### 第三步:正式送 job

```bash
# 短 job 可以前景跑(程式會持續輪詢 Slurm 直到全部候選跑完)
node dist/cli.js run \
  --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --time-limit 00:30:00 \
  --cpus-per-task 12 --mem 96G --output-dir /tmp/out

# 長 job 建議丟背景,避免佔住 terminal
nohup node dist/cli.js run \
  --model google/gemma-3-12b-it --total-gpus 8 --group-sizes 2 \
  --num-prompts 50 --time-limit 00:30:00 \
  --cpus-per-task 12 --mem 96G --output-dir /tmp/out \
  > /tmp/out.log 2>&1 &
```

### 其它輔助指令

- 驗證一份 JSON config 是否合法並列出它會跑哪些候選:
  ```bash
  node dist/cli.js validate-config --config my.json
  ```
- 從 JSON config 直接生成某個候選的 sbatch 檔(不送 Slurm):
  ```bash
  node dist/cli.js sbatch --config my.json --candidate g4-dp2-tp2 --out /tmp/x.sbatch
  ```

## 跑完會得到什麼

每次 run 會在 `--output-dir` 下建立 `runs/<timestamp>/` 一個目錄,裡面
有:

- `config.json`:這次 run 用到的完整設定(凍結快照),別人拿到可以重現。
- `summary.json`:每個候選的結果摘要(機器可讀),含狀態、Slurm job ID、
  啟動時間、各項指標。
- `summary.md`:人可讀的 Markdown 表格,欄位有候選名、DP/TP、狀態、
  startup 秒數、req/s、tok/s、mean TTFT 等。可以直接 `cat` 或貼到
  Markdown 看板。
- `jobs/<candidate>.sbatch`:這個候選實際送給 Slurm 的腳本(留底)。
- `logs/<candidate>.log`:Slurm 的 stdout + stderr,包含 vLLM 啟動訊息、
  GPU 資訊、benchmark 過程與啟動秒數。
- `raw/<candidate>.json`:vLLM `--save-result` 產生的原始結果檔,包含所有
  細節指標;程式會再解析這個檔填入 `summary.json`。

每跑完一個候選就會更新 `summary.*`,所以中途中斷或某個候選失敗也不會
掉前面已完成的結果。

## 重要參數

| 參數 | 預設 | 說明 |
|---|---|---|
| `--model` | (必填) | HuggingFace model ID 或本地路徑 |
| `--total-gpus` | (必填) | 你總共有多少 GPU(group size 不能超過此值) |
| `--group-sizes` | `2,4,8` | 想測的 GPU 分組,逗號分隔 |
| `--partition` | `dev` | Slurm partition |
| `--account` | `ACD114087` | Slurm 帳號 |
| `--time-limit` | `01:00:00` | 每個 job 的時間上限 |
| `--cpus-per-task` | `32` | 見下方 CPU/GPU 限制說明 |
| `--mem` | `128G` | 每個 job 記憶體上限 |
| `--num-prompts` | `1000` | benchmark 送幾個 prompt |
| `--max-concurrency` | `256` | 同時最多在跑的 request |
| `--request-rate` | `inf` | `inf` 或每秒送幾個 request |
| `--output-dir` | 當前目錄 | run 結果會寫到這裡的 `runs/<timestamp>/` |

完整選項見 `node dist/cli.js --help`。

## 本 cluster 的 CPU/GPU 限制(一定要調整)

預設的 `--cpus-per-task 32` 是延續 `ref.sh` 給 4-GPU、每張 GPU 至少 8
CPU 的環境用的。本 cluster 的 `dev` partition 強制 **每張 GPU 12 CPU**,
所以一個 2-GPU job 的單節點 CPU 上限是 24,送 32 會被 `sbatch` 直接
拒絕:

```
sbatch: error: ERROR: CPU per node specification of 32 exceeds the limit (2 * 12).
```

公式:`cpus-per-task × group-size ≤ 單節點 CPU 上限`。本 cluster:
- 2-GPU job → `--cpus-per-task 12`(12×2=24 ✓)
- 4-GPU job → `--cpus-per-task 6`(6×4=24 ✓)
- 8-GPU job → 視節點 CPU 數而定,用 `sinfo` 查一下再算

`--mem 128G` 對 2-GPU job 在本 cluster 也可能較緊,可降為 `--mem 96G`。

## 預設的 DP/TP 候選組合

- 2 GPUs → DP=1 TP=2、DP=2 TP=1
- 4 GPUs → DP=1 TP=4、DP=2 TP=2、DP=4 TP=1
- 8 GPUs → DP=1 TP=8、DP=2 TP=4、DP=4 TP=2、DP=8 TP=1

輸入其它 group size(例如 16)會自動列舉所有 `DP × TP = groupSize` 的
組合。

## 怎麼自己寫 JSON config

最簡單的方式:先跑一次 `--dry-run`,打開 `runs/<timestamp>/config.json`
複製下來當範本,改 model、GPU 數、Slurm 資源、benchmark 設定、輸出路徑,
存成自己的 `my.json`,之後就只要:

```bash
node dist/cli.js run --config my.json
# 想再覆蓋一兩個值也行:
node dist/cli.js run --config my.json --num-prompts 100 --output-dir /tmp/quick
```

## 開發

如果想自己改這支程式:

```bash
npm install
npm run typecheck   # 型別檢查
npm test            # 單元測試
npm run build       # 編譯到 dist/
npm run dev <args>  # 不編譯直接用 tsx 跑
```

更詳細的開發規則見 `AGENTS.md`,完整產品規格見 `spec.md`,實測過程與注意
事項見 `docs/validation-report.md`。

## 目前狀態

- ✅ CLI 核心:候選生成、sbatch 產生、依序送 job、Slurm 輪詢、結果收集
  與彙整。
- ✅ 已在本 cluster 以 2-GPU ShareGPT run 做過端到端驗證。
- 🚧 TUI(setup / 候選預覽 / 執行進度 / 結果排序)尚未實作,CLI 是未來
  TUI 要包住的底層。