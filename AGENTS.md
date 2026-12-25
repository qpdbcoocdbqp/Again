# AGENTS.md

## 驗證
- `scripts/verify.sh`（Git Bash）：Rust 測試（缺 `data/` 會失敗）、`clippy -D warnings`、自我測試 smoke（開遊戲視窗，要 GPU）、ruff、lint-imports、mypy、pytest。回報完成前要跑，並附上輸出。
- Python 一律用 `~/.venv`，不要在專案裡建 `.venv`。

## 爆破遊戲（只有 Rust 版）
- 程式在 `native/`：`boom-core`（物理、glb 匯入、碎裂）、`boom-app`（Bevy 遊戲）、`boom-sim`（`import`：任意 glb 轉成遊戲資料）。
- 啟動：`cd native && cargo run --release -p boom-app [scene.json]`。改了程式要先 `cargo build --release`，`cargo test` 不會重建執行檔。
- 網頁版和 Blender 版已移除，不要加回來，也不要用 Blender 執行遊戲（太慢）。
- 錄影要可重現：同一個種子要產生相同影格，改 `boom-core` 的亂數或運算順序要特別小心。

## 資料
- 素材在 `data/<asset>/boom/{physics.json,pieces.glb}`，被 gitignore，可重新下載。
- worktree 裡沒有 `data/`：設 `BOOM_DATA=<主 checkout>/data`。
- 遊戲的 Library 透過 `python -m app.boom.library_cli` 下載素材，`app/boom/prepare.py` 從 USD 前處理，這兩個 Python 檔要保留。

## 自我測試（環境變數，啟動 boom-app 時設定）
- `BOOM_SHOTS`、`BOOM_FX_SHOTS=<目錄>`：自動截圖；`BOOM_PERF`、`BOOM_BENCH`：效能；`BOOM_DRIVE`：自動操作；`BOOM_AUDIO=0`：靜音。
- 視窗一建立就送到其他視窗底下（`boom-app/src/bottom.rs`），不搶焦點。會開遊戲的測試一律在背景執行，不要蓋住使用者的視窗。

## 不要碰
- `colab_quantize_flito.ipynb`（未納入版控）、`flito_lite/` 下逐字切片的第三方目錄（見 `pyproject.toml`）。
- `native/dev/` 不在版控裡。
- commit 訊息不加 `Co-Authored-By`。
