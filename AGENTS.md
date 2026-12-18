# tiger — メモ（エージェント向け）

USI将棋AI。`bin` クレートのみ（エントリポイントは `src/main.rs`、lib レーベルは無い）。
README / PR.md は紹介文で手順は書かれていない。

## 構成・アーキテクチャ

- **依存は同階層の別gitリポジトリ**（Cargo.toml の path deps）:
  `../nncombinator`（NNライブラリ＝型状態DSL）、`../simdoperator`（SIMD抽象）、
  `../USIAgent`（USIプロトコル・盤面）、`../packedsfen`、`../shogi_dataloader`。
  いずれも tiger とは別リポジトリ。`opencode.jsonc` は **nncombinator / simdoperator の編集を拒否**する
  （読み取りは可）。それらのトレイト・変換実装が足りない場合は、ユーザーがそちらで別途変更・公開する。
- **評価経路は2系統**: GPU(f32, `feature = "cuda"`, 学習用) と CPU/SIMD(量子化 i16/i8, 対局用)。
  `data/nn.bin` に **f32 の重み**が保存され、ロード時に `nn.quantization(&mut p)?`（`EvalutorCreator::create`）で
  i16/i8 ネットワークに量子化する。CUDA 側は `src/kernel.cu` + `src/kernel.rs`(`extern "C"`)、build.rs が nvcc で静的lib化。
  **量子化(i16/i8)経路は CPU/SIMD 専用**（`src/device/simd.rs`）で、`kernel.cu` は f32/f64 のみ。
  蓄積型の種類を変えても `kernel.cu` / `kernel.rs` に反映は不要。
- **蓄積値の型が設計の要**:
  `DeviceFeatureTransformEvaluation::Output = Arr<i32,{NO*2}>`（無スケーリング蓄積）、
  `DeviceFeatureTransformEvaluationScaling::ScaledOutput = Arr<i8,{NO*2}>`（次層への入力）。
  この具体型 `Arr<i32,{256*2}>` が **計52箇所（search.rs 29・nn.rs 9・player.rs 8・main.rs 6）にハードコード**されている
  （`PartialForward<…>` 境界、関数シグネチャ、`GameState` 風のフィールド）。蓄積型の種類を変えたら全箇所の追従が必要。
- NNグラフは `src/nn.rs` の `EvalutorCreator::create` でビルダ連鎖（`try_add_layer(|l| …Builder::new().build(l, &device))`）
  により組み立てられ、冒頭の `DiffInputLayer<i8, HalfKP<…>, …>` の型注釈（PhantomData）が型を固定する。

## コマンド

- 開発時のチェック: `cargo check --all-targets`
- CPUのみ（cuda無効）: `cargo check --all-targets --no-default-features`
  ただし学習(`--kifudir`)は `main.rs` で `#[cfg(not(feature = "cuda"))] { unimplemented!() }` なので動かない。
- 製品ビルドは **`build.bat`（Windows）/ `build.sh`** を使う。`RUSTFLAGS=-C target-cpu=native` を設定してから
  `cargo build --release` する。`LANES_F32 / LANES_F64` は `cfg(target_feature = "avx512f" / "avx2")` で切り替わるため、
  フラグ無しの check とは通るコードが違う。**SIMD周りの変更後は native フラグ付きでも check すること**。
- CUDA feature のビルドには `CUDA_PATH`（nvcc と cl.exe）が必須。`CUDA_PATH` が未設定だと build.rs は
  `src/kernel.cu` のコンパイルを**黙ってスキップ**し、リンクで未定義シンボルになる。
- kernel だけ作り直す: `kernel.bat`（Windows は `-arch=sm_70` 固定 / Linux 側 build.rs は gencode で sm_72・80・86・87）。

## 検証

- テストは1件だけ: `cargo test --bin tiger test_perft_and_evaluation -- --nocapture`
  （perft + 評価のスループット確認。**assertion は無く、経過時間の print のみ**＝スモーク/ベンチ）。
  profile.test が `opt-level=3` + `lto="fat"` なのでビルドが遅い。
- このテストは **CWD に `settings.toml` と `data/nn.bin` を必要とする**。どちらも gitignore 済みなので、
  クローン直後の環境では実行できない（`opencode.jsonc` も同様＝設定類はローカルのみ）。
- 学習: `cargo run --release -- --kifudir <dir> [--yaneuraou | --hcpe] [--maxepoch N]`
  （事前に `logs/` ディレクトリが必要。モデルは `data/nn.bin`、最適化状態は `data/progress.bin` に保存され、
  中断からの再開は `<kifudir>/checkpoint.toml` を使う）
- 評価一致率テスト: `cargo run --release -- --eval <dir> [--yaneuraou]`
  テストデータは `<dir>/tests/*.bin|.hcpe` を読む。勝敗一致率とMAEが出力され、**量子化まわりの成否はここで判断する**
  （コミットメッセージの「match rate」がこれを指す）。
- 引数なしで起動すると USI エンジンになる。`settings.toml` と `data/nn.bin` は CWD 基準なので、
  **リポジトリルートで実行する**こと。

## ツールチェーン / Rust の落とし穴

- nightly 必須（`rust-toolchain`）+ crate ルートに `#![feature(generic_const_exprs)]`。
  const-generic の長さを使う where 句には `[(); NO*2]: Sized` マーカーが必要。
- nightly では新トレイトソルダが既定で有効になり、この crate では coherence に戻される（E0271 / E0599 が
  実際の impl と異なって見えることがある）。
- simdoperator の `Vector` / `VectorMut` の変換は **スライス（`&[T]`, `&[T;N]`）からのみ**実装されており、
  `Arr<..>` からの `TryFrom` は存在しない → 境界に `TryFrom<&'a Arr<…>>` は書けない。
- 同じく simdoperator の impl は単一ライフタイム（`impl<'a> TryFrom<&'a mut [T]> for VectorMut<'a,T,N,BE>`）なので、
  `'a` と `'b` に分離した `for<'a,'b> …: TryFrom<&'b mut […]>` 形式の境界は満たせない。

## コミット・スタイル

- コミットメッセージは英語の全文（“Changed …”, “Bug Fixes …”, “Performance Tuning …” のように種類＋意図を書く）。
  **わざとコンパイルが通らない状態でコミットする場合は、末尾に `To Do:` で残作業を書く**
  （この場合、次のセッションはその To Do から始める）。
- CI・rustfmt 設定は無い。既存の密な where 句スタイル（1条件1行）を維持し、無関係な整形はしない。
  コメントは英語、ユーザー向け文字列（`ApplicationError` のメッセージや `println!` 出力）は日本語に書く。

## To Do（対応済み・学習機での検証待ち）

- **`learning.rs::start_read_stdinput_thread` に break を追加**（2026-12-19 実装済み・`cargo check --all-targets` 通過）。
  `Ok(None)` は quit なしで break、`Err` は notify_quit=true 後に break。学習機で再ビルドし、
  log.txt が肥大しないこと・`</dev/null` でコアが空回りしないことを確認したら本項目を削除すること。
- 経緯（2026-12-18 実害確認）: stdin が壊れた状態では `Err` を返し続けて `logs/log.txt` が無限に肥大していた。
  `</dev/null` 時は `Ok(None)` の空ループで CPU コア1個を学習終了まで回し続ける。
  - 修正方針（2026-12-18 合意・確定）: `Err` は notify_quit=true を立てた**後**に break、`Ok(None)` は quit させずに break でスレッドを終了させる。
    なお `USIStdInputReader::read()` の `Ok(None)` は EOF（`read_line` が0バイトを返した場合）のみで発生し、空行は `Some("")` で届くことは
    `../USIAgent/src/input.rs` で確認済み。よって None 時の break は「コマンド受信待受けの終了」であり学習継続には影響しない。
  - **`notify_quit=true` の挙動自体は意図的なフェイルセーフなので変更しないこと**（制御チャネル喪失時に学習を止める仕様）。
  - nohup 運用は当面 `< /dev/null`（fd0=/dev/null）で回避済み。この運用を変えない限り即終了問題は再発しない。

## このマシンの環境

- `git` が PATH に無い → `& "C:\Program Files\Git\bin\git.exe" -C F:\source\Rust\tiger …` で呼ぶ。
- shell は pwsh: `head` 等は使えない。`Select-String` に `-Recurse` / `-Unique` は無く、
  `Get-ChildItem -Recurse src -Include *.rs | Select-String "…"` の形が必要。
