# LLM RAG ファインチューニングプラットフォーム

RAG の検索と、ファインチューン前後の比較を Streamlit で並べる試作です。本番の学習基盤ではなく、モデルの呼び出し先と評価用データは利用者が用意します。

このリポジトリは、RAG（Retrieval-Augmented Generation）を活用した検索システムと、様々な生成AIモデルのファインチューニング結果を表示するプラットフォームを提供します。

## 機能

- **RAGベースの検索**: ドキュメントからの関連情報検索とLLMによる回答生成
- **マルチモデルサポート**: 複数の生成AIモデルを利用した推論とファインチューニング
- **ファインチューニング管理**: モデルのファインチューニングプロセスの設定と実行
- **パフォーマンス評価**: ファインチューニング前後のモデルパフォーマンス比較
- **インタラクティブUI**: Streamlitを使用した使いやすいPythonベースのUI

## セットアップ

### 前提条件

- Python 3.8以上
- pip

### インストール方法

```bash
# リポジトリのクローン
git clone https://github.com/kekeke29341/llm_rag_finetune_platform.git
cd llm_rag_finetune_platform

# 仮想環境の作成と有効化
python -m venv venv
source venv/bin/activate  # Windowsの場合: venv\Scripts\activate

# 依存パッケージのインストール
pip install -r requirements.txt
pip install -e .
```

## 使い方

### アプリケーションの起動

```bash
cd app/frontend
streamlit run app.py
```

ブラウザで http://localhost:8501 にアクセスしてアプリケーションを利用開始できます。

### 基本的な使い方

1. **ドキュメントのインデックス作成**:
   - 「データ管理」ページでドキュメントをアップロード
   - インデックス作成ボタンをクリックして埋め込みを生成

2. **RAG検索の実行**:
   - 「検索」ページでクエリを入力
   - モデルを選択して検索を実行

3. **モデルのファインチューニング**:
   - 「ファインチューニング」ページでベースモデルを選択
   - トレーニングデータをアップロードまたは選択
   - ハイパーパラメータを設定してトレーニング開始

4. **結果の比較**:
   - 「結果比較」ページで複数のモデルを選択
   - 評価指標を確認し、パフォーマンスを比較

## アーキテクチャ

このプラットフォームは以下のコンポーネントで構成されています：

- **フロントエンド**: Streamlitベースのインタラクティブなユーザーインターフェース
- **RAGエンジン**: ドキュメント処理、埋め込み生成、関連情報検索
- **モデル管理**: 各種生成AIモデルのロード、推論、ファインチューニング
- **評価システム**: モデルのパフォーマンス測定と可視化

## 貢献方法

1. このリポジトリをフォーク
2. 新しいブランチを作成 (`git checkout -b feature/amazing-feature`)
3. 変更をコミット (`git commit -m 'Add some amazing feature'`)
4. ブランチにプッシュ (`git push origin feature/amazing-feature`)
5. プルリクエストを作成

## ライセンス

MITライセンスの下で配布されています。詳細は [LICENSE](LICENSE) ファイルを参照してください。

## 問い合わせ

質問や提案がある場合は、Issueを作成するか、[your-email@example.com](mailto:your-email@example.com)までご連絡ください。
