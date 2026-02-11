"""
生成AIパスポート試験 学習アプリ
RAG（検索拡張生成）を用いたクイズ出題・解説アプリ
"""

import json
import random
import tempfile
import streamlit as st
import google.generativeai as genai
from pathlib import Path

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate

# ─── ページ設定 ────────────────────────────────────────────────
st.set_page_config(
    page_title="生成AIパスポート試験 学習アプリ",
    page_icon="🤖",
    layout="wide",
)

# ─── カスタムCSS ───────────────────────────────────────────────
st.markdown("""
<style>
    /* 全体のフォント・背景 */
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@300;400;500;700&display=swap');

    .stApp {
        font-family: 'Noto Sans JP', sans-serif;
    }

    /* ヘッダー */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        text-align: center;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        letter-spacing: 0.02em;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        opacity: 0.9;
        font-size: 1rem;
    }

    /* クイズカード */
    .quiz-card {
        background: white;
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 4px 24px rgba(0,0,0,0.08);
        border: 1px solid #eee;
        margin-bottom: 1.5rem;
    }
    .quiz-question {
        font-size: 1.2rem;
        font-weight: 600;
        color: #1a1a2e;
        line-height: 1.8;
        margin-bottom: 1rem;
    }

    /* 結果カード */
    .result-correct {
        background: linear-gradient(135deg, #d4edda 0%, #c3e6cb 100%);
        border: 2px solid #28a745;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .result-incorrect {
        background: linear-gradient(135deg, #f8d7da 0%, #f5c6cb 100%);
        border: 2px solid #dc3545;
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
    }
    .explanation-box {
        background: linear-gradient(135deg, #e8f4fd 0%, #d1ecf1 100%);
        border-left: 4px solid #667eea;
        border-radius: 0 12px 12px 0;
        padding: 1.5rem;
        margin: 1rem 0;
        line-height: 1.8;
    }

    /* サイドバー */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #f8f9ff 0%, #eef0ff 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown h3 {
        color: #4a4e69;
    }

    /* ボタンスタイル */
    .stButton > button {
        border-radius: 12px;
        font-weight: 600;
        padding: 0.6rem 1.5rem;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 16px rgba(102, 126, 234, 0.3);
    }

    /* ステータスバッジ */
    .status-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        font-weight: 500;
    }
    .badge-ready {
        background: #d4edda;
        color: #155724;
    }
    .badge-waiting {
        background: #fff3cd;
        color: #856404;
    }
</style>
""", unsafe_allow_html=True)


# ─── session_state 初期化 ──────────────────────────────────────
def init_session_state():
    defaults = {
        "vector_store": None,
        "documents": None,
        "quiz": None,
        "answered": False,
        "selected_answer": None,
        "pdf_processed": False,
        "quiz_count": 0,
        "correct_count": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ─── モデル自動検出 ─────────────────────────────────────────────
def get_available_model(api_key: str):
    """APIキーで利用可能なGenerateContent対応モデルを動的に検出する"""
    if "detected_model" in st.session_state and st.session_state.detected_model:
        return st.session_state.detected_model

    genai.configure(api_key=api_key)
    preferred = ["flash", "pro"]
    candidates = []
    for m in genai.list_models():
        if "generateContent" in (m.supported_generation_methods or []):
            candidates.append(m.name)

    # flash を優先、次に pro
    for keyword in preferred:
        for name in candidates:
            if keyword in name:
                st.session_state.detected_model = name
                return name

    # フォールバック: 何でもいいので最初の generateContent 対応モデル
    if candidates:
        st.session_state.detected_model = candidates[0]
        return candidates[0]

    return None


# ─── PDF処理 ───────────────────────────────────────────────────
def process_pdf(uploaded_file, api_key: str):
    """PDFを読み込み、テキスト分割→FAISSベクトルストアを構築する"""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", "。", "、", " ", ""],
    )
    split_docs = text_splitter.split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name="intfloat/multilingual-e5-large",
    )
    vector_store = FAISS.from_documents(split_docs, embeddings)

    # 一時ファイルを削除
    Path(tmp_path).unlink(missing_ok=True)

    return vector_store, split_docs


# ─── クイズ生成 ────────────────────────────────────────────────
QUIZ_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """あなたは「生成AIパスポート試験」の出題者です。
提供されたテキスト資料に基づいて、試験対策のための4択クイズを1問作成してください。

以下のルールを厳守してください：
1. 問題は提供されたテキストの内容に基づくこと
2. 4つの選択肢を用意し、1つだけ正解にすること
3. 解説ではなぜその選択肢が正解なのか、他の選択肢がなぜ不正解なのかを簡潔に説明すること
4. 解説にはテキストの関連箇所を引用すること

必ず以下のJSON形式のみで回答してください（マークダウンのコードブロックは使わないでください）：
{{"question": "問題文", "choices": ["選択肢A", "選択肢B", "選択肢C", "選択肢D"], "correct_index": 0, "explanation": "解説文"}}

correct_index は 0〜3 の整数です（0=A, 1=B, 2=C, 3=D）。"""),
    ("human", """以下のテキスト資料に基づいて、クイズを1問作成してください。
毎回異なるトピック・観点から出題してください。

【テキスト資料】
{context}"""),
])


def generate_quiz(vector_store, api_key: str):
    """RAGを用いて4択クイズを生成する"""
    # ランダムな検索クエリでコンテキストを取得
    query_topics = [
        "生成AIの基本概念", "機械学習の仕組み", "ディープラーニング",
        "大規模言語モデル", "プロンプトエンジニアリング", "AIの倫理",
        "著作権と知的財産", "AIのリスクと対策", "自然言語処理",
        "画像生成AI", "AI活用事例", "データの前処理",
        "ファインチューニング", "トランスフォーマー", "AI規制と法律",
        "ハルシネーション", "バイアスと公平性", "AIセキュリティ",
        "責任あるAI", "AIガバナンス", "生成AIの歴史",
        "ChatGPT", "拡散モデル", "強化学習", "転移学習",
    ]
    query = random.choice(query_topics)
    docs = vector_store.similarity_search(query, k=4)
    context = "\n\n".join([doc.page_content for doc in docs])

    # 動的に検出したモデルを使用
    model_name = get_available_model(api_key)
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=api_key,
        temperature=0.7,
    )

    chain = QUIZ_PROMPT | llm
    response = chain.invoke({"context": context})

    # JSONパース
    response_text = response.content.strip()
    # マークダウンのコードブロックが含まれている場合の対処
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:-1])

    quiz_data = json.loads(response_text)
    return quiz_data


# ─── サイドバー ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🔧 設定")
    st.markdown("---")

    # APIキー入力
    st.markdown("#### 🔑 Gemini APIキー")
    api_key = st.text_input(
        "APIキーを入力",
        type="password",
        placeholder="AIza...",
        help="Google AI Studio から取得できます",
        label_visibility="collapsed",
    )

    # APIキー入力時にモデルを自動検出
    if api_key:
        try:
            detected = get_available_model(api_key)
            if detected:
                st.caption(f"🟢 検出モデル: `{detected}`")
            else:
                st.warning("⚠️ 利用可能なモデルが見つかりません")
        except Exception as e:
            st.error(f"❌ モデル検出エラー: {e}")

    st.markdown("---")

    # PDFアップロード
    st.markdown("#### 📄 テキストPDFアップロード")
    uploaded_file = st.file_uploader(
        "公式テキストPDFをアップロード",
        type=["pdf"],
        help="生成AIパスポート試験の公式テキストPDFをアップロードしてください",
        label_visibility="collapsed",
    )

    # PDFの処理
    if uploaded_file and api_key:
        if not st.session_state.pdf_processed:
            with st.spinner("📖 PDFを読み込み中..."):
                try:
                    vector_store, documents = process_pdf(uploaded_file, api_key)
                    st.session_state.vector_store = vector_store
                    st.session_state.documents = documents
                    st.session_state.pdf_processed = True
                    st.success(f"✅ PDF読み込み完了！（{len(documents)}チャンク）")
                except Exception as e:
                    st.error(f"❌ PDFの処理中にエラーが発生しました：{e}")
        else:
            st.markdown(
                f'<span class="status-badge badge-ready">✅ PDF読み込み済み</span>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # 学習統計
    st.markdown("#### 📊 学習統計")
    total = st.session_state.quiz_count
    correct = st.session_state.correct_count
    if total > 0:
        accuracy = correct / total * 100
        st.metric("挑戦数", f"{total}問")
        st.metric("正解数", f"{correct}問")
        st.metric("正答率", f"{accuracy:.0f}%")
    else:
        st.caption("まだクイズに挑戦していません")

    # リセットボタン
    if st.button("🔄 PDFを再読み込み", use_container_width=True):
        st.session_state.pdf_processed = False
        st.session_state.vector_store = None
        st.session_state.documents = None
        st.session_state.quiz = None
        st.session_state.answered = False
        st.session_state.quiz_count = 0
        st.session_state.correct_count = 0
        st.rerun()


# ─── メインコンテンツ ──────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🤖 生成AIパスポート試験 学習アプリ</h1>
    <p>PDFテキストに基づくRAGクイズで効率的に学習しましょう</p>
</div>
""", unsafe_allow_html=True)

# 状態チェック & 警告表示
if not api_key:
    st.warning("🔑 サイドバーからGemini APIキーを入力してください。APIキーは [Google AI Studio](https://aistudio.google.com/apikey) から取得できます。")

if not uploaded_file:
    st.warning("📄 サイドバーから生成AIパスポート試験の公式テキストPDFをアップロードしてください。")

# クイズ生成エリア
if api_key and st.session_state.pdf_processed:
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        generate_btn = st.button(
            "🎲 ランダムクイズを生成",
            use_container_width=True,
            type="primary",
        )

    if generate_btn:
        with st.spinner("🧠 クイズを生成中..."):
            try:
                quiz = generate_quiz(st.session_state.vector_store, api_key)
                st.session_state.quiz = quiz
                st.session_state.answered = False
                st.session_state.selected_answer = None
            except json.JSONDecodeError:
                st.error("❌ クイズの生成に失敗しました。もう一度お試しください。")
            except Exception as e:
                st.error(f"❌ エラーが発生しました：{e}")

    # クイズ表示
    if st.session_state.quiz:
        quiz = st.session_state.quiz
        st.markdown("---")

        # 問題文
        st.markdown(f"""
<div class="quiz-card">
    <div class="quiz-question">📝 {quiz["question"]}</div>
</div>
""", unsafe_allow_html=True)

        # 選択肢
        labels = ["A", "B", "C", "D"]
        choices_display = [f"{labels[i]}. {c}" for i, c in enumerate(quiz["choices"])]

        selected = st.radio(
            "回答を選択してください：",
            options=choices_display,
            index=None,
            disabled=st.session_state.answered,
            label_visibility="collapsed",
        )

        # 回答ボタン
        if not st.session_state.answered:
            col_a, col_b, col_c = st.columns([1, 2, 1])
            with col_b:
                answer_btn = st.button(
                    "✅ 回答する",
                    use_container_width=True,
                    type="primary",
                    disabled=selected is None,
                )

            if answer_btn and selected is not None:
                selected_index = choices_display.index(selected)
                correct_index = quiz["correct_index"]
                is_correct = selected_index == correct_index

                st.session_state.answered = True
                st.session_state.selected_answer = selected_index
                st.session_state.quiz_count += 1
                if is_correct:
                    st.session_state.correct_count += 1

                st.rerun()

        # 結果表示
        if st.session_state.answered:
            correct_index = quiz["correct_index"]
            selected_index = st.session_state.selected_answer
            is_correct = selected_index == correct_index
            correct_label = f"{labels[correct_index]}. {quiz['choices'][correct_index]}"

            if is_correct:
                st.markdown(f"""
<div class="result-correct">
    <h3>🎉 正解！</h3>
    <p>すばらしい！正解は <strong>{correct_label}</strong> です。</p>
</div>
""", unsafe_allow_html=True)
            else:
                selected_label = f"{labels[selected_index]}. {quiz['choices'][selected_index]}"
                st.markdown(f"""
<div class="result-incorrect">
    <h3>😢 不正解</h3>
    <p>あなたの回答: <strong>{selected_label}</strong></p>
    <p>正解は <strong>{correct_label}</strong> です。</p>
</div>
""", unsafe_allow_html=True)

            # 解説
            st.markdown(f"""
<div class="explanation-box">
    <h4>📖 解説</h4>
    <p>{quiz["explanation"]}</p>
</div>
""", unsafe_allow_html=True)

            # 次のクイズボタン
            st.markdown("")
            col_n1, col_n2, col_n3 = st.columns([1, 2, 1])
            with col_n2:
                if st.button("🎲 次のクイズへ", use_container_width=True, type="primary"):
                    st.session_state.quiz = None
                    st.session_state.answered = False
                    st.session_state.selected_answer = None
                    st.rerun()

elif api_key and uploaded_file and not st.session_state.pdf_processed:
    st.info("⏳ PDFを処理しています。サイドバーをご確認ください。")


# ─── フッター ──────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#888; font-size:0.85rem;'>"
    "🤖 Powered by Gemini + LangChain + FAISS ｜ 生成AIパスポート試験 学習アプリ"
    "</p>",
    unsafe_allow_html=True,
)
