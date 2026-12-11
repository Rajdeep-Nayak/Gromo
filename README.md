# GromoGuide: multilingual sales assistant for GroMo partners

A Streamlit chatbot that helps GroMo partners (field sales agents) answer customer questions and learn to sell eight financial products: credit cards, home loans, demat accounts, savings accounts, loans, investments, credit lines and UPI.

## How it works

1. **Language detection and translation.** The partner can type in English, Hindi or Hinglish. `langdetect` identifies the language and the query is translated to English.
2. **Answer.** Common questions are answered from a curated FAQ knowledge base. Everything else goes to **Gemini 1.5 Flash** with a system prompt focused on product knowledge, objection handling and pitching.
3. **Hindi summary.** The English answer is summarised with **BART (facebook/bart-large-cnn)** and translated to Hindi.
4. **Voice.** The Hindi summary is read aloud with **gTTS**, so partners can listen on the go.
5. **Signals.** Simple sentiment (TextBlob) and product-interest extraction are shown alongside each answer.

## Stack

Python · Streamlit · Google Gemini · Hugging Face Transformers (BART) · langdetect · deep-translator · gTTS · TextBlob

## Run locally

```bash
pip install -r requirements.txt
mkdir -p .streamlit
cat > .streamlit/secrets.toml <<'TOML'
[gcp]
google_api_key = "YOUR_GEMINI_API_KEY"
TOML
streamlit run streamlit_app.py
```

`secrets.toml` is git-ignored. Never commit API keys.
