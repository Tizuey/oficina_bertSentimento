# 🎭 Análise de Sentimentos com BERT

Aplicação web em **Streamlit** que classifica o sentimento de textos em uma escala de **1 a 5 estrelas**, usando o modelo BERT multilíngue [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment).

Baseada no notebook *Sentimento 2025*.

## ✨ Funcionalidades

- **Frase única** — análise individual com cartão visual.
- **Várias frases** — uma por linha, com gráficos de distribuição (barras + pizza).
- **Upload de arquivo `.txt`** — analisa todas as linhas de um arquivo.
- Métricas resumo (total, média de estrelas, sentimento geral).
- Exportação dos resultados em **CSV**.

## 📊 Escala de classificação

| Estrelas | Categoria |
|----------|-----------|
| ⭐ | Muito Negativo 😠 |
| ⭐⭐ | Negativo 😞 |
| ⭐⭐⭐ | Neutro / Misto 😐 |
| ⭐⭐⭐⭐ | Positivo 🙂 |
| ⭐⭐⭐⭐⭐ | Muito Positivo 😄 |

## 🚀 Rodar localmente

```bash
git clone https://github.com/SEU_USUARIO/SEU_REPO.git
cd SEU_REPO

pip install -r requirements.txt
streamlit run app.py
```

A aplicação abre em `http://localhost:8501`. O modelo (~600 MB) é baixado na primeira execução e fica em cache.

## ☁️ Deploy no Streamlit Community Cloud

1. Suba este repositório para o **GitHub** (público).
2. Acesse [share.streamlit.io](https://share.streamlit.io) e faça login com o GitHub.
3. Clique em **New app**, selecione o repositório, branch `main` e o arquivo `app.py`.
4. Clique em **Deploy**.

> A primeira inicialização demora alguns minutos enquanto o modelo é baixado. Como o Streamlit Cloud roda em CPU, a inferência leva alguns segundos por frase — normal.

## 📁 Estrutura

```
.
├── app.py                  # Aplicação Streamlit
├── requirements.txt        # Dependências
├── Opinioes2.txt           # Arquivo de exemplo
├── .streamlit/
│   └── config.toml         # Tema da interface
├── .gitignore
└── README.md
```

## 🛠️ Tecnologias

- [Streamlit](https://streamlit.io) — interface web
- [Hugging Face Transformers](https://huggingface.co/docs/transformers) — pipeline de NLP
- [PyTorch](https://pytorch.org) — backend de inferência
- [Plotly](https://plotly.com/python/) — gráficos interativos

---
*Sentimento 2025*
