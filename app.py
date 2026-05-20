"""
Análise de Sentimentos com BERT — Interface Web (Streamlit)
============================================================
Baseado no notebook "Sentimento 2025".

Modelo: nlptown/bert-base-multilingual-uncased-sentiment
Classifica textos em 1 a 5 estrelas (multilíngue, suporta português).

Para rodar localmente:
    pip install -r requirements.txt
    streamlit run app.py
"""

import re
import io
from collections import defaultdict

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from transformers import pipeline

# ──────────────────────────────────────────────────────────────────────────────
# Configuração da página
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Análise de Sentimentos — BERT",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Constantes
# ──────────────────────────────────────────────────────────────────────────────
NOME_MODELO = "nlptown/bert-base-multilingual-uncased-sentiment"

MAPA_ESTRELAS = {
    1: "Muito Negativo 😠",
    2: "Negativo 😞",
    3: "Neutro / Misto 😐",
    4: "Positivo 🙂",
    5: "Muito Positivo 😄",
}

CORES = {
    1: "#d32f2f",
    2: "#f57c00",
    3: "#fbc02d",
    4: "#388e3c",
    5: "#1976d2",
}

FRASES_EXEMPLO = [
    "Estou muito feliz com o atendimento, foi excelente!",
    "O serviço foi horrível, estou muito insatisfeito.",
    "Não sei como me sinto sobre isso.",
    "Foi ok, mas poderia ser melhor.",
    "Péssima experiência, nunca mais compro aqui.",
    "Que móvel excelente! Melhor cadeira que já comprei.",
    "Tudo certo, conforme solicitado.",
]


# ──────────────────────────────────────────────────────────────────────────────
# Funções auxiliares
# ──────────────────────────────────────────────────────────────────────────────
def limpar_frase(texto: str) -> str:
    """Remove espaços extras e ponto final da frase."""
    return texto.strip().rstrip(".")


def extrair_estrelas(label: str) -> int:
    """Extrai o número de estrelas do label do modelo. Ex.: '4 stars' → 4."""
    match = re.search(r"(\d)", label)
    return int(match.group(1)) if match else 3


@st.cache_resource(show_spinner=False)
def carregar_modelo():
    """
    Carrega o pipeline de análise de sentimentos.
    Usa cache_resource para carregar o modelo apenas uma vez por sessão.
    """
    return pipeline(
        "sentiment-analysis",
        model=NOME_MODELO,
        truncation=True,
        max_length=512,
    )


def analisar_frases(analyzer, frases: list[str]) -> list[dict]:
    """Roda o modelo sobre uma lista de frases e retorna os resultados."""
    resultados = []
    for frase in frases:
        try:
            saida = analyzer(frase)[0]
            estrelas = extrair_estrelas(saida["label"])
            resultados.append(
                {
                    "frase": frase,
                    "estrelas": estrelas,
                    "score": saida["score"],
                    "categoria": MAPA_ESTRELAS[estrelas],
                    "score_pct": round(saida["score"] * 100, 2),
                }
            )
        except Exception as e:  # noqa: BLE001
            resultados.append(
                {
                    "frase": frase,
                    "estrelas": None,
                    "score": None,
                    "categoria": f"Erro: {e}",
                    "score_pct": None,
                }
            )
    return resultados


def grafico_barras(contagem: dict) -> go.Figure:
    estrelas = list(range(1, 6))
    totais = [contagem.get(e, 0) for e in estrelas]
    fig = go.Figure(
        go.Bar(
            x=[f"{e}⭐" for e in estrelas],
            y=totais,
            marker_color=[CORES[e] for e in estrelas],
            text=totais,
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Quantidade por Categoria",
        xaxis_title="Estrelas",
        yaxis_title="Quantidade de Frases",
        showlegend=False,
        margin=dict(t=50, b=20, l=20, r=20),
        height=400,
    )
    return fig


def grafico_pizza(contagem: dict) -> go.Figure:
    dados = [(e, contagem.get(e, 0)) for e in range(1, 6) if contagem.get(e, 0) > 0]
    if not dados:
        return go.Figure()
    estrelas = [d[0] for d in dados]
    totais = [d[1] for d in dados]
    fig = go.Figure(
        go.Pie(
            labels=[f"{MAPA_ESTRELAS[e]}" for e in estrelas],
            values=totais,
            marker=dict(colors=[CORES[e] for e in estrelas]),
            textinfo="percent+value",
            hole=0.35,
        )
    )
    fig.update_layout(
        title="Proporção por Categoria",
        margin=dict(t=50, b=20, l=20, r=20),
        height=400,
    )
    return fig


def exibir_resultados(resultados: list[dict]):
    """Renderiza tabela, métricas e gráficos a partir dos resultados."""
    validos = [r for r in resultados if r["estrelas"] is not None]
    if not validos:
        st.warning("Nenhum resultado válido para exibir.")
        return

    contagem = defaultdict(int)
    for r in validos:
        contagem[r["estrelas"]] += 1

    total = len(validos)
    media = sum(r["estrelas"] for r in validos) / total

    # ── Métricas resumo ──
    c1, c2, c3 = st.columns(3)
    c1.metric("Total analisado", total)
    c2.metric("Média de estrelas", f"{media:.2f} ⭐")
    sentimento_geral = MAPA_ESTRELAS[round(media)]
    c3.metric("Sentimento geral", sentimento_geral)

    # ── Gráficos ──
    g1, g2 = st.columns(2)
    g1.plotly_chart(grafico_barras(contagem), use_container_width=True)
    g2.plotly_chart(grafico_pizza(contagem), use_container_width=True)

    # ── Tabela ──
    st.subheader("Resultados detalhados")
    df = pd.DataFrame(validos)[["frase", "estrelas", "categoria", "score_pct"]]
    df.columns = ["Frase", "Estrelas", "Categoria", "Confiança (%)"]
    st.dataframe(df, use_container_width=True, hide_index=True)

    # ── Download CSV ──
    csv = pd.DataFrame(validos).to_csv(index=False, encoding="utf-8-sig")
    st.download_button(
        "⬇️ Baixar resultados (CSV)",
        data=csv.encode("utf-8-sig"),
        file_name="resultados_sentimento.csv",
        mime="text/csv",
    )


def cartao_resultado(r: dict):
    """Exibe um cartão visual para uma única frase analisada."""
    if r["estrelas"] is None:
        st.error(f"Erro ao processar: {r['frase']}")
        return
    cor = CORES[r["estrelas"]]
    st.markdown(
        f"""
        <div style="
            border-left: 6px solid {cor};
            background: rgba(127,127,127,0.06);
            padding: 16px 20px;
            border-radius: 8px;
            margin: 8px 0;">
            <div style="font-size:1.05rem; margin-bottom:6px;">{r['frase']}</div>
            <div style="font-size:1.4rem;">{'⭐' * r['estrelas']}</div>
            <div style="color:{cor}; font-weight:600;">{r['categoria']}</div>
            <div style="opacity:0.7; font-size:0.9rem;">Confiança: {r['score_pct']}%</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Interface
# ──────────────────────────────────────────────────────────────────────────────
st.title("🎭 Análise de Sentimentos com BERT")
st.caption(
    "Modelo multilíngue `nlptown/bert-base-multilingual-uncased-sentiment` — "
    "classifica textos de 1 a 5 estrelas."
)

with st.sidebar:
    st.header("ℹ️ Sobre")
    st.markdown(
        """
        Esta aplicação usa um modelo **BERT** pré-treinado para classificar
        o sentimento de textos em uma escala de **1 a 5 estrelas**.

        **Como usar:**
        1. Escolha uma aba (frase única, várias frases ou arquivo).
        2. Insira o texto.
        3. Clique em **Analisar**.

        O modelo é baixado na primeira execução (~600 MB) e fica em cache.
        """
    )
    st.divider()
    st.markdown("**Escala:**")
    for e in range(1, 6):
        st.markdown(
            f"<span style='color:{CORES[e]}'>{'⭐'*e} — {MAPA_ESTRELAS[e]}</span>",
            unsafe_allow_html=True,
        )

# Carrega o modelo (com indicador de progresso)
with st.spinner("⏳ Carregando modelo BERT... (pode levar 1-2 min na primeira vez)"):
    analyzer = carregar_modelo()

tab1, tab2, tab3 = st.tabs(["📝 Frase única", "📋 Várias frases", "📁 Arquivo .txt"])

# ── Aba 1: frase única ──
with tab1:
    texto = st.text_area(
        "Digite uma frase para analisar:",
        value="Estou muito feliz com o atendimento, foi excelente!",
        height=120,
    )
    if st.button("Analisar frase", type="primary", key="btn_unica"):
        if texto.strip():
            with st.spinner("Analisando..."):
                r = analisar_frases(analyzer, [limpar_frase(texto)])[0]
            cartao_resultado(r)
        else:
            st.warning("Digite uma frase primeiro.")

# ── Aba 2: várias frases ──
with tab2:
    st.markdown("Digite **uma frase por linha**:")
    texto_multi = st.text_area(
        "Frases:",
        value="\n".join(FRASES_EXEMPLO),
        height=200,
        key="multi",
    )
    if st.button("Analisar todas", type="primary", key="btn_multi"):
        frases = [limpar_frase(l) for l in texto_multi.splitlines() if l.strip()]
        if frases:
            with st.spinner(f"Analisando {len(frases)} frase(s)..."):
                resultados = analisar_frases(analyzer, frases)
            exibir_resultados(resultados)
        else:
            st.warning("Digite ao menos uma frase.")

# ── Aba 3: upload de arquivo ──
with tab3:
    st.markdown("Envie um arquivo `.txt` com **uma frase por linha**.")
    arquivo = st.file_uploader("Arquivo de texto", type=["txt"])
    if arquivo is not None:
        conteudo = io.StringIO(arquivo.getvalue().decode("utf-8")).read()
        frases = [limpar_frase(l) for l in conteudo.splitlines() if l.strip()]
        st.info(f"{len(frases)} frase(s) encontrada(s) no arquivo.")
        if st.button("Analisar arquivo", type="primary", key="btn_arquivo"):
            if frases:
                with st.spinner(f"Analisando {len(frases)} frase(s)..."):
                    resultados = analisar_frases(analyzer, frases)
                exibir_resultados(resultados)
            else:
                st.warning("O arquivo não contém frases válidas.")

st.divider()
st.caption("Desenvolvido com Streamlit + Hugging Face Transformers · Sentimento 2025")
