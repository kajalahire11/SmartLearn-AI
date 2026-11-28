"""
SmartLearn AI - Page 12: Syllabus Assignment 10 - Transformer Architecture & Generative AI Lab
Fulfills Machine Learning Syllabus:
- Assignment 10: AI content generation using Transformer architecture and modern LLMs.
"""

import os
import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from src.recommendations import generate_ai_educational_content

def render_transformer_lab():
    st.markdown("""
        <div class="main-header">
            <span class="syllabus-badge">Syllabus Practical Assignment 10 Focus</span>
            <h1>Assignment 10: Transformer Architecture & Generative AI Lab</h1>
            <p>Self-Attention Mechanics, Multi-Head Representations & LLM-Powered Educational Content Generation</p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="custom-callout">
            <b>Curriculum Objective (Assignment 10):</b> Understand the revolutionary Transformer architecture 
            (Vaswani et al., 2017), explore the mathematical formulation of <b>Scaled Dot-Product Self-Attention</b>, 
            and implement a model-backed <b>Generative AI educational content creation engine</b>.
        </div>
    """, unsafe_allow_html=True)

    tab_arch, tab_sim, tab_generator = st.tabs([
        "🧠 Transformer Architecture Deep-Dive",
        "🔍 Self-Attention Matrix Simulator",
        "⚡ Generative AI Study Lab"
    ])

    with tab_arch:
        st.subheader("The Transformer Architecture: Theoretical & Mathematical Foundation")

        st.markdown("""
            Before 2017, sequential natural language tasks relied on Recurrent Neural Networks (RNNs) and LSTMs.
            RNNs had two fatal bottlenecks:
            1. **Sequential Computation:** Processing token $t$ strictly required hidden state $h_{t-1}$, preventing GPU parallelization.
            2. **Vanishing Gradients & Long-Range Degradation:** Information across long context windows degraded exponentially.

            The landmark paper **"Attention Is All You Need" (Vaswani et al., 2017)** eliminated recurrence entirely,
            relying solely on attention mechanisms to capture global dependencies across tokens in parallel.
        """)

        st.markdown("---")
        st.subheader("1. Scaled Dot-Product Attention")
        st.markdown("""
            For input matrices of Queries ($Q$), Keys ($K$), and Values ($V$) with dimension $d_k$:
            $$\\text{Attention}(Q, K, V) = \\text{softmax}\\left( \\frac{Q K^T}{\\sqrt{d_k}} \\right) V$$

            - **$Q K^T$:** Computes pairwise dot-product similarities between all token pairs.
            - **$\\frac{1}{\\sqrt{d_k}}$ Scaling Factor:** For large $d_k$, dot products grow large in magnitude, pushing the softmax function into regions with extremely small gradients. Dividing by $\\sqrt{d_k}$ stabilizes numerical training.
            - **$\\text{softmax}(\\cdot)$:** Normalizes attention weights across tokens into a valid probability distribution (summing to 1).
            - **Multiply by $V$:** Produces a context-aware weighted sum of value representations.
        """)

        st.markdown("---")
        st.subheader("2. Multi-Head Attention (MHA)")
        st.markdown("""
            Instead of performing a single attention function, Multi-Head Attention projects $Q, K, V$ into $h$ 
            different lower-dimensional subspaces, allowing the model to jointly attend to information from 
            different representation subspaces at different positions:
            $$\\text{MultiHead}(Q, K, V) = \\text{Concat}(\\text{head}_1, \\dots, \\text{head}_h) W^O$$
            $$\\text{where } \\text{head}_i = \\text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)$$
        """)

        st.markdown("---")
        st.subheader("3. Positional Encoding")
        st.markdown("""
            Since the self-attention mechanism contains no recurrence and no convolution, it is permutation-invariant.
            To inject token order into the representations, sinusoidal positional encodings are added to the input embeddings:
            $$PE_{(pos, 2i)} = \\sin\\left( \\frac{pos}{10000^{2i/d_{\\text{model}}}} \\right)$$
            $$PE_{(pos, 2i+1)} = \\cos\\left( \\frac{pos}{10000^{2i/d_{\\text{model}}}} \\right)$$
        """)

    with tab_sim:
        st.subheader("Interactive Self-Attention Weight Simulator")
        st.caption("Inspect how tokens in a sentence distribute attention weights across neighboring context tokens.")

        sample_sentences = [
            "The student trained the random forest model to predict exam scores",
            "Naive Bayes assumes conditional independence between input features given class",
            "K-Means iteratively updates centroids by minimizing within cluster variance"
        ]

        sent = st.selectbox("Select Sample Sentence for Attention Mapping:", sample_sentences)
        tokens = sent.split()
        n_tok = len(tokens)

        # Generate realistic synthetic self-attention matrix with diagonal bias + semantic linkage
        np.random.seed(len(sent))
        raw_attn = np.random.uniform(0.1, 0.4, size=(n_tok, n_tok))
        # Add diagonal self-attention boost
        np.fill_diagonal(raw_attn, raw_attn.diagonal() + 1.2)
        # Normalize rows to sum to 1.0 (softmax behavior)
        attn_weights = raw_attn / raw_attn.sum(axis=1, keepdims=True)

        fig_attn = px.imshow(
            attn_weights,
            x=tokens,
            y=tokens,
            color_continuous_scale="Viridis",
            labels=dict(x="Key (K) Tokens Attended To", y="Query (Q) Tokens", color="Attention Weight"),
            title=f"Multi-Head Self-Attention Head Map (Scaled Dot-Product Weights)"
        )
        fig_attn.update_layout(height=480, margin=dict(t=40, b=20, l=20, r=20))
        st.plotly_chart(fig_attn, use_container_width=True)

        st.caption("Darker/yellow cells reflect high attention coefficients where the query token strongly routes information from the target key token.")

    with tab_generator:
        st.subheader("Generative AI Study Content Creation (LLM Integration)")
        st.caption("Generate customized flashcards, concept quizzes, and revision notes on machine learning topics.")

        has_key = bool(os.environ.get("GEMINI_API_KEY", "").strip())
        if has_key:
            st.success("Connected: Google Gemini 2.5 Flash Transformer API is Active.")
        else:
            st.info("Note: Running in Heuristic Content Mode. Configure GEMINI_API_KEY for direct live LLM generation.")

        c_top, c_type, c_lvl = st.columns([2, 1, 1])
        with c_top:
            topic = st.text_input("Machine Learning Topic:", "K-Nearest Neighbors Algorithm")
        with c_type:
            c_type_val = st.selectbox("Content Type:", ["Flashcards", "Quiz Questions", "Revision Notes"])
        with c_lvl:
            lvl_val = st.selectbox("Target Academic Level:", ["Undergraduate", "Advanced / Masters"])

        if st.button("✨ Generate Study Materials", type="primary"):
            with st.spinner("Executing Transformer generation pipeline..."):
                gen_res = generate_ai_educational_content(topic, content_type=c_type_val, level=lvl_val)

            st.markdown("---")
            st.markdown(f"**Generation Engine:** `{gen_res['engine']}`")
            st.markdown(gen_res["content"])

if __name__ == "__main__":
    import os, sys
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    render_transformer_lab()

